"""FastMCP server exposing the BawtHub MCP toolset (formerly 'llm-bawt-memory').

This server exposes grouped tools for messages, conversation context,
inter-bot messaging, system stats, and the agent task system
(tasks/steps/projects/activity).

Tools are namespaced by prefix:
    messages_*  — conversation history CRUD + search + ignore/restore
    context_*   — recent conversation context
    system_*    — service-wide stats
    bots_*      — inter-bot messaging
    tasks_*, steps_*, projects_*, activity_*  — agent task system

Run standalone:
    uv run python -m llm_bawt.mcp_server
Or via entry point (after install):
    llm-mcp-server
"""

from __future__ import annotations

import logging
import os

from llm_bawt.shared.logging import LogConfig
from llm_bawt.memory.ownership import MemoryAuthority

from .registry import mcp
from .tool_access import Access
from .bot_access_identity import BotAccessMiddleware
from .agent_view import for_agent
from .history_owner import history_caller_user
from ..memory.storage import get_storage
from ..utils.timestamps import parse_timestamp
from mcp.types import ToolAnnotations

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# History Tools
# ---------------------------------------------------------------------------


def _memory_caller_authority(bot_id: str, user_id: str | None = None) -> MemoryAuthority:
    return MemoryAuthority(user_id=history_caller_user(bot_id, user_id))


@mcp.tool(
    name="messages_search_all",
    access=Access.EVERY_BOT,
    description=(
        "Full-text search across bots for exact text; try context_recall (decisions) or "
        "messages_find (locate) first. bot_id restricts scope. since/until: ISO dates or "
        "Unix seconds; sort_by: relevance|recent. Respect protected bots."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def search_all_messages(
    query: str,
    n_results: int = 10,
    role_filter: str | None = None,
    since: str | float | None = None,
    until: str | float | None = None,
    sort_by: str = "relevance",
    bot_id: str | None = None,
) -> list[dict]:
    """Full-text search across ALL bots' message histories at once.

    Use this when you need to find who was talking about a topic, without
    knowing which bot to search.  Much faster than searching each bot
    individually.

    Args:
        query: Search keywords or phrase.
        n_results: Maximum total results across all bots.
        role_filter: Only include messages with this role (user/assistant).
                     System messages are always excluded.
        since: Only include messages at or after this time.
              Accepts ISO date ("2026-06-01"), ISO datetime
              ("2026-06-01T14:30:00"), or Unix timestamp (1782857172.0).
        until: Only include messages at or before this time.
              Same formats as ``since``.
        sort_by: "relevance" (default; rank then recency) or "recent"
                 (recency only, ignores rank).
        bot_id: Restrict search to a single bot's history (e.g. "helper").
                Omit to search all bots.

    Returns:
        List of message dicts with 'source' (bot_id), role, content,
        timestamp, and full-text rank.
    """
    logger.debug("MCP tool invoked: tools/search_all_messages")
    storage = get_storage()
    return for_agent(await storage.search.search_all_messages(
        query=query,
        n_results=n_results,
        role_filter=role_filter,
        since=parse_timestamp(since),
        until=parse_timestamp(until),
        sort_by=sort_by,
        bot_id=bot_id,
    ))


@mcp.tool(
    name="context_get_recent",
    access=Access.BOT,
    description="Read recent bot_id messages.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_recent_context(
    bot_id: str | None = None,
    n_messages: int = 10,
) -> dict:
    """Get recent conversation context.

    Args:
        bot_id: Bot namespace.
        n_messages: Maximum messages to return (last hour).

    Returns:
        Dict with key: messages.
    """
    logger.debug("MCP tool invoked: tools/get_recent_context bot_id=%s", bot_id)
    authority = _memory_caller_authority(bot_id)
    storage = get_storage()
    messages = await storage.get_recent_messages(
        bot_id=bot_id,
        max_messages=n_messages,
        max_age_seconds=3600,
        authority=authority,
    )
    return {"messages": for_agent(await storage.admin.with_dreams(
        [m.to_dict() for m in messages], bot_id, authority.user_id))}


@mcp.tool(
    name="system_stats",
    access=Access.BOT,
    description="Read bot_id's message statistics.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def stats(bot_id: str | None = None) -> dict:
    """Get message stats."""
    logger.debug("MCP tool invoked: tools/stats bot_id=%s", bot_id)
    authority = _memory_caller_authority(bot_id)
    storage = get_storage()
    return await storage.admin.stats(bot_id=bot_id, authority=authority)


def _forget_owner(bot_id: str) -> str:
    """Signed caller's user for count/time selection (TASK-2279).

    A bot partition holds every user's threads; the selection never spans
    users, and a tool argument cannot name another owner.
    """
    return history_caller_user(bot_id, None)


@mcp.tool(
    name="messages_preview_recent",
    access=Access.BOT,
    description="Preview bot_id's recent messages without changing history.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def preview_recent_messages(
    bot_id: str | None = None, count: int = 10,
) -> list[dict]:
    owner = _forget_owner(bot_id)
    storage = get_storage()
    return await storage.admin.preview_recent_messages(
        bot_id=bot_id, count=count, user_id=owner)


@mcp.tool(
    name="messages_preview_since_minutes",
    access=Access.BOT,
    description="Preview bot_id's messages within the last minutes without changing history.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def preview_messages_since_minutes(
    bot_id: str | None = None, minutes: int = 60,
) -> list[dict]:
    owner = _forget_owner(bot_id)
    storage = get_storage()
    return await storage.admin.preview_messages_since_minutes(
        bot_id=bot_id, minutes=minutes, user_id=owner)


@mcp.tool(
    name="messages_preview_ignored",
    access=Access.BOT,
    description="Read your user's newest ignored messages without restoring them.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def preview_ignored_messages(bot_id: str | None = None) -> list[dict]:
    owner = _forget_owner(bot_id)
    storage = get_storage()
    return await storage.admin.preview_ignored_messages(bot_id=bot_id, user_id=owner)


@mcp.tool(
    name="messages_ignore_recent",
    access=Access.BOT,
    description=(
        "Move the latest count messages out of active history into ignored storage; preview "
        "first."
    ),
)
async def ignore_recent_messages(
    bot_id: str | None = None, count: int = 10) -> int:
    owner = _forget_owner(bot_id)
    storage = get_storage()
    return await storage.admin.ignore_recent_messages(bot_id=bot_id, count=count, user_id=owner)


@mcp.tool(
    name="messages_ignore_since_minutes",
    access=Access.BOT,
    description="Ignore messages from the last minutes; preview the affected window first.",
)
async def ignore_messages_since_minutes(
    bot_id: str | None = None, minutes: int = 60) -> int:
    owner = _forget_owner(bot_id)
    storage = get_storage()
    return await storage.admin.ignore_messages_since_minutes(bot_id=bot_id, minutes=minutes, user_id=owner)


@mcp.tool(
    name="messages_get_by_id",
    access=Access.BOT,
    description="Read UUID/unique prefix (8+ chars), with optional before/after neighbors.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_message_by_id(
    bot_id: str | None = None,
    message_id: str = "",
    before: int = 0,
    after: int = 0,
) -> dict | None:
    """Get a specific message by ID (supports prefix match), with optional
    surrounding conversation context.

    Args:
        bot_id: Bot whose history to search.
        message_id: Full UUID or prefix (min 8 chars).
        before: Number of messages to include before the match (by timestamp).
        after: Number of messages to include after the match (by timestamp).

    Returns:
        If before/after are both 0: a single message dict.
        If either is > 0: {message, before: [...], after: [...]}.
        None if not found.
    """
    user_id = history_caller_user(bot_id, None)
    storage = get_storage()
    found = await storage.admin.get_message_by_id(
        bot_id=bot_id, message_id=message_id, before=before, after=after, user_id=user_id,
    )
    if found is None:
        return await storage.admin.get_dream(bot_id, user_id, message_id)
    if "message" in found:
        target = found["message"]
        rows = [*found["before"], target, *found["after"]]
        # A full side ends at its last row; a short one runs to the thread's end.
        rows = await storage.admin.with_dreams(
            rows, bot_id, user_id,
            before=float(rows[-1]["timestamp"]) if len(found["after"]) >= after else None)
        at = next(i for i, row in enumerate(rows) if row["id"] == target["id"])
        found = {"before": rows[:at], "message": target, "after": rows[at + 1:]}
    return for_agent(found)


@mcp.tool(
    name="messages_ignore_by_id",
    access=Access.BOT,
    description=(
        "Soft-delete one message into ignored storage; use messages_restore_ignored to "
        "restore ignored history."
    ),
)
async def ignore_message_by_id(
    bot_id: str | None = None, message_id: str = "", user_id: str | None = None,
) -> bool:
    """Move a specific message to the forgotten table by ID (soft delete)."""
    user_id = history_caller_user(bot_id, user_id)
    storage = get_storage()
    return await storage.admin.ignore_message_by_id(bot_id=bot_id, message_id=message_id, user_id=user_id)


@mcp.tool(
    name="messages_restore_ignored",
    access=Access.BOT,
    description="Restore ALL ignored messages for bot_id into history.",
)
async def restore_ignored_messages(bot_id: str | None = None, user_id: str | None = None) -> int:
    user_id = history_caller_user(bot_id, user_id)
    storage = get_storage()
    return await storage.admin.restore_ignored_messages(bot_id=bot_id, user_id=user_id)


@mcp.tool(
    name="messages_get",
    access=Access.BOT,
    description=(
        "Read your user's history for bot_id; trusted caller required. session_id scopes one "
        "thread; summaries_only selects summaries; exclude_summarized avoids duplicate raw "
        "context."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_messages(
    bot_id: str | None = None,
    since_seconds: int | None = None,
    limit: int | None = None,
    session_id: str | None = None,
    summaries_only: bool = False,
    exclude_summarized: bool = False,
    user_id: str | None = None,
) -> list[dict]:
    """Get messages for building context windows.

    TASK-284: pass ``session_id`` to scope the read to one durable thread's
    transcript (direct-table read). Omit it for the existing summary-aware
    behaviour. ``summaries_only`` returns only the rolling summary husks — the
    session-scoped v2 read (step 12) composes it with a thread's raw bubbles.
    ``exclude_summarized`` drops already-summarized bubbles from a session-scoped
    read so raw and summary rows stay disjoint (no double-loading).
    """
    user_id = history_caller_user(bot_id, user_id)
    logger.debug(
        "MCP tool invoked: tools/get_messages bot_id=%s session_id=%s summaries_only=%s excl_summ=%s",
        bot_id, session_id, summaries_only, exclude_summarized,
    )
    storage = get_storage()
    rows = await storage.get_messages(
        bot_id=bot_id, since_seconds=since_seconds, limit=limit,
        session_id=session_id, summaries_only=summaries_only,
        exclude_summarized=exclude_summarized, user_id=user_id,
    )
    if not summaries_only:
        rows = await storage.admin.with_dreams(rows, bot_id, user_id, session_id=session_id)
    return for_agent(rows)


# ---------------------------------------------------------------------------
# Focused tool modules (registered via import side-effect)
# ---------------------------------------------------------------------------

from . import session_tools as _session_tools  # noqa: E402,F401
from . import inter_bot_tools as _inter_bot_tools  # noqa: E402,F401
from . import bot_discovery_tools as _bot_discovery_tools  # noqa: E402,F401
from . import recall_tools as _recall_tools  # noqa: E402,F401
from . import find_tools as _find_tools  # noqa: E402,F401
from . import tool_call_tools as _tool_call_tools  # noqa: E402,F401
from . import working_memory_tools as _working_memory_tools  # noqa: E402,F401
from . import profile_tools as _profile_tools  # noqa: E402,F401

# ---------------------------------------------------------------------------
# Task system tools (registered via import side-effect)
# ---------------------------------------------------------------------------

from . import initiative_tools as _initiative_tools  # noqa: F401, E402
from . import browse_tools as _browse_tools  # noqa: F401, E402
from . import browser_check_tools as _browser_check_tools  # noqa: F401, E402
from .inspection_tools import register_inspection_tool  # noqa: E402
from . import project_tools as _project_tools  # noqa: F401, E402
from . import step_tools as _step_tools  # noqa: F401, E402
from . import task_tools as _task_tools  # noqa: F401, E402
from . import task_review_tools as _task_review_tools  # noqa: F401, E402

register_inspection_tool(mcp)

# ---------------------------------------------------------------------------
# Media library tools (Sonarr / Radarr / SABnzbd)
# ---------------------------------------------------------------------------

from . import media_tools as _media_tools  # noqa: F401, E402

# ---------------------------------------------------------------------------
# Image generation tool (Grok Imagine — text->image + iterate)
# ---------------------------------------------------------------------------

from . import media_generation_tools as _media_generation_tools  # noqa: F401, E402
from . import attachment_tools as _attachment_tools  # noqa: F401, E402
from . import pdf_tools as _pdf_tools  # noqa: F401, E402
from . import companion_memory_tools as _companion_memory_tools  # noqa: F401, E402
from . import bug_report_tools as _bug_report_tools  # noqa: F401, E402
from . import dream_tools as _dream_tools  # noqa: F401, E402
from . import home_audio_tools as _home_audio_tools  # noqa: F401, E402
from . import notify_tools as _notify_tools  # noqa: F401, E402
from . import playground_tools as _playground_tools  # noqa: F401, E402
from . import ui_tools as _ui_tools  # noqa: F401, E402
from . import call_tools as _call_tools  # noqa: F401, E402
from . import computer_tools as _computer_tools  # noqa: F401, E402
from . import topic_report_tools as _topic_report_tools  # noqa: F401, E402
from . import look_at_tools as _look_at_tools  # noqa: F401, E402
from . import avatar_animation_tools as _avatar_animation_tools  # noqa: F401, E402
from . import avatar_preset_tools as _avatar_preset_tools  # noqa: F401, E402
from . import vrchat_tools as _vrchat_tools  # noqa: F401, E402

# ---------------------------------------------------------------------------
# Self-recap tool (agent continuation briefing via Grok)
# ---------------------------------------------------------------------------

from . import self_tools as _self_tools  # noqa: F401, E402

# Self model switch + optional when_idle continuation (TASK-1047)
from . import self_model_tools as _self_model_tools  # noqa: F401, E402

# Bot-to-bot profile edits with CAS + audit (TASK-1521)
from . import bot_profile_tools as _bot_profile_tools  # noqa: F401, E402

# A bot creates a bot or a role when asked (TASK-4080)
from . import bot_create_tools as _bot_create_tools  # noqa: F401, E402

# Grant tags (approve_ops) set by a grant manager bot, audited (TASK-1609)
from . import bot_grant_tools as _bot_grant_tools  # noqa: F401, E402

# A bot moves itself into a free house or out of its own (TASK-2118)
from . import house_tools as _house_tools  # noqa: F401, E402

# Utility-model token use per day and caller (TASK-1538)
from . import usage_tools as _usage_tools  # noqa: F401, E402

# Durable bot wake-ups over prompt schedules (TASK-1719)
from . import schedule_tools as _schedule_tools  # noqa: F401, E402

# ---------------------------------------------------------------------------
# Ops tools (TASK-639 — DB-configured operations catalog)
# ---------------------------------------------------------------------------

from . import ops_tools as _ops_tools  # noqa: F401, E402
from . import host_access_tools as _host_access_tools  # noqa: F401, E402
from . import secret_tools as _secret_tools  # noqa: F401, E402
from . import admin_change_tools as _admin_change_tools  # noqa: F401, E402
from . import provider_key_tools as _provider_key_tools  # noqa: F401, E402
from . import monitor_tools as _monitor_tools  # noqa: F401, E402

# ---------------------------------------------------------------------------
# Web search tool (local Brave/Reddit/Tavily fan-out — replaces the Anthropic
# server-side WebSearch that hangs on the proxy path)
# ---------------------------------------------------------------------------

from . import search_tools as _search_tools  # noqa: F401, E402
from . import email_tools as _email_tools  # noqa: F401, E402
from . import calendar_tools as _calendar_tools  # noqa: F401, E402
from . import youtube_tools as _youtube_tools  # noqa: F401, E402

# ---------------------------------------------------------------------------
# Run helpers
# ---------------------------------------------------------------------------


def run_server() -> None:
    """Command-line entry point (``llm-mcp-server``)."""
    import argparse

    parser = argparse.ArgumentParser(description="Run the MCP mcp server")
    parser.add_argument(
        "--transport",
        choices=["stdio", "http"],
        default="http",
        help="Transport protocol: 'stdio' for local tools, 'http' for web services (default: http)",
    )
    parser.add_argument(
        "--host",
        default="0.0.0.0",
        help="Bind host for HTTP transport (default: 0.0.0.0)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=8001,
        help="Bind port for HTTP transport (default: 8001)",
    )
    args, _ = parser.parse_known_args()
    serve(transport=args.transport, host=args.host, port=args.port)


def serve(*, transport: str = "http", host: str = "0.0.0.0", port: int = 8001) -> None:
    """Run the MCP server with exactly these settings.

    Never reads the command line: the app starts it in-process, where the
    command line holds the app's own ``--host`` and ``--port``.
    """
    from llm_bawt.api_auth.outbound import install as _install_api_key  # TASK-2380
    from llm_bawt.inspection_attestation import export_inspection_key

    _install_api_key()

    # Default to verbose logging for the MCP server so tool invocations
    # are visible when running standalone. Can be disabled via env.
    verbose_env = os.getenv("LLM_BAWT_MCP_SERVER_VERBOSE", "1").lower()
    debug_env = os.getenv("LLM_BAWT_MCP_SERVER_DEBUG", "0").lower()
    verbose = verbose_env not in {"0", "false", "no"}
    debug = debug_env in {"1", "true", "yes"}
    
    # Only configure logging if running standalone (not in-process within llm-service)
    # Check if we're in the main thread - if not, we're likely in a daemon thread
    import threading
    is_standalone = threading.current_thread() is threading.main_thread()
    
    if is_standalone:
        LogConfig.configure(verbose=verbose or debug, debug=debug)
    
    # Suppress uvicorn access logs - FastMCP starts uvicorn internally,
    # and we log our own MCP operation summaries
    if not debug:
        logging.getLogger("uvicorn.access").setLevel(logging.ERROR)
        logging.getLogger("uvicorn.error").setLevel(logging.WARNING)

    # Only log startup message when running standalone
    if is_standalone:
        logger.info("Starting MCP server: transport=%s host=%s port=%s", transport, host, port)

        # TASK-3977: this process can reach the database before the app does.
        from llm_bawt.utils.alembic_state import upgrade_configured_database

        upgrade_configured_database()

    if transport == "stdio":
        mcp.run(transport="stdio")
    else:
        # Use streamable-http which exposes /mcp endpoint for JSON-RPC calls.
        # TASK-701 wraps only this generated ASGI app so an opaque, per-request
        # task-turn capability can reach task tools without becoming a model
        # argument or leaking through process-global state.
        import uvicorn
        from .registry import HTTP_APP_OPTIONS
        from .task_association import TaskTurnCapabilityMiddleware

        from llm_bawt.api_auth import mcp as mcp_auth

        # TASK-2381: outer per-caller gate (mode mcp_auth_mode); the inner
        # bot-access middleware still decides who each call acts for.
        mcp_auth.ensure_store()  # standalone: no app startup attached it
        from llm_bawt.integrations.mcp_servers.gateway import with_remote_mcp

        # TASK-2610: agent-bridge bots reach granted remote MCP servers at
        # /remote-mcp/<slug>/mcp, behind the same caller gate.
        from llm_bawt.remote_mail.endpoints import WithInstallMail

        # TASK-2946: connected installs exchange bot mail at /.well-known/bawthub/*,
        # behind the same caller gate.
        app = mcp_auth.wrap(WithInstallMail(with_remote_mcp(
            BotAccessMiddleware(TaskTurnCapabilityMiddleware(
                mcp.streamable_http_app(**HTTP_APP_OPTIONS, host=host))),
            security_settings=HTTP_APP_OPTIONS["transport_security"])))
        config = uvicorn.Config(
            app,
            host=host,
            port=port,
            log_level=mcp.settings.log_level.lower(),
            # A slow tool call must not hold a stop until server.sh kills this
            # process. Same limit as the app (service/api.py).
            timeout_graceful_shutdown=3,
        )
        # TASK-2523: inspect_bawthub_tasks signs with this process's key, so
        # only the instance that owns the listener may publish it. A start that
        # loses the bind (a standalone/embedded overlap or a slow restart) must
        # not replace the key the serving instance signs with.
        # bind_socket() sets SO_REUSEADDR and does not listen, and Linux lets
        # two such sockets bind one port; listen() is the exclusive claim.
        try:
            sock = config.bind_socket()
        except SystemExit as exc:  # uvicorn exits on bind failure
            raise OSError(f"MCP server could not bind {host}:{port}") from exc
        try:
            sock.listen(config.backlog)
        except OSError:
            sock.close()
            raise
        export_inspection_key()

        class Server(uvicorn.Server):
            async def shutdown(self, sockets=None) -> None:
                mcp.end_listen_streams()
                await super().shutdown(sockets)

        Server(config).run(sockets=[sock])


def ensure_tools_registered() -> None:
    """Mark ``mcp`` ready to dispatch: importing this module registered every tool.

    The app and the MCP server are separate processes in one container. The app
    reaches for the ``mcp`` singleton only when executing an *approved* MCP call,
    and a bare one fails with "Unknown tool: ops_run" after the user already
    approved it (TASK-639).

    The app calls this once in its lifespan, before it serves (TASK-1220). It
    must never run at approval time: the tree is bind-mounted, so a late import
    loads whatever is on disk *now* into a process still holding modules from
    its start.
    """
    mcp.mark_tools_registered()


if __name__ == "__main__":
    run_server()
