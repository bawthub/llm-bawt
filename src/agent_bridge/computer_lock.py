"""The computer lock: a turn that can't touch the computer it runs on (TASK-4073).

A new install starts locked. Until a signed-in person allows it, a bot works in the bots'
workspace (TASK-4939): it has its shell and files there, and the network keeps it from
the computer and the home. Asking a bot not to is not enough, so the app says with each
turn whether the computer is open, and a harness told anything else, or nothing, starts
the turn in the workspace. Without a workspace the turn fails. A mistake never opens the
computer.

What BawtHub itself does for a bot runs outside the workspace, so the tools that reach the
computer or the home network are refused here while locked.

This is a safe default, not proof of who sent a command: whoever can write to
the bridges' Redis can write the open mark too. Keeping others out of Redis is
the deployment's job.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

#: Why a turn is locked. Sent only when it is.
FIELD = "computer_access"
#: Sent as "1" with a turn that may use the computer, instead of :data:`FIELD`.
#: Its own field, because a bridge from before it locks on any FIELD value.
OPEN_FIELD = "computer_open"
LOCKED = "locked"
OPEN = "open"

#: Where a locked turn runs. None is the bridge itself.
WORKSPACE = "workspace"

_BAWTHUB = "bawthub"
#: MCP servers from the bridge's own settings (browser, page fetcher) run
#: inside the home network, so a locked turn keeps BawtHub's alone.
KEPT_MCP_SERVERS = frozenset({_BAWTHUB})

#: BawtHub's own tools that reach the computer or the home network. The MCP
#: server refuses them while locked, whichever harness calls.
HELD_MCP_TOOLS = frozenset({
    "browser_check_session",
    "computer_use",
    "home_audio_devices",
    "home_audio_enqueue",
    "home_look_at",
    "host_access_list",
    "media_add",
    "media_history",
    "media_library_stats",
    "media_lookup",
    "media_pipeline_status",
    "media_queue",
    "monitors_test",
    "monitors_upsert",
    "ops_approval_resolve",
    "ops_catalog_edit",
    "ops_run",
    "web_browse",
})

HELD_MESSAGE = (
    "Computer access is off, so this was not run. Ask for it with "
    "computer_access_request if the task needs the computer."
)

#: Codex features that need the user's own desktop or a signed-in account.
CODEX_DESKTOP_FEATURES = (
    "apps", "browser_use", "browser_use_external", "computer_use", "image_generation", "in_app_browser",
)


def is_locked(state: object) -> bool:
    """Whether a command's state locks the turn: everything but :data:`OPEN` does."""
    return state != OPEN


def turn_place(locked: bool) -> str | None:
    """Where a turn runs. The app and the bridge both ask, so a session is only resumed where it began."""
    return WORKSPACE if locked else None


def state_fields(state: str | None) -> dict[str, str]:
    """The command fields that carry ``state``."""
    if state is None:
        return {}
    return {OPEN_FIELD: "1"} if state == OPEN else {FIELD: state}


def state_from_fields(fields: Mapping[str, object]) -> str | None:
    """The state a command's fields carry; None when they say nothing."""
    reason = fields.get(FIELD)
    if reason is not None:
        return LOCKED if reason == OPEN else str(reason)
    return OPEN if fields.get(OPEN_FIELD) == "1" else None


def claude_tool_allowed(name: str, remote_mcp: Iterable[str] = ()) -> bool:
    """Whether a locked Claude turn may call ``name``. The CLI's own tools run in the workspace.

    ``remote_mcp``: the servers the owner added and granted to this bot.
    """
    if not name.startswith("mcp__"):
        return True
    server, _, tool = name[len("mcp__"):].partition("__")
    if server == _BAWTHUB:
        return tool not in HELD_MCP_TOOLS
    return server in frozenset(remote_mcp)


def claude_mcp_servers(servers: Mapping[str, object]) -> dict[str, object]:
    """The settings file's servers a locked turn keeps."""
    return {name: server for name, server in servers.items() if name in KEPT_MCP_SERVERS}


__all__ = ["CODEX_DESKTOP_FEATURES", "FIELD", "HELD_MCP_TOOLS", "HELD_MESSAGE", "LOCKED", "OPEN", "OPEN_FIELD",
           "WORKSPACE", "claude_mcp_servers", "claude_tool_allowed", "is_locked", "state_fields",
           "state_from_fields", "turn_place"]
