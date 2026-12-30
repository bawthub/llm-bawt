"""The computer lock: a turn that can't touch the computer it runs on (TASK-4073).

A new install starts locked. Until a signed-in person allows it, no bot runs a
command, reads a file or reaches the home network. Asking a bot not to is not
enough, so the lock takes the tools away: the app sends :data:`FIELD` with the
turn and each harness starts without them. A field this module doesn't know
locks the turn, so a mistake never opens the computer.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

FIELD = "computer_access"
LOCKED = "locked"

#: The only CLI tools a locked Claude turn has. An allowlist, so a tool added
#: by a CLI update stays out. WebFetch is absent because it fetches from this
#: computer and so reaches the home network (BawtHub's own web_fetch opens
#: public addresses only); WebSearch runs at the provider.
CLAUDE_TOOLS = ("AskUserQuestion", "Skill", "ToolSearch", "WebSearch")

_BAWTHUB = "bawthub"
#: MCP servers from the bridge's own settings (browser, page fetcher) run
#: inside the home network, so a locked turn keeps BawtHub's alone.
KEPT_MCP_SERVERS = frozenset({_BAWTHUB})

#: BawtHub's own tools that reach the computer or the home network. The MCP
#: server refuses them while locked, whichever harness calls.
HELD_MCP_TOOLS = frozenset({
    "admin_change",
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

#: Codex features that give the model a tool of its own on the computer.
_CODEX_FEATURES_OFF = (
    "apps", "browser_use", "browser_use_external", "computer_use", "hooks",
    "image_generation", "in_app_browser", "multi_agent", "plugins",
    "shell_snapshot", "shell_tool", "unified_exec", "view_image",
)
#: Second layer: some models still offer ``apply_patch`` with the features
#: off, and only the sandbox refuses its writes.
CODEX_SANDBOX_LOCKED = "read-only"
CODEX_SANDBOX_OPEN = "danger-full-access"


def is_locked(value: object) -> bool:
    """Whether a command's field value locks the turn. Absent means open."""
    return value is not None


def claude_tool_allowed(name: str, remote_mcp: Iterable[str] = ()) -> bool:
    """Whether a locked Claude turn may call ``name``.

    ``remote_mcp``: the servers the owner added and granted to this bot.
    """
    if name in CLAUDE_TOOLS:
        return True
    if not name.startswith("mcp__"):
        return False
    server, _, tool = name[len("mcp__"):].partition("__")
    if server == _BAWTHUB:
        return tool not in HELD_MCP_TOOLS
    return server in frozenset(remote_mcp)


def claude_mcp_servers(servers: Mapping[str, object]) -> dict[str, object]:
    """The settings file's servers a locked turn keeps."""
    return {name: server for name, server in servers.items() if name in KEPT_MCP_SERVERS}


def codex_sandbox(locked: bool) -> str:
    return CODEX_SANDBOX_LOCKED if locked else CODEX_SANDBOX_OPEN


def codex_overrides(configured_servers: Iterable[str]) -> tuple[str, ...]:
    """``-c`` overrides that start a locked Codex turn without its own tools.

    ``configured_servers``: the MCP servers in this turn's ``config.toml``.
    """
    return (
        *(f"features.{name}=false" for name in _CODEX_FEATURES_OFF),
        *(f"mcp_servers.{name}.enabled=false" for name in sorted(configured_servers)
          if name not in KEPT_MCP_SERVERS),
    )


__all__ = ["CLAUDE_TOOLS", "FIELD", "HELD_MCP_TOOLS", "HELD_MESSAGE", "LOCKED", "claude_mcp_servers",
           "claude_tool_allowed", "codex_overrides", "codex_sandbox", "is_locked"]
