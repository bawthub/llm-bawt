"""The computer lock: a turn that can't touch the computer it runs on (TASK-4073).

A new install starts locked. Until a signed-in person allows it, no bot runs a
command, reads a file or reaches the home network. Asking a bot not to is not
enough, so the lock takes the tools away: the app says with each turn whether
the computer is open, and a harness told anything else, or nothing, starts
without them. A mistake never opens the computer.

This is a safe default, not proof of who sent a command: whoever can write to
the bridges' Redis can write the open mark too. Keeping others out of Redis is
the deployment's job.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping

#: Why a turn is locked. Sent only when it is.
FIELD = "computer_access"
#: Sent as "1" with a turn that may use the computer, instead of :data:`FIELD`.
#: Its own field, because a bridge from before it locks on any FIELD value.
OPEN_FIELD = "computer_open"
LOCKED = "locked"
OPEN = "open"

#: Where a locked turn runs when the install has a bot workspace (TASK-4939): its
#: commands and files are there, and only the network to the computer is closed.
WORKSPACE = "workspace"
#: Set to "1" on the app and the bridges by an install that has one.
WORKSPACE_ENV = "BAWT_WORKSPACE"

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
    "hooks", "multi_agent", "plugins", "shell_snapshot", "shell_tool", "unified_exec", "view_image",
)
#: Features that need the user's own desktop or a signed-in account.
CODEX_DESKTOP_FEATURES = (
    "apps", "browser_use", "browser_use_external", "computer_use", "image_generation", "in_app_browser",
)
#: Second layer: some models still offer ``apply_patch`` with the features
#: off, and only the sandbox refuses its writes.
CODEX_SANDBOX_LOCKED = "read-only"
CODEX_SANDBOX_OPEN = "danger-full-access"


def is_locked(state: object) -> bool:
    """Whether a command's state locks the turn: everything but :data:`OPEN` does."""
    return state != OPEN


def has_workspace() -> bool:
    return os.environ.get(WORKSPACE_ENV) == "1"


def turn_place(locked: bool, *, private: bool) -> str | None:
    """Where a turn runs: :data:`WORKSPACE`, or None for the bridge itself.

    The app and the bridge both ask, so a session is only resumed where it began.
    A private session stays in the bridge, without the tools that reach the computer.
    """
    return WORKSPACE if locked and not private and has_workspace() else None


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


def claude_tool_allowed(name: str, remote_mcp: Iterable[str] = (), *, workspace: bool = False) -> bool:
    """Whether a locked Claude turn may call ``name``.

    ``remote_mcp``: the servers the owner added and granted to this bot.
    ``workspace``: the CLI's own tools run there, so all of them are fine.
    """
    if not name.startswith("mcp__"):
        return workspace or name in CLAUDE_TOOLS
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
        *(f"features.{name}=false" for name in (*CODEX_DESKTOP_FEATURES, *_CODEX_FEATURES_OFF)),
        *(f"mcp_servers.{name}.enabled=false" for name in sorted(configured_servers)
          if name not in KEPT_MCP_SERVERS),
    )


__all__ = ["CLAUDE_TOOLS", "FIELD", "HELD_MCP_TOOLS", "HELD_MESSAGE", "LOCKED", "OPEN", "OPEN_FIELD",
           "WORKSPACE", "WORKSPACE_ENV",
           "claude_mcp_servers", "claude_tool_allowed", "codex_overrides", "codex_sandbox", "has_workspace",
           "is_locked", "state_fields", "state_from_fields", "turn_place"]
