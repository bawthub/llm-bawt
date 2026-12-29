"""One plain line saying what an always-asks tool call will do (TASK-4728).

It titles the card everywhere: chat, Approvals, notifications and history. The
card's body and facts carry the detail. Built from the stored arguments, so
cards saved before this read the same way.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any

_MAX = 140


def _email(arguments: dict[str, Any]) -> str:
    to = arguments.get("to")
    names = [to] if isinstance(to, str) else [str(name) for name in to or []]
    who = names[0] if names else "nobody"
    if len(names) > 1:
        who += f" and {len(names) - 1} more"
    subject = str(arguments.get("subject") or "").strip()
    return f"Send email to {who}" + (f": {subject}" if subject else "")


def _youtube_delete(arguments: dict[str, Any]) -> str:
    title = str(arguments.get("approved_title") or "").strip()
    return "Delete YouTube video" + (f' "{title}"' if title else "")


def _provider_key(arguments: dict[str, Any]) -> str:
    planned = arguments.get("planned")
    if not isinstance(planned, dict):
        return "Change an API key"
    provider, name = planned.get("provider"), planned.get("key_name")
    which = f"{provider} key" + (f' "{name}"' if name and name != provider else "")
    action = str(planned.get("action") or "change")
    title = f"{action.capitalize()} {which}"
    if action == "rename":
        return f'{title} to "{planned.get("new_name")}"'
    new = action in ("add", "replace")
    last4 = (planned.get("new_key" if new else "now") or {}).get("last4")
    if not last4:
        return title
    return f"{title} ({'new key ' if action == 'replace' else ''}ends {last4})"


def _admin_change(arguments: dict[str, Any]) -> str:
    from ..mcp_server.admin_change_tools import title

    return title(arguments) or "Change a BawtHub setting"


_TITLES: dict[str, Callable[[dict[str, Any]], str]] = {
    "email_send": _email,
    "youtube_delete_video": _youtube_delete,
    "provider_key": _provider_key,
    "admin_change": _admin_change,
}


def gated_title(tool_name: str, arguments: Any) -> str:
    """The title for a gated tool's call, or "" for any other tool."""
    build = _TITLES.get(tool_name)
    if build is None or not isinstance(arguments, dict):
        return ""
    title = " ".join(build(arguments).split())
    return title if len(title) <= _MAX else title[:_MAX - 1] + "…"


def gated_effect(tool_name: str, arguments: Any) -> dict[str, str] | None:
    """Whether an ``admin_change`` call reads, changes or can't be undone (``effect_for``).

    None for any other tool, and for a call that can't be described: not known, never "safe".
    """
    if tool_name != "admin_change" or not isinstance(arguments, dict):
        return None
    from ..mcp_server.admin_change_tools import effect

    return effect(arguments)


__all__ = ["gated_effect", "gated_title"]
