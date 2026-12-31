"""What an ``admin_change`` call's stored arguments would do, for its card (TASK-4792).

Used by the tool that makes the card and by everything that lists it later.
"""
from __future__ import annotations

from collections.abc import Callable
from typing import Any
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

from . import effect_for, title_for


#: Where the web app serves the /v1 routes.
WEB_PREFIX = "/api/chat/proxy"


def split_path(path: str) -> tuple[str, list[tuple[str, str]]]:
    """The decoded path and its query. Raises ValueError for one that could reach another route.

    The web app's address of a /v1 route becomes the route itself, so both get the same answer (TASK-5026).
    """
    parts = urlsplit(path)
    decoded = unquote(parts.path, errors="strict")
    lowered = parts.path.lower()
    if (parts.scheme or parts.netloc or parts.fragment or "%2f" in lowered or "%5c" in lowered or "\\" in decoded
            or not decoded.isprintable() or any(s in (".", "..") for s in decoded.split("/"))):
        raise ValueError("path must be a plain BawtHub path such as /v1/... or /api/...")
    if decoded.startswith(f"{WEB_PREFIX}/v1/"):
        decoded = decoded.removeprefix(WEB_PREFIX)
    return decoded, parse_qsl(parts.query, keep_blank_values=True)


def join_path(path: str, query: list[tuple[str, str]]) -> str:
    """What ``split_path`` read, as the address to call."""
    return quote(path) + (f"?{urlencode(query)}" if query else "")


def _described(describe: Callable[[str, str, dict[str, Any]], Any], arguments: dict[str, Any]) -> Any:
    """``describe`` the call; None when its path can't be read."""
    try:
        path, query = split_path(str(arguments.get("path") or ""))
    except ValueError:
        return None
    body = arguments.get("body")
    fields = {**dict(query), **(body if isinstance(body, dict) else {})}
    # Routes that act on a bot read it from the query, so a bot_id in the body must not name another.
    fields |= {name: value for name, value in query if name == "bot_id"}
    return describe(str(arguments.get("method") or ""), path, fields)


def title(arguments: dict[str, Any]) -> str:
    return _described(title_for, arguments) or ""


def effect(arguments: dict[str, Any]) -> dict[str, str] | None:
    return _described(effect_for, arguments)
