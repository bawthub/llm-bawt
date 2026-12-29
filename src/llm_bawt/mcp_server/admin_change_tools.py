"""``admin_change`` (TASK-4792): one admin change, approved by the person in the chat.

A gated tool (``tool_gates``) for the routes in ``service/bot_admin_access.RULES``
while "Let bots change admin settings" is off: one Approve runs this one stored
call, as the user of the bot's turn. It reaches nothing that setting wouldn't
open, and the same checks run when the card is made and again before the change.
"""
from __future__ import annotations

import json
import re
from collections.abc import Callable, Iterable
from typing import Any, Literal
from urllib.parse import parse_qsl, quote, unquote, urlencode, urlsplit

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import HTTPException

from ..bawthub_auth import service_auth
from ..bot_access import BotAccessError
from ..service import bot_admin_access
from ..service_urls import app_url, web_url
from ..task_turn_context import TaskTurnContext
from .approval_interceptor import current_approved_caller_context
from .bot_access_identity import calling_turn, signed_caller
from .registry import mcp
from .tool_access import Access

TIMEOUT_SECONDS = 65
#: The card shows the whole change, so a longer one can't be put to the person.
MAX_SHOWN = 8000
MAX_RESULT = 20_000


def _split(path: str) -> tuple[str, list[tuple[str, str]]]:
    """The decoded path and its query. Raises ValueError for one that could reach another route."""
    parts = urlsplit(path)
    decoded = unquote(parts.path, errors="strict")
    lowered = parts.path.lower()
    if (parts.scheme or parts.netloc or parts.fragment or "%2f" in lowered or "%5c" in lowered or "\\" in decoded
            or not decoded.isprintable() or any(s in (".", "..") for s in decoded.split("/"))):
        raise ValueError("path must be a plain BawtHub path such as /v1/... or /api/...")
    return decoded, parse_qsl(parts.query, keep_blank_values=True)


def _payload(body: dict[str, Any] | None) -> bytes:
    return b"" if body is None else json.dumps(body, ensure_ascii=False, allow_nan=False).encode()


def _visible(text: str) -> str:
    """Characters that don't show, written out as JSON escapes."""
    return "".join(c if c.isprintable() else f"\\u{ord(c):04x}" if ord(c) < 0x10000 else json.dumps(c)[1:-1]
                   for c in text)


def _shown(value: Any) -> str:
    """A value in full, as JSON, so null and "null" differ and nothing in it is hidden.

    Text with several lines is a block instead: each line marked, with JSON's backslashes.
    """
    if isinstance(value, str) and "\n" in value:
        return "\n".join(["", *(f"| {_visible(line.replace(chr(92), chr(92) * 2))}" for line in value.split("\n"))])
    return _visible(json.dumps(value, ensure_ascii=False))


def _fields(source: str, fields: Iterable[tuple[str, Any]]) -> list[str]:
    """One line per field, each saying which part of the request it is in."""
    def named(name: str) -> str:
        return name if re.fullmatch(r"[A-Za-z0-9_.-]+", name) else _visible(json.dumps(name, ensure_ascii=False))

    return [f"{source} {named(name)}: {_shown(value)}" for name, value in fields]


def _described(describe: Callable[[str, str, dict[str, Any]], Any], arguments: dict[str, Any]) -> Any:
    """``describe`` the call; None when its path can't be read."""
    try:
        path, query = _split(str(arguments.get("path") or ""))
    except ValueError:
        return None
    body = arguments.get("body")
    fields = {**dict(query), **(body if isinstance(body, dict) else {})}
    # Routes that act on a bot read it from the query, so a bot_id in the body must not name another.
    fields |= {name: value for name, value in query if name == "bot_id"}
    return describe(str(arguments.get("method") or ""), path, fields)


def title(arguments: dict[str, Any]) -> str:
    return _described(bot_admin_access.title_for, arguments) or ""


def effect(arguments: dict[str, Any]) -> dict[str, str] | None:
    return _described(bot_admin_access.effect_for, arguments)


def prompt(arguments: dict[str, Any]) -> str:
    path, query = _split(arguments["path"])
    lines = [f"{title(arguments)}?"]
    does = effect(arguments) or {}
    if does.get("kind") == "irreversible":
        lines.append(f"This can't be undone. {does['target']}: {does['consequence']}")
    body = arguments["body"]
    lines += _fields("query", query)
    lines += ["body: {}"] if body == {} else _fields("body", (body or {}).items())
    lines += [f"Request: {arguments['method']} {path}", "Approving allows this one change, once."]
    return "\n".join(lines)


def bind(arguments: dict[str, Any]) -> dict[str, Any]:
    """The exact call, if a bot may ask for it, as the card shows it."""
    from .tool_gates import GateRefused

    method, body = str(arguments.get("method") or "").upper(), arguments.get("body")
    if body is not None and not isinstance(body, dict):
        raise GateRefused("body must be a JSON object")
    try:
        path, query = _split(str(arguments.get("path") or ""))
        payload = _payload(body)
    except ValueError as error:
        raise GateRefused(str(error)) from None
    if method == "GET" and body:
        raise GateRefused("a GET takes no body")
    found = bot_admin_access.find_rule(method, path)
    if found is not None and found[0].upload:
        raise GateRefused("a file can't be sent this way; ask the person to add it in BawtHub")
    turn = calling_turn()
    if turn is None:
        raise GateRefused("this needs a bot's own turn")
    try:
        bot_admin_access.check(turn, method, path, query, payload)
    except HTTPException as refused:
        raise GateRefused(str(refused.detail)) from None
    # Rebuilt from its parts, so what runs is what was checked.
    sent = quote(path) + (f"?{urlencode(query)}" if query else "")
    bound = {"method": method, "path": sent, "body": body}
    if len(prompt(bound)) > MAX_SHOWN:
        raise GateRefused(f"too_long: the card can show at most {MAX_SHOWN} characters; make a smaller change")
    return bound


def _answer(reply: httpx.Response) -> dict[str, Any]:
    result: dict[str, Any] = {"status": "failed" if reply.is_error else "done", "http_status": reply.status_code}
    if reply.is_redirect:
        return {**result, "location": reply.headers.get("location")}
    text = reply.text
    if len(text) > MAX_RESULT:
        return {**result, "result": text[:MAX_RESULT], "truncated": True}
    try:
        return {**result, "result": reply.json()}
    except ValueError:
        return {**result, "result": text}


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Make one BawtHub settings change (or read) that answered needs_approval: same method, path and body. "
        "The user gets an Approve card for just this change and you are woken with the result, so tell them what "
        "it does, then end your turn. Runs at once if they let bots change admin settings. "
        "Never put a password or key in it: use secret_request."
    ),
)
async def admin_change(
    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"],
    path: str,
    body: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Make one approved change on an admin route open to bots.

    path: as `bh api` takes it, with its query, e.g. /v1/integrations/mcp-servers.
    """
    approved = current_approved_caller_context()
    try:
        caller = signed_caller()
        turn = calling_turn() if approved is None else TaskTurnContext(
            session_id="", turn_id=approved.turn_id, trigger_message_id="",
            bot_id=caller.bot_id, user_id=caller.user_id, issued_at=0)
    except BotAccessError:
        turn = None
    if turn is None or (approved is None and not bot_admin_access.is_enabled()):
        return {"status": "denied", "error": "This change needs the user's approval"}
    try:
        decoded, query = _split(path)
        payload = _payload(body)
        bot_admin_access.authorize(turn, method, decoded, query, payload)
    except (HTTPException, ValueError) as refused:
        return {"status": "failed", "error": str(getattr(refused, "detail", refused))}
    headers = {"Content-Type": "application/json"} if payload else {}
    base = app_url()
    if decoded.startswith("/api/"):
        base = web_url()
        headers |= {"X-Agent-Bot-Id": turn.bot_id, "X-Agent-Turn-User": turn.user_id}
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=TIMEOUT_SECONDS, auth=service_auth()) as client:
            return _answer(await client.request(method, base + path, headers=headers, content=payload or None))
    except httpx.HTTPError as error:
        return {"status": "failed", "error": f"{type(error).__name__}: BawtHub didn't answer. "
                                             "The change may still have happened: check before trying again"}
