"""``computer_use``: see and use the user's computer (TASK-3790).

Runs only for the signed caller's own user, and only while that user has the
switch on in the companion app. See :mod:`llm_bawt.computer_control`.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Annotated, Any, Literal

from mcp.server.mcpserver import Image
from pydantic import Field

from llm_bawt import computer_control as control
from llm_bawt.bot_access import BotAccessError

from .registry import mcp

log = logging.getLogger(__name__)

_MESSAGES = {
    control.OFF: "The user has not turned on bot control on that computer. Only they can, "
                 "in the BawtHub companion's menu: \"Let bots use this computer\".",
    control.NO_CLIENT: "No companion app with bot control answered. It must be open, and the computer unlocked.",
    control.UNCONFIRMED: "The computer took the action but never reported back. It may have happened: "
                         "take a screenshot before repeating it.",
}


def _caller(bot_id: str, arguments: dict):
    from .bot_access_identity import trusted_caller
    try:
        caller = trusted_caller("computer_use", arguments)
    except BotAccessError:
        return "caller_unverified", None
    if caller is None or not getattr(caller, "user_id", None):
        return "caller_unverified", None
    if caller.bot_id != bot_id:
        return "caller_mismatch", None
    return None, caller


def build_action(action: str, x, y, text, button: str, count: int, amount) -> dict | str:
    """The event's action, or what the call is missing."""
    out: dict[str, Any] = {"kind": action}
    if (x is None) != (y is None):
        return "give both x and y"
    if action == "click":
        if x is None:
            return "click needs x and y from the last screenshot"
        out |= {"x": x, "y": y, "button": button, "count": count}
    elif action in ("type", "key"):
        if not text:
            return f"{action} needs text"
        out["text"] = text
    elif action == "scroll":
        if not amount:
            return "scroll needs amount (positive is down)"
        out["amount"] = amount
        if x is not None:
            out |= {"x": x, "y": y}
    return out


async def _ask(**kwargs) -> dict:
    import redis.asyncio as aioredis

    from llm_bawt.utils.config import Config

    url = Config().REDIS_URL
    if not url:
        raise RuntimeError("live events unavailable")
    client = aioredis.from_url(url, decode_responses=True, socket_connect_timeout=2.0)
    try:
        return await control.ask(client, **kwargs)
    finally:
        await client.aclose()


@mcp.tool(name="computer_use", structured_output=False)
async def computer_use(
    bot_id: str,
    action: Literal["screenshot", "click", "type", "key", "scroll", "wait"],
    x: Annotated[int | None, Field(ge=0)] = None,
    y: Annotated[int | None, Field(ge=0)] = None,
    text: Annotated[str | None, Field(max_length=control.MAX_TEXT)] = None,
    button: Literal["left", "right", "middle"] = "left",
    count: Annotated[int, Field(ge=1, le=3)] = 1,
    amount: Annotated[int | None, Field(ge=-50, le=50)] = None,
    computer: Annotated[str | None, Field(max_length=control.MAX_COMPUTER)] = None,
) -> list[Any]:
    """See and use the user's computer through the companion app."""
    arguments = {"bot_id": bot_id, "action": action, "x": x, "y": y, "text": text,
                 "button": button, "count": count, "amount": amount, "computer": computer}
    bot_id = (bot_id or "").strip().lower()
    request = build_action(action, x, y, text, button, count, amount)
    if isinstance(request, str):
        return [{"error": request}]
    refusal, caller = await asyncio.to_thread(_caller, bot_id, arguments)
    if refusal:
        return [{"error": refusal}]
    try:
        reply = await _ask(bot_id=bot_id, user_id=caller.user_id, action=request,
                           computer=(computer or "").strip() or None)
    except Exception:
        log.warning("computer_use failed", exc_info=True)
        return [{"error": "live events unavailable; take a screenshot before repeating the action"}]
    status = reply["status"]
    info = {k: reply[k] for k in ("status", "computer", "message", "changed", "width", "height")
            if reply.get(k) is not None}
    if status in _MESSAGES:
        info["message"] = _MESSAGES[status]
    image = control.decode_image(reply.get("image"))
    return [Image(data=image, format="jpeg"), info] if image else [info]
