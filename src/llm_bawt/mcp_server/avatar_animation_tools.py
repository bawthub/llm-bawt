"""``avatar_animation``: a bot plays a move on its own avatar, or lists them (TASK-4985).

The bot and its user are the signed caller's; see :mod:`llm_bawt.avatar.moves`.
"""
from __future__ import annotations

import logging

from llm_bawt.avatar import moves
from llm_bawt.bot_access import BotAccessError

from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access
from ..redis_clients import connect_async, redis_url

log = logging.getLogger(__name__)

_NO_AVATAR = ("No open window showed your avatar, or it is still loading, so nothing is known to have played. "
              "ui_navigate path=/avatar opens it.")
_NOT_PLAYED = {
    "unknown": "Your avatar has no move by that name, so nothing played. Pick one of animations.",
    "hidden": "Your avatar's window is in the background, so nothing played.",
    "busy": "The user is posing or adjusting your avatar, so nothing played.",
    "stopped": "The user's last word was to stop, so nothing played. Stay put until they ask for another move.",
    "failed": "Your avatar could not play that move.",
}


async def _ask(event: dict) -> dict | None:
    url = redis_url()
    if not url:
        raise RuntimeError("live events unavailable")
    client = connect_async(url, read_timeout=None)  # waits for a window's answer
    try:
        return await moves.ask(client, event)
    finally:
        await client.aclose()


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Play a move on your avatar now, such as a wave. Omit name to list its moves. "
        "Claim only what played says."
    ),
)
async def avatar_animation(name: str | None = None) -> dict:
    """Play a named move on the caller's avatar, or list the moves it has."""
    # No bot_id to fill in: a chat bot isn't told its own slug and guesses.
    wanted = (name or "").strip() or None
    if wanted and len(wanted) > moves.MAX_NAME:
        return {"error": f"name takes at most {moves.MAX_NAME} characters"}
    try:
        caller = signed_caller()
    except BotAccessError as error:
        return {"error": error.code}
    try:
        answer = await _ask(moves.new_event(bot_id=caller.bot_id, user_id=caller.user_id, name=wanted))
    except Exception:
        log.warning("avatar_animation: the user's windows could not be asked", exc_info=True)
        return {"error": "The app could not be reached. Don't say it played."}
    if answer is None:
        return {"played": False, "message": _NO_AVATAR}
    if answer.get("played") is False:
        return {**answer, "message": _NOT_PLAYED.get(str(answer.get("reason")), _NOT_PLAYED["failed"])}
    return answer
