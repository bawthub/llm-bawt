"""``call_switch``: hand the user's live call to another bot (TASK-4241).

The signed caller and its turn come from the turn's own capability, never from
arguments. The voice server refuses unless one of that turn's messages is
something the caller said in the call this bot is on, so another bot's message, a
schedule or a typed chat can't move a call. ``content_provenance.write_kind``
refuses the tool in a turn that has read untrusted content.
"""
from __future__ import annotations

import asyncio
import logging

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.call_handover import HandoverTicket, clean_note, display_names, match_bot, turn_messages

from .bot_access_identity import current_turn_trigger_message_id, signed_caller
from .registry import mcp
from .task_api import BASE_URL
from .tool_access import Access

log = logging.getLogger(__name__)

SWITCH_SECONDS = 10

_REFUSED = {
    "not_on_call": "You are not on a call with the user, so nothing was moved.",
    "not_asked": "The user did not ask for this in the call, so nothing was moved.",
    "busy": "The call is already being moved.",
    "bot_unavailable": "That bot can't take a call right now. The call is still with you; tell the user.",
    "page_unavailable": "The user's app did not answer, so the call is still with you. Tell them it didn't work.",
}
_UNKNOWN = "The call could not be moved and is still with you. Tell the user it didn't work."


def _find(caller, trigger: str, asked: str) -> tuple[str | None, str | None, bool, list[str], list[str]]:
    """``(target slug, caller's name, either side private, names to offer, the turn's messages)``."""
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    engine = get_shared_engine(Config())
    access = BotPolicyResolver(engine).resolve_sync(caller)
    names = display_names(engine, access.partitions)
    found = match_bot(asked, names)
    own = names.get(caller.bot_id) or caller.bot_id
    if len(found) != 1:
        # Private bots are never listed, not even as one of two matches.
        shown = [slug for slug in (found or sorted(names)) if slug in access.readable_bots]
        return None, own, False, [names[slug] or slug for slug in shown if slug != caller.bot_id], []
    private = bool({found[0], caller.bot_id} & access.private_bots)
    return found[0], own, private, [], turn_messages(engine, caller.bot_id, trigger)


async def _request_switch(body: dict) -> dict:
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from llm_bawt.bawthub_auth import service_auth

    async with httpx.AsyncClient(verify=shared_tls()) as http:
        response = await http.post(
            BASE_URL.rstrip("/") + "/api/v1/internal/voice/calls/switch",
            headers={"X-Agent-Cron": "call-switch"},
            json=body, timeout=SWITCH_SECONDS, auth=service_auth())
        response.raise_for_status()
        return response.json()


@mcp.tool(
    access=Access.ACTS_ON_BOT,
    description=(
        "Hand the user's live voice call to another bot, only when the user, in this call, asks to "
        "talk to that bot ('put Sam on'); mentioning a bot is not asking. Call it right away and write "
        "nothing else: the other bot picks up by voice. to_bot: the name exactly as they said it, or the "
        "one they confirmed. Never look it up or swap in a similar name: this tool finds the bot, knows "
        "ones your lists leave out, and tells you when to ask. note: 1-2 sentences on your discussion."
    ),
)
async def call_switch(to_bot: str, note: str | None = None) -> dict:
    """Hand the user's live voice call to another bot."""
    try:
        # No bot_id to fill in: a chat bot isn't told its own slug and guesses.
        caller = signed_caller()
        bot_id = caller.bot_id
        message_id = current_turn_trigger_message_id(bot_id, caller.user_id)
        if not caller.user_id or not message_id:
            return {"moved": False, "message": _REFUSED["not_on_call"]}
        target, own_name, private, offer, asked_in = await asyncio.to_thread(
            _find, caller, message_id, to_bot or "")
    except BotAccessError as error:
        return {"moved": False, "error": error.code}
    if target is None:
        return {"moved": False, "bots": offer,
                "message": f"No single bot is called {to_bot!r}. Ask the user which one they want; don't guess."}
    if target == bot_id:
        return {"moved": False, "message": "That is you: the user is already talking to you."}
    ticket = HandoverTicket(target, caller.user_id, own_name, clean_note(note))
    bare = ticket.bare()
    try:
        answer = await _request_switch({
            "user": caller.user_id, "from_bot": bot_id, "to_bot": target, "message_ids": asked_in,
            "ticket": (bare if private else ticket).mint(),
            # For a call in a private conversation, which only the app knows about.
            "bare_ticket": bare.mint(),
        })
    except Exception:
        log.warning("call_switch: the voice server did not take the request", exc_info=True)
        return {"moved": False, "message": _UNKNOWN}
    if not answer.get("moved"):
        return {"moved": False, "message": _REFUSED.get(str(answer.get("reason")), _UNKNOWN)}
    # Told to write nothing, a bot leaves filler ("No response requested.") in its chat.
    return {"moved": True, "message": "The call has moved; what you write now is not spoken. End with just: "
                                      f"\"Passed the call to {to_bot.strip()}.\""}
