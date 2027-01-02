"""What a bot can do to its live call: hand it over, end it, work the app it runs in, or change its settings.

``call_action`` (TASK-4660) does what the user could tap: hang up, open or close
things. Only in a turn the user themselves wrote in, and in the window running
the signed caller's own call or, asked for in a typed chat, the window they
wrote from (TASK-4913). Sign-in, approvals, credentials and deleting data
don't belong in it.

``call_settings`` (TASK-4515) reaches only the window running the signed caller's
own call; see :mod:`llm_bawt.calls.settings`.

``call_switch`` (TASK-4241): the signed caller and its turn come from the turn's own capability, never from
arguments. The voice server refuses unless one of that turn's messages is
something the caller said in the call this bot is on, so another bot's message, a
schedule or a typed chat can't move a call. In a turn that has read untrusted
content, ``content_provenance`` also needs the user's own words to name the bot.
"""
from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Literal

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.calls import settings as call_setting
from llm_bawt.calls.handover import HandoverTicket, clean_note, display_names, match_bot, turn_messages

from .bot_access_identity import current_turn_id, current_turn_trigger_message_id, signed_caller
from .registry import mcp
from .task_api import BASE_URL
from .tool_access import Access
from ..redis_clients import connect_async, redis_url

if TYPE_CHECKING:
    from llm_bawt.delivery.user_request import UserRequest

log = logging.getLogger(__name__)

SWITCH_SECONDS = 10
LOOKUP_SECONDS = 2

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


async def _voice_server(method: str, path: str, *, seconds: float, body: dict | None = None) -> dict:
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from llm_bawt.bawthub_auth import service_auth

    async with httpx.AsyncClient(verify=shared_tls()) as http:
        response = await http.request(
            method, BASE_URL.rstrip("/") + "/api/v1/internal/voice/" + path,
            headers={"X-Agent-Cron": "call-switch"},
            json=body, timeout=seconds, auth=service_auth())
        response.raise_for_status()
        return response.json()


async def _request_switch(body: dict) -> dict:
    return await _voice_server("POST", "calls/switch", seconds=SWITCH_SECONDS, body=body)


async def on_call(user_id: str, bot_id: str) -> bool:
    """Whether the user is on a live call with this bot. False when the voice server can't say."""
    try:
        sessions = (await _voice_server("GET", "sessions", seconds=LOOKUP_SECONDS))["sessions"]
    except Exception as error:
        log.warning("live calls could not be read: %s", type(error).__name__)
        return False
    want = (user_id.lower(), bot_id.lower())
    return any(((s.get("user_id") or "").lower(), (s.get("bot_id") or "").lower()) == want for s in sessions)


@mcp.tool(
    access=Access.ACTS_ON_BOT,
    description=(
        "Hand the user's live voice call to another bot, only when the user asks in this call to talk "
        "to it ('put Sam on'); mentioning a bot is not asking. Call right away and silently: "
        "the other bot picks up by voice. to_bot: the name exactly as said or confirmed; never look "
        "it up or swap in another, the tool says when to ask. note: 1-2 sentence recap."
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


async def _ask_window(event: dict) -> dict:
    url = redis_url()
    if not url:
        raise RuntimeError("live events unavailable")
    client = connect_async(url, read_timeout=None)  # waits for the window's answer
    try:
        return await call_setting.ask(client, event)
    finally:
        await client.aclose()


def _words(value: str | float | None) -> str | None:
    text = f"{value:g}" if isinstance(value, float) else str(value if value is not None else "")
    return text.strip() or None


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Read or change call volume, voice, speed, chimes, effort, or speaker. "
        "To switch, set voice_mode: narrator (Narrator), openai (OpenAI Narrator), bot (own voice). "
        "No value reads; confirm only the returned mode. No arguments lists all. "
        "Values also accept up/down or next/back. Off call: bots_profile_patch."
    ),
)
async def call_settings(setting: str | None = None, value: str | float | None = None) -> dict:
    """Read or change a setting of the caller's live voice call."""
    name, wanted = _words(setting), _words(value)
    if wanted and not name:
        return {"error": "Say which setting to change. Call with no arguments to list them."}
    if max(len(name or ""), len(wanted or "")) > call_setting.MAX_TEXT:
        return {"error": f"setting and value take at most {call_setting.MAX_TEXT} characters"}
    try:
        caller = signed_caller()
    except BotAccessError as error:
        return {"error": error.code}
    if not caller.user_id or not await on_call(caller.user_id, caller.bot_id):
        return {"error": "No live call between you and the user was found, so nothing was read or changed.",
                "next": "To change the voice you speak with, use bots_profile_patch on your own slug: "
                        "find_voice='British man' lists voices, then changes={'default_voice': '<id>'}."}
    try:
        answer = await _ask_window(call_setting.new_event(
            bot_id=caller.bot_id, user_id=caller.user_id, setting=name, value=wanted))
        if answer.get("setting") == "voice_mode" and wanted is None and not answer.get("error"):
            answer = {**answer, "note": "Only read; nothing changed. If asked to switch, call again with "
                      "value='narrator', 'openai' or 'bot' for the mode requested."}
        return answer
    except Exception:
        log.warning("call_settings: the call's window could not be asked", exc_info=True)
        return {"error": "The app could not be reached. Read the setting again before saying it changed."}


def _asked(bot_id: str, user_id: str) -> tuple[UserRequest | None, str | None]:
    """The user's own message in this turn, and the id of the one they typed (None: not in a chat).

    A private conversation saves no messages: the id is then what started the turn, and
    the window knows whether the user sent it.
    """
    from llm_bawt.delivery.user_request import user_request
    from llm_bawt.sessions.private_prompts import turn_is_private
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    turn_id = current_turn_id(bot_id, user_id)
    if not turn_id:
        return None, None
    engine = get_shared_engine(Config())
    if asked := user_request(engine, turn_id, user_id):
        return asked, asked.message_id
    return None, current_turn_trigger_message_id(bot_id, user_id) if turn_is_private(engine, turn_id) else None


async def asked_in(caller, live: bool) -> tuple[UserRequest | None, str | None]:
    """The user's own message in this turn, and the id of the one whose window should act.

    The id is None when there is none, and on a call unless they typed it: then the
    call's own window acts.
    """
    asked, message_id = await asyncio.to_thread(_asked, caller.bot_id, caller.user_id)
    return asked, None if live and not (asked and asked.typed) else message_id


#: About the call itself, so they need one.
_ON_CALL_ONLY = frozenset({"hang_up", "stop_playback"})

_BOX_HANGS_UP = {
    "done": "The speaker box ends the call by itself once you stop speaking. End with one short goodbye, unless you "
            "have already said it. If the user says something else first, the call stays on.",
}


async def _box_hangs_up(caller, user_wrote: bool) -> bool:
    """Whether a speaker box, which has no app window, took the request to end its call (TASK-5215)."""
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    trigger = current_turn_trigger_message_id(caller.bot_id, caller.user_id)
    said = await asyncio.to_thread(
        turn_messages, get_shared_engine(Config()), caller.bot_id, trigger) if trigger else []
    answer = await _voice_server("POST", "calls/hang-up", seconds=SWITCH_SECONDS, body={
        "user": caller.user_id, "bot": caller.bot_id, "message_ids": said, "user_wrote": user_wrote})
    return bool(answer["asked"])


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Act in the user's app when they ask, in chat or on a call. Calls only: stop_playback, hang_up (call it, then "
        "say goodbye; goodbye alone won't end it). "
        "text: words for open_search or write_message (left unsent), or a bot for pin_chat (default you), add_pane, remove_pane. "
        "Pages: ui_navigate. Claim only what it confirms."
    ),
)
async def call_action(
    action: Literal[
        "hang_up", "stop_playback", "back", "close_popup", "open_conversations", "open_events", "open_search",
        "write_message", "next_bot", "previous_bot", "pin_chat", "unpin_chat", "add_pane", "remove_pane",
    ],
    text: str | None = None,
) -> dict:
    """Hang up, or open, close or fill something in the window the user is asking from."""
    words = _words(text)
    if len(words or "") > call_setting.MAX_ACTION_TEXT:
        return {"error": f"text takes at most {call_setting.MAX_ACTION_TEXT} characters"}
    if action in ("write_message", "add_pane", "remove_pane") and not words:
        return {"error": f"{action} needs text."}
    try:
        caller = signed_caller()
    except BotAccessError as error:
        return {"error": error.code}
    live = bool(caller.user_id) and await on_call(caller.user_id, caller.bot_id)
    if not live and (action in _ON_CALL_ONLY or not caller.user_id):
        return {"error": "No live call between you and the user was found, so nothing was done."}
    try:
        asked, message_id = await asked_in(caller, live)
        if action == "hang_up" and await _box_hangs_up(caller, asked is not None):
            return dict(_BOX_HANGS_UP)
        if action in _ON_CALL_ONLY:
            message_id = None
        elif not live and not message_id:
            return {"error": "The user did not ask for this in this turn, so nothing was done."}
        return await _ask_window(call_setting.action_event(
            bot_id=caller.bot_id, user_id=caller.user_id, action=action, text=words,
            user_wrote=asked is not None, message_id=message_id))
    except Exception:
        log.warning("call_action: the user's window could not be asked", exc_info=True)
        return {"error": "The app could not be reached. Don't say it was done."}
