"""A bot reads or changes a setting of its live call (TASK-4515), or acts in the user's app (TASK-4660).

``call_settings`` publishes one ``call_setting`` event on the bot/user stream.
The window running the call claims it, applies it to the live call and answers
with the value it reads back. The window's list (``callSettingList.ts``) decides
what exists and what each setting takes, so names and values only pass through
here. ``call_action`` sends its ``call_action`` event the same way; the window
carries it out (``callActionList.ts``). Asked for in a typed chat, it goes to the
window that sent that message instead (TASK-4913). The request's Redis keys are those of :mod:`llm_bawt.ui_navigation`.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid

from llm_bawt import ui_navigation as nav

EVENT_TYPE = "call_setting"
ACTION_EVENT_TYPE = "call_action"
VRCHAT_EVENT_TYPE = "vrchat"
MAX_TEXT = 200
MAX_ACTION_TEXT = 4000
#: The answer is JSON from the user's own app; this only bounds a bot's turn.
MAX_ANSWER_CHARS = 20_000
#: A ``vrchat`` answer's ``picture`` comes on top: a JPEG as base64.
MAX_PICTURE_CHARS = 2_000_000
CLAIM_SECONDS = 4.0
#: After the claim: the window waits up to 3 s for a change to show, plus its saves.
ANSWER_SECONDS = 10.0

NO_WINDOW = {"error": "The device on the call did not answer, so nothing was changed. It may be asleep or need a reload."}
NO_CHAT_WINDOW = {"error": "The window the user wrote from did not answer, so nothing was done. It may be closed or need a reload. "
                           "Tell them, and give them a link with ui_navigate (path=/chat/<bot> for a chat)."}
UNCONFIRMED = {"error": "The device took the request but did not confirm it. Read the setting again before saying it changed."}

UNCONFIRMED_ACTION = {"error": "The window received the request, but did not confirm whether it worked. Say so; don't say it was done."}
UNCONFIRMED_VRCHAT = {"error": "VRChat was asked, but nothing came back, so you saw nothing. Try once more."}


def new_event(*, bot_id: str, user_id: str, setting: str | None, value: str | None) -> dict:
    return _event(EVENT_TYPE, bot_id, user_id, setting=setting, value=value)


def action_event(*, bot_id: str, user_id: str, action: str, text: str | None, user_wrote: bool,
                 message_id: str | None = None) -> dict:
    """``user_wrote``: the turn has a message of the user's own. A private conversation's is never
    saved, so there the window decides. ``message_id``: only the window that sent it acts; None is
    the window on the call."""
    return _event(ACTION_EVENT_TYPE, bot_id, user_id, action=action, text=text, user_wrote=user_wrote,
                  message_id=message_id)


def vrchat_event(*, bot_id: str, user_id: str, action: str) -> dict:
    return _event(VRCHAT_EVENT_TYPE, bot_id, user_id, action=action)


def _event(kind: str, bot_id: str, user_id: str, **asked: object) -> dict:
    return {
        "_type": kind,
        "request_id": uuid.uuid4().hex,
        "bot_id": bot_id,
        "user_id": user_id,
        **asked,
        "ts": time.time(),
        "expires_in": nav.EVENT_TTL_SECONDS,
    }


async def ask(client, event: dict) -> dict:
    """Publish ``event`` and return the window's answer."""
    from agent_bridge.user_events import publish_user_event

    request, answers = nav.request_key(event["request_id"]), nav.ack_key(event["request_id"])
    await client.set(request, nav.owner_value(event["bot_id"], event["user_id"]), ex=nav.KEY_TTL_SECONDS)
    await publish_user_event(client, event["bot_id"], event["user_id"], json.dumps(event, ensure_ascii=False))
    loop = asyncio.get_running_loop()
    got: list[str] = []
    deadline = loop.time() + CLAIM_SECONDS
    while not _answer(got) and (left := deadline - loop.time()) > 0:
        item = await client.blpop([answers], timeout=left)
        if not item:
            break
        if not got:
            deadline = loop.time() + ANSWER_SECONDS
        got.append(item[1])
    # Closed first, so a window that wakes later can't claim it; then count what got in before.
    await client.delete(request)
    got.extend(await client.lrange(answers, 0, -1))
    await client.delete(answers)
    if answer := _answer(got):
        return answer
    if got:
        return {ACTION_EVENT_TYPE: UNCONFIRMED_ACTION, VRCHAT_EVENT_TYPE: UNCONFIRMED_VRCHAT}.get(event["_type"], UNCONFIRMED)
    return NO_CHAT_WINDOW if event.get("message_id") else NO_WINDOW


def _answer(got: list[str]) -> dict | None:
    return next((json.loads(item) for item in got if item != nav.CLAIMED), None)
