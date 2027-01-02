"""A bot plays an animation on its own avatar when it chooses to (TASK-4985).

The ``avatar_animation`` tool publishes one ``avatar_animation`` event on the
bot/user stream. Every window showing that bot's avatar plays the move and says
whether it started; only a window knows which moves its avatar has, so it also
answers a request to list them. A window that shows no avatar stays silent. The
request's Redis keys and answer route are those of :mod:`llm_bawt.calls.settings`.

The automatic pick after a reply (``animation_classifier``) is separate, and is
skipped for a turn in which the bot already played a move.
"""
from __future__ import annotations

import asyncio
import json
import time
import uuid
from typing import Any

from llm_bawt import ui_navigation as nav

EVENT_TYPE = "avatar_animation"
TOOL = "avatar_animation"
MAX_NAME = 100
#: A window answers as soon as the move starts; a loading avatar may need the rest.
ANSWER_SECONDS = 3.0
#: After a window that couldn't play it, how long another may still say it did.
UPGRADE_SECONDS = 0.7


def new_event(*, bot_id: str, user_id: str, name: str | None) -> dict:
    return {
        "_type": EVENT_TYPE,
        "request_id": uuid.uuid4().hex,
        "bot_id": bot_id,
        "user_id": user_id,
        "name": name,
        "ts": time.time(),
        "expires_in": nav.EVENT_TTL_SECONDS,
    }


async def ask(client, event: dict) -> dict | None:
    """Publish ``event``; the best answer a window gave, or None when none answered."""
    from agent_bridge.user_events import publish_user_event

    request, answers = nav.request_key(event["request_id"]), nav.ack_key(event["request_id"])
    await client.set(request, nav.owner_value(event["bot_id"], event["user_id"]), ex=nav.KEY_TTL_SECONDS)
    await publish_user_event(client, event["bot_id"], event["user_id"], json.dumps(event, ensure_ascii=False))
    loop = asyncio.get_running_loop()
    deadline = loop.time() + ANSWER_SECONDS
    got: list[dict] = []
    while not _settled(got) and (left := deadline - loop.time()) > 0:
        item = await client.blpop([answers], timeout=left)
        if not item:
            break
        got.append(json.loads(item[1]))
        deadline = min(deadline, loop.time() + UPGRADE_SECONDS)
    await client.delete(request)
    got.extend(json.loads(item) for item in await client.lrange(answers, 0, -1))
    await client.delete(answers)
    lists = [answer for answer in got if "played" not in answer]
    return _settled(got) or (_all_moves(lists) if lists else got[0] if got else None)


def _settled(got: list[dict]) -> dict | None:
    """An answer no other window can better: the move played."""
    return next((a for a in got if a.get("played") is True), None)


def _all_moves(lists: list[dict]) -> dict:
    """What any window's avatar can do: a body in a game also walks, which the one on a page can't."""
    moves: dict[str, dict] = {}
    for answer in lists:
        for move in answer.get("animations") or []:
            moves.setdefault(move["name"], move)
    return {**lists[0], "animations": list(moves.values())}


def played_in_turn(tool_calls: list[dict] | None) -> bool:
    """Whether one of a turn's recorded tool calls played a move."""
    return any(str(call.get("tool") or "").removeprefix("mcp__bawthub__") == TOOL
               and not call.get("is_error") and _says_played(call.get("result"))
               for call in tool_calls or ())


def _says_played(value: Any) -> bool:
    """A tool result in any shape a harness records: text, blocks or ``{"result": "<json>"}``."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return False
        return not isinstance(value, str) and _says_played(value)
    if isinstance(value, list):
        return any(map(_says_played, value))
    if isinstance(value, dict):
        return value.get("played") is True or any(
            _says_played(value[key]) for key in ("text", "result", "content", "structuredContent") if key in value)
    return False
