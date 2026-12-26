"""A bot sees and uses its user's computer through the companion app (TASK-3790).

``computer_use`` publishes one event on the bot/user stream the companion's
page already reads. A companion whose switch is on claims it, does it natively
and posts back the outcome with a fresh screenshot. The switch, its expiry and
Stop live in the companion's native code; this side can only ask.

An action runs at most once: only one companion can claim a request, and only
while the tool is still waiting, so a replayed event does nothing.

One bot at a time (TASK-4495): the claim that lets a companion act also takes
the computer for that bot, so nothing runs on a computer another bot holds.
"""
from __future__ import annotations

import base64
import binascii
import json
import re
import time
import uuid
from collections.abc import Awaitable, Callable

EVENT_TYPE = "computer_use"
ACTIONS = ("screenshot", "click", "type", "key", "scroll", "wait")
DONE, REFUSED, OFF, NO_CLIENT, UNCONFIRMED = "done", "refused", "off", "no_client", "unconfirmed"
BUSY = "busy"

CLAIM_SECONDS = 4.0
#: Long enough to type MAX_TEXT and wait for the screen to settle.
RESULT_SECONDS = 45.0
KEY_TTL_SECONDS = 90
EVENT_TTL_SECONDS = 15
#: Later actions go to the computer the bot last saw, never to another one.
COMPUTER_TTL_SECONDS = 1800
#: A bot keeps a computer this long after its last action, or until its turn ends.
HOLD_SECONDS = 120
#: Tries at a reply when the request or the hold changes under it.
REPLY_TRIES = 5

MAX_TEXT = 2000
MAX_COMPUTER = 128
MAX_MESSAGE = 300
MAX_IMAGE_BYTES = 3 * 1024 * 1024
_REQUEST_ID = re.compile(r"^[0-9a-f]{32}$")


def request_key(request_id: str) -> str:
    return f"computer:req:{request_id}"


def reply_key(request_id: str) -> str:
    return f"computer:reply:{request_id}"


def computer_key(bot_id: str, user_id: str) -> str:
    return f"computer:last:{json.dumps([bot_id, user_id])}"


def hold_key(user_id: str, computer: str) -> str:
    # The companion matches names without case too.
    return f"computer:hold:{json.dumps([user_id, computer.lower()])}"


def claims_key(user_id: str) -> str:
    """Counts the user's claims, going up in the same transaction as each one.

    A request notes the count when it is asked, so a claim numbered above it
    was made later. Never expires: a restart from 0 would reorder them.
    """
    return f"computer:claims:{json.dumps(user_id)}"


def valid_request_id(value: str) -> bool:
    return bool(_REQUEST_ID.match(value or ""))


def owner_fields(bot_id: str, user_id: str) -> dict[str, str]:
    return {"bot_id": bot_id, "user_id": user_id}


def new_event(*, bot_id: str, user_id: str, action: dict, computer: str | None) -> dict:
    return {
        "_type": EVENT_TYPE,
        "request_id": uuid.uuid4().hex,
        "bot_id": bot_id,
        "user_id": user_id,
        "action": action,
        "computer": computer,
        "ts": time.time(),
        "expires_in": EVENT_TTL_SECONDS,
    }


def decode_image(value: str | None) -> bytes | None:
    """The companion's JPEG, or None for none; ValueError for anything else."""
    if not value:
        return None
    if len(value) > MAX_IMAGE_BYTES * 4 // 3 + 4:
        raise ValueError("screenshot too large")
    try:
        data = base64.b64decode(value, validate=True)
    except binascii.Error as exc:
        raise ValueError("bad screenshot") from exc
    if not data.startswith(b"\xff\xd8\xff"):
        raise ValueError("screenshot is not a JPEG")
    return data


async def ask(client, *, bot_id: str, user_id: str, action: dict, computer: str | None = None,
              turn_id: str | None = None) -> dict:
    """Publish one action and return ``{"status", ...}`` from the companion that took it.

    ``turn_id``: the calling turn; its end frees the computer.
    """
    from agent_bridge.user_events import publish_user_event

    last = computer_key(bot_id, user_id)
    target = computer or await client.get(last)
    event = new_event(bot_id=bot_id, user_id=user_id, action=action, computer=target)
    rid = event["request_id"]
    await client.hset(request_key(rid), mapping=owner_fields(bot_id, user_id) | {
        "turn_id": turn_id or "", "asked": await client.get(claims_key(user_id)) or 0})
    await client.expire(request_key(rid), KEY_TTL_SECONDS)
    try:
        await publish_user_event(client, bot_id, user_id, json.dumps(event, ensure_ascii=False))
        outcome = await _collect(client, rid, named=bool(target))
    finally:
        # Closed before answering: a companion that wakes later can't claim it.
        await client.delete(request_key(rid), reply_key(rid))
    outcome.setdefault("computer", target)
    if outcome["status"] in (DONE, REFUSED) and outcome["computer"]:
        await client.set(last, outcome["computer"], ex=COMPUTER_TTL_SECONDS)
    elif outcome["status"] in (OFF, NO_CLIENT):
        await client.delete(last)
    return outcome


async def _collect(client, rid: str, *, named: bool) -> dict:
    import asyncio

    loop = asyncio.get_running_loop()
    deadline = loop.time() + CLAIM_SECONDS
    result = {"status": NO_CLIENT}
    while (remaining := deadline - loop.time()) > 0:
        got = await client.blpop([reply_key(rid)], timeout=remaining)
        if not got:
            break
        reply = json.loads(got[1])
        status = reply["status"]
        if status == "claimed":
            result = {"status": UNCONFIRMED, "computer": reply.get("computer")}
            deadline = loop.time() + RESULT_SECONDS
        elif status in (OFF, BUSY) and not (status == BUSY and named):
            # Another computer may still be free: keep waiting for a claim.
            if result["status"] == NO_CLIENT or (status == BUSY and result["status"] == OFF):
                result = reply
        else:
            return reply
    if result["status"] != UNCONFIRMED and await client.hget(request_key(rid), "claim"):
        # Claimed in the instant the wait ended: it may well have run.
        return {"status": UNCONFIRMED}
    return result


async def record_reply(client, *, request_id: str, bot_id: str, user_id: str, claim: str, reply: dict,
                       turn_ended: Callable[[str], Awaitable[bool]]) -> bool:
    """Push one companion's reply; False when it isn't (or is no longer) its to give.

    ``claim`` names the companion window. The first ``claimed`` takes the
    request and the computer; after that only the same window may report the
    result. A claim on a computer another bot holds is refused, so nothing
    runs there, and the waiting tool is told who has it. ``turn_ended`` says
    whether a holder's turn is over, which frees the computer.

    WATCH makes the checks and the push atomic, against the tool closing the
    request and against another bot taking the computer.
    """
    from redis.exceptions import WatchError

    for _ in range(REPLY_TRIES):
        async with client.pipeline(transaction=True) as pipe:
            try:
                return await _record(pipe, request_id=request_id, owner=owner_fields(bot_id, user_id),
                                     claim=claim, reply=reply, turn_ended=turn_ended)
            except WatchError:
                continue
    return False


async def _record(pipe, *, request_id: str, owner: dict, claim: str, reply: dict, turn_ended) -> bool:
    key, answers = request_key(request_id), reply_key(request_id)
    hold = hold_key(owner["user_id"], reply.get("computer") or "")
    await pipe.watch(key, hold)
    row = await pipe.hgetall(key)
    if {k: row.get(k) for k in owner} != owner:
        return False
    taken, status = row.get("claim"), reply["status"]
    if status == "claimed" and taken:
        return False
    if status in (DONE, REFUSED) and taken != claim:
        return False
    raw = await pipe.get(hold)
    held = json.loads(raw) if raw else None
    claims = claims_key(owner["user_id"])
    if status == "claimed":
        await pipe.watch(claims)
        number = int(await pipe.get(claims) or 0) + 1
    accepted = True
    if status == "claimed" and held and held["bot_id"] != owner["bot_id"]:
        accepted = bool(held["turn_id"]) and await turn_ended(held["turn_id"])
    pipe.multi()
    if not accepted:
        reply = {"status": BUSY, "computer": reply.get("computer"),
                 "held_by": held["bot_id"], "since": held["since"]}
    elif status == "claimed":
        mine = {"bot_id": owner["bot_id"], "turn_id": row.get("turn_id") or ""}
        same = held and {k: held[k] for k in mine} == mine
        pipe.hset(key, "claim", claim)
        pipe.set(claims, number)
        pipe.set(hold, json.dumps(mine | {"since": held["since"] if same else time.time(),
                                          "request": request_id, "number": number}), ex=HOLD_SECONDS)
    elif status == OFF or reply.get("on") is False:
        # Switched off, whoever had it. The companion looked after this request
        # was asked, so a late reply says nothing about a claim made since.
        if held and (held["request"] == request_id or held["number"] <= int(row["asked"])):
            pipe.delete(hold)
    elif held and held["bot_id"] == owner["bot_id"]:
        pipe.expire(hold, HOLD_SECONDS)
    pipe.rpush(answers, json.dumps(reply, ensure_ascii=False))
    pipe.expire(answers, KEY_TTL_SECONDS)
    await pipe.execute()
    return accepted
