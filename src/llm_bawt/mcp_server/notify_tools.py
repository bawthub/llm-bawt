"""``notify_user``: push to the user's phone (TASK-1531), by web push to the
devices they enabled in BawtHub and through Home Assistant if set up (TASK-2812).

The caller must be a signed turn (or approved/service) identity for
``bot_id``: no credential, one that doesn't open, or one for another bot is
refused rather than trusting the ``bot_id`` argument. Unknown bots are
refused, and an unreadable tag snapshot refuses everyone. A private bot pushes
like any other; ``notifications_list`` keeps its entries from other bots.
Every call, refused or not, writes one ``notify_log`` audit row. A push that
reached a phone also gets one BawtHub bell entry (TASK-2002).

``ring`` calls the user's phone (TASK-4242), only in a turn where they wrote to
the bot themselves (:mod:`llm_bawt.delivery.user_request`), and once per message, now or
later (``schedule_wakeup``).
"""
from __future__ import annotations

import asyncio
from typing import Annotated, Literal

import httpx
from agent_bridge.shared_tls import shared_tls
from mcp.types import ToolAnnotations
from pydantic import Field

from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_tags import BotTags
from llm_bawt.integrations import notify as notify_module
from llm_bawt.integrations import notify_bell, notify_web_push
from llm_bawt.integrations.notify import Notifier
from llm_bawt.integrations.notify_store import NotifyStore
from llm_bawt.utils.config import Config
from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access

Identifier = Annotated[str, Field(min_length=1, max_length=64)]


def _store(config) -> NotifyStore:
    from llm_bawt.utils.db import get_shared_engine
    return NotifyStore(get_shared_engine(config))


def _http() -> httpx.AsyncClient:
    return httpx.AsyncClient(verify=shared_tls())


def _bell_http() -> httpx.AsyncClient:
    return notify_bell.bell_http()


def _check(bot_id: str):
    """``(refusal, caller)``: why this caller may not notify as ``bot_id``, or None."""
    try:
        caller = signed_caller(bot_id)
    except BotAccessError as error:
        return f"refused:{error.code}", None
    tags = BotTags().snapshot()
    if not tags.available:
        return "refused:policy_unavailable", None
    if bot_id not in tags.known_bots:
        return "refused:unknown_bot", None
    return None, caller


def _is_reminder(store: NotifyStore, bot_id: str, user_id: str) -> bool:
    """Whether the calling turn is a reminder the system already alerts for (TASK-4087)."""
    from llm_bawt.service.reminder_alert import is_reminder_turn
    from .bot_access_identity import current_turn_id

    turn_id = current_turn_id(bot_id, user_id)
    if not turn_id:
        return False
    try:
        return is_reminder_turn(store.engine, turn_id)
    except Exception:  # a second alert beats none
        notify_bell.logger.warning("notify: reminder check failed", exc_info=True)
        return False


#: Why a bot was refused a ring; ``schedule_wakeup`` says the same.
RING_NOT_ASKED = ("only the user can ask for a call, in a message of their own in this turn. "
                  "This turn has none: another bot, a system notice or a wake-up started it")
RING_USED = "one message from the user is one call, and this one already has its call, now or scheduled"
CANNOT_RING = ("none of the user's devices can ring (only the phone app can, once it is up to date "
               "and has notifications on)")


async def no_phone_note(user_id: str, shows: str) -> str | None:
    """What a tool that sets up a later alert tells the bot when no push can arrive (TASK-5070).

    ``shows`` is where the user will find it instead. None when a push has
    somewhere to go, or when that couldn't be checked.
    """
    if await notify_module.can_alert(Config(), user_id) is not False:
        return None
    return ("The user has no phone or other device with notifications on, so nothing can alert them outside "
            f"BawtHub. If this is to tell them something, don't promise a phone alert: say it will show {shows}, "
            "and offer once to help connect their phone, on [the Phone app page](/settings/phone-app).")


def ring_request(engine, bot_id: str, user_id: str) -> str | None:
    """The user's own message that lets this turn ring them, or None. Never on the bot's word."""
    from llm_bawt.delivery.user_request import user_request_id
    from .bot_access_identity import current_turn_id

    turn_id = current_turn_id(bot_id, user_id)
    return user_request_id(engine, turn_id, user_id) if turn_id else None


def ring_key(asked: str) -> str:
    return f"ring-{asked}"


def _resolve_link(link: str | None, bot_id: str, caller) -> tuple[str | None, str | None]:
    """``(link, refusal)``: every push opens what it is about (TASK-2921).

    An explicit app path (a card, an approval) wins. Otherwise the push opens
    this bot's chat at the message that started the calling turn, so it still
    lands there after hours of newer chat. No resolvable target is refused.
    """
    link = (link or "").strip() or None
    if link:
        return link, None  # the notifier validates and normalizes it
    from urllib.parse import quote
    from .bot_access_identity import current_turn_trigger_message_id
    message_id = current_turn_trigger_message_id(bot_id, caller.user_id)
    if not message_id:
        return None, "refused:no_link"
    return f"/chat/{quote(bot_id, safe='')}?message={quote(message_id, safe='')}", None


async def _record_bell(receipt: dict, *, bot_id: str, user_id: str, message: str,
                       title: str | None, urgency: str, link: str | None, unrung: bool = False) -> None:
    """Best-effort bell entry for a delivered push; never changes the receipt."""
    if not notify_bell.delivered(str(receipt.get("result", ""))) or not receipt.get("id"):
        return
    try:
        sender = await asyncio.to_thread(notify_module.sender_name, bot_id)
        shown_title, shown_message = notify_module.push_text(bot_id, title, message, sender, unrung=unrung)
        async with _bell_http() as http:
            await notify_bell.record_push_bell(
                http, push_id=receipt["id"], bot_id=bot_id, user_id=user_id,
                title=shown_title, message=shown_message,
                urgency=urgency, link=link, result=receipt["result"])
    except Exception as error:  # the push already happened
        notify_bell.logger.warning("notify bell %s not recorded: %s", receipt["id"],
                                   type(error).__name__)


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Push to the user's phone. Only for: a release/deploy finished or "
        "failed, a decision blocking work, or ring. Never routine progress, nor an approval "
        "(BawtHub pushes those). high passes quiet hours. Rate limited; dedupe_key collapses "
        "repeats. link: app path for a card; omitted, it opens this turn's message in your "
        "chat (calls with no turn must pass one)."
    ),
)
async def notify_user(
    bot_id: Identifier,
    message: Annotated[str, Field(min_length=1, max_length=1000)],
    title: Annotated[str | None, Field(max_length=120)] = None,
    urgency: Literal["normal", "high"] = "normal",
    link: Annotated[str | None, Field(max_length=2000)] = None,
    dedupe_key: Annotated[str | None, Field(max_length=128)] = None,
    ring: Annotated[bool, Field(
        description="Call their phone now. Only when they just asked you to.")] = False,
) -> dict:
    """Push a phone notification to the user (web push and/or Home Assistant)."""
    if not message.strip():
        raise ValueError("message must not be blank")
    bot_id = bot_id.strip().lower()
    config = Config()
    store = await asyncio.to_thread(_store, config)
    refusal, caller = await asyncio.to_thread(_check, bot_id)
    if not refusal:
        link, refusal = await asyncio.to_thread(_resolve_link, link, bot_id, caller)
    if refusal:
        row = await asyncio.to_thread(store.record, bot_id, urgency, message, dedupe_key, refusal)
        return {"result": refusal, "id": row}
    if await asyncio.to_thread(_is_reminder, store, bot_id, caller.user_id):
        result = "suppressed:reminder"
        row = await asyncio.to_thread(store.record, bot_id, urgency, message, dedupe_key, result)
        return {"result": result, "id": row,
                "detail": "BawtHub alerts the user with your reply to this reminder; just reply"}
    if ring:
        asked = await asyncio.to_thread(ring_request, store.engine, bot_id, caller.user_id)
        if not asked:
            result = "refused:ring_not_asked"
            row = await asyncio.to_thread(store.record, bot_id, "high", message, dedupe_key, result)
            return {"result": result, "id": row, "detail": RING_NOT_ASKED}
        # A call is from this bot and answering opens its chat, whatever link says.
        # They picked the moment, so it passes quiet hours; one message is one ring.
        link, _ = await asyncio.to_thread(_resolve_link, None, bot_id, caller)
        urgency, dedupe_key = "high", ring_key(asked)
    unrung = ring and await notify_web_push.can_ring(caller.user_id) is False
    async with _http() as http:
        receipt = await Notifier(config, store, http).notify(
            bot_id, message, title=title, urgency=urgency, link=link, dedupe_key=dedupe_key,
            user_id=caller.user_id, requested=ring, ring=ring, unrung=unrung)
    if ring and notify_bell.delivered(receipt["result"]) and not receipt.get("rang"):
        receipt["detail"] = f"it did not ring: {CANNOT_RING}. It went as a normal notification that opens your chat"
    elif ring and receipt["result"] == "suppressed:dedupe":
        receipt["detail"] = RING_USED
    await _record_bell(receipt, bot_id=bot_id, user_id=caller.user_id,
                       message=message, title=title, urgency=urgency, link=link, unrung=unrung)
    return receipt


def _reply_link(store: NotifyStore, bot_id: str, user_id: str) -> str:
    """This bot's chat at the reply the calling turn is writing, whose id is already set."""
    from urllib.parse import quote

    from sqlalchemy import text

    from .bot_access_identity import current_turn_id

    chat = f"/chat/{quote(bot_id, safe='')}"
    turn_id = current_turn_id(bot_id, user_id)
    if not turn_id:
        return chat
    with store.engine.connect() as conn:
        message_id = conn.execute(text("SELECT assistant_message_id FROM turn_logs WHERE id = :turn"),
                                  {"turn": turn_id}).scalar()
    return f"{chat}?message={quote(message_id, safe='')}" if message_id else chat


async def push_picture(bot_id: str, message: str, asset_id: str) -> str:
    """Push a picture this bot just made, like a picture text (TASK-4260)."""
    return await _push_reply(bot_id, message, picture=asset_id)


async def push_question(bot_id: str, message: str, *, part: str) -> str:
    """Push something only the user can answer now; it opens this turn's reply at ``part`` (TASK-4620)."""
    return await _push_reply(bot_id, message, part=part)


async def _push_reply(bot_id: str, message: str, *, picture: str | None = None, part: str | None = None) -> str:
    """Push about the reply this turn is writing.

    Same quiet hours, limits, audit row and bell entry as ``notify_user``.
    Returns what happened, in words the bot can act on.
    """
    config = Config()
    store = await asyncio.to_thread(_store, config)
    refusal, caller = await asyncio.to_thread(_check, bot_id)
    if not refusal and await asyncio.to_thread(_is_reminder, store, bot_id, caller.user_id):
        refusal = "suppressed:reminder"
    if refusal:
        await asyncio.to_thread(store.record, bot_id, "normal", message, None, refusal)
        return f"not sent ({refusal})"
    link = await asyncio.to_thread(_reply_link, store, bot_id, caller.user_id)
    if part and "?message=" in link:
        link += f"&part={part}"
    async with _http() as http:
        receipt = await Notifier(config, store, http).notify(
            bot_id, message, link=link, user_id=caller.user_id,
            picture=picture)
    await _record_bell(receipt, bot_id=bot_id, user_id=caller.user_id, message=message,
                       title=None, urgency="normal", link=link)
    result = receipt["result"]
    return "sent" if notify_bell.delivered(result) else f"not sent ({result})"


NotificationKind = Literal["bot_reply", "push", "approval", "agent_task", "alert", "other"]


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Read-only bell history (replies, pushes, approvals, tasks, alerts). Filter kind, "
        "since, limit."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def notifications_list(
    bot_id: Identifier,
    kind: NotificationKind | None = None,
    since: str | None = None,
    limit: Annotated[int, Field(ge=1, le=100)] = 20,
) -> dict:
    """Read what the user's notification bell recorded (TASK-2066). Read-only."""
    try:
        caller = signed_caller()
    except BotAccessError as error:
        return {"error": error.code}
    tags = await asyncio.to_thread(lambda: BotTags().snapshot())
    if not tags.available:
        return {"error": "policy_unavailable"}
    hidden = tags.private_bots - {caller.bot_id}
    params = {"user": caller.user_id, "limit": str(limit), "exclude_bot": sorted(hidden)}
    for key, value in (("kind", kind), ("since", since)):
        if value:
            params[key] = value
    async with _bell_http() as http:
        response = await http.get("/internal/notifications", params=params)
    if not response.is_success:
        try:
            detail = response.json().get("error")
        except ValueError:
            detail = None
        return {"error": detail or f"HTTP {response.status_code}"}
    body = response.json()
    # The query already leaves these out; a BawtHub too old to know exclude_bot doesn't.
    return {**body, "items": [item for item in body["items"] if item.get("bot") not in hidden]}
