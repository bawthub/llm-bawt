"""The dreams job (TASK-4061): at most one dream a night, on the bot's own model.

A bot dreams about a person from 2 AM on that person's clock, and only if they
talked to it since 2 AM the night before (TASK-4106). Someone still talking then
gets theirs once they stop. A night missed until :data:`NIGHT_ENDS` is skipped.

Every call goes to the bot's own model (``own_model``); a bot whose model can't
be called alone has no dreams.

The scheduler looks every :data:`CHECK_SECONDS`. That check has no
``scheduled_jobs`` row: a release that doesn't know a row's job type can't read
any of its jobs, so going back to one would stop them all. What is owed is
worked out from the messages and ``bot_dreams``, so nothing else has to be kept.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from datetime import time as clock
from functools import partial
from typing import Any
from zoneinfo import ZoneInfo

from ...memory import dreams
from ...memory.dream_recipe import (
    AVOID_LAST, MAX_TOKENS, DreamFailed, dream_prompt, make_dream, waking_talk, write_dream,
)
from ...runtime_setting_resolution import resolve_bot_runtime_setting
from ...user_time_zone import user_time_zone
from .own_model import CannotAsk, active_chat_bots, can_ask, model_ref, own_model

log = logging.getLogger(__name__)

#: People one bot dreams about per run; the rest wait for the next one.
PER_RUN = 3
#: The person's own clock. A 2 AM that daylight saving skips is the moment it jumps.
NIGHT_STARTS, NIGHT_ENDS = clock(2), clock(6)
#: How long someone up late is quiet before the bot dreams, from their last message.
QUIET_SECONDS = 30 * 60
CHECK_SECONDS = 15 * 60
#: Kept free of conversation for the writing prompt.
PROMPT_TOKENS = 1000


def _dreams_on(config: Any, bot: Any) -> bool:
    return bot.bot_type == "chat" and resolve_bot_runtime_setting(config, bot.slug, "dreams") is True


def _night(now: float, zone: str | None) -> tuple[float, float] | None:
    """When last night and tonight started, or None by day or where the time isn't known."""
    if zone is None:
        return None
    tz = ZoneInfo(zone)
    today = datetime.fromtimestamp(now, tz).date()
    last, start, end = (datetime.combine(day, at, tz).timestamp() for day, at in (
        (today - timedelta(days=1), NIGHT_STARTS), (today, NIGHT_STARTS), (today, NIGHT_ENDS)))
    return (last, start) if start <= now < end else None


def _waiting(config: Any, engine, bot_id: str) -> list[dict[str, Any]]:
    """The people this bot owes a dream now, each as their last message."""
    now = time.time()
    with engine.connect() as conn:
        quiet = dreams.quiet_users(conn, bot_id, quiet_seconds=QUIET_SECONDS, now=now)
    owed = []
    for last in quiet:
        night = _night(now, user_time_zone(config, last["user_id"]))
        if night and last["at"] >= night[0] and (last["dreamed_at"] or 0) < night[1]:
            owed.append(last)
    return owed


def bots_owed_a_dream(service: Any) -> list[str]:
    """Active chat bots with Dreams on, a person to dream about tonight, and a model that can dream."""
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    return [bot.slug for bot in active_chat_bots(service, _dreams_on)
            if _waiting(service.config, engine, bot.slug) and can_ask(service, bot)]


def _conversation(service: Any, bot: Any, user_id: str) -> list[Any]:
    """What the bot would carry into its next reply to this user, without its dreams.

    Its summaries and recent messages go in whatever it is set to carry from one
    conversation to the next: a dream is not a conversation.
    """
    from ...core.base import bot_base_prompt
    from ...memory.history import HistoryManager
    from ...memory.postgresql_short_term import PostgreSQLShortTermManager
    from ...utils.token_estimate import estimate_message_tokens

    config = service.config
    history = HistoryManager(
        client=None, config=config, bot_id=bot.slug, user_id=user_id,
        db_backend=PostgreSQLShortTermManager(config, bot_id=bot.slug, user_id=user_id),
        settings_getter=partial(resolve_bot_runtime_setting, config, bot.slug))
    history.load_history()
    budget = config.resolve_context_budget(model_ref(service, bot))[2]
    if budget > 0:
        budget = max(1, budget - PROMPT_TOKENS - estimate_message_tokens(bot_base_prompt(config, bot) or ""))
    return waking_talk(history.build_context_payload(
        delivery="seed", max_tokens=budget, include_dreams=False).seed_messages)


def _show(engine, held: dreams.Claim) -> None:
    """Put the finished dream in every open chat window."""
    from ...sessions.session_events import publish_dream

    with engine.connect() as conn:
        dream = dreams.by_id(conn, held.bot_id, held.user_id, held.id)
    if dream is not None:
        publish_dream(held.bot_id, held.user_id, dreams.for_chat(dream))


def run_dreams(service: Any, bot_id: str) -> dict[str, Any]:
    """Give ``bot_id`` the dreams it is owed. The result never quotes one."""
    from ...bots import BotManager
    from ...utils.db import get_shared_engine
    from ..health.maintenance import safe_detail

    engine = get_shared_engine(service.config)
    bot = BotManager(service.config).get_bot(bot_id)
    if bot is None or not _dreams_on(service.config, bot):
        return {"skipped": True, "reason": "Dreams are off"}
    result: dict[str, Any] = {"dreamed": 0, "superseded": 0, "failed": []}
    for last in _waiting(service.config, engine, bot_id)[:PER_RUN]:
        with engine.begin() as conn:
            held = dreams.claim(conn, bot_id, last, now=time.time())
        if held is None:
            continue
        try:
            with engine.connect() as conn:
                recent = dreams.recent(conn, bot_id, held.user_id, AVOID_LAST)
            content, gist, recipe = make_dream(
                own_model(service, bot, job="dreams", max_tokens=MAX_TOKENS),
                bot_id=bot_id, conversation=_conversation(service, bot, held.user_id), recent=recent)
            seen = [past["id"] for past in recent]
            with engine.begin() as conn:
                made_of = dreams.sources(conn, bot_id, recipe["source_message_ids"], seen)
                if made_of is None:
                    raise DreamFailed("something it was dreamed with is gone")
                recipe |= {"source_message_ids": made_of, "recent_dream_ids": seen}
                saved = dreams.publish(conn, held, content=content, gist=gist, recipe=recipe, now=time.time())
            result["dreamed" if saved else "superseded"] += 1
            if saved:
                _show(engine, held)
        except Exception as error:  # noqa: BLE001 - retried later; the next person still gets theirs
            # A database error can carry the dream in its parameters.
            ours = isinstance(error, (DreamFailed, CannotAsk))
            detail = str(error) if ours else f"{type(error).__name__}: {safe_detail(error)}"
            log.warning("Dream for bot %s failed (try %s): %s", bot_id, held.attempts, detail)
            result["failed"].append(detail)
            with engine.begin() as conn:
                dreams.give_up(conn, held, detail, now=time.time())
    if result["failed"] and not result["dreamed"]:
        result["error"] = result["failed"][0]
    return result


def dream_on_request(service: Any, bot_id: str, user_id: str) -> dict[str, str]:
    """A dream the user asked for (TASK-4517), whether or not Dreams is on. Saves nothing.

    ``{"dream"}`` from the bot's own model, or for a model that can't be called
    alone ``{"prompt"}``, with which the bot writes one in its own turn, where it
    already has the conversation.
    """
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    bot = BotManager(service.config).get_bot(bot_id)
    if bot is None:
        raise DreamFailed("that bot doesn't exist")
    with engine.connect() as conn:
        recent = dreams.recent(conn, bot_id, user_id, AVOID_LAST)
    if not can_ask(service, bot):
        return {"prompt": dream_prompt(bot_id, recent)[0]}
    ask = own_model(service, bot, job="dreams", max_tokens=MAX_TOKENS)
    conversation = _conversation(service, bot, user_id)
    return {"dream": write_dream(ask, bot_id=bot_id, conversation=conversation, recent=recent)[0]}
