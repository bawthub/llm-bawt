"""The dreams job (TASK-4061): at most one dream a night, on the bot's own model.

A bot dreams about a person from 2 AM on that person's clock, and only if they
talked to it since 2 AM the night before (TASK-4106). Someone still talking then
gets theirs once they stop. A night missed until :data:`NIGHT_ENDS` is skipped.

Every call goes to the model the bot is bound to, with the bot's personality,
through a client that knows nothing of its conversation: no thread, tools,
delivery or saved history. A bot whose model has no such client has no dreams;
nothing else ever stands in for it.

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
from typing import Any
from zoneinfo import ZoneInfo

from ...memory import dreams
from ...memory.dream_recipe import AVOID_LAST, MAX_TOKENS, DreamFailed, draw_scraps, make_dream
from ...runtime_setting_resolution import resolve_bot_runtime_setting
from ...user_time_zone import user_time_zone

log = logging.getLogger(__name__)

#: People one bot dreams about per run; the rest wait for the next one.
PER_RUN = 3
#: The person's own clock. A 2 AM that daylight saving skips is the moment it jumps.
NIGHT_STARTS, NIGHT_ENDS = clock(2), clock(6)
#: How long someone up late is quiet before the bot dreams, from their last message.
QUIET_SECONDS = 30 * 60
CHECK_SECONDS = 15 * 60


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
    from ...bot_tags import BehaviorTag, BotTags
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    tags = BotTags(engine).snapshot()
    return [bot.slug for bot in BotManager(service.config).list_bots()
            if _dreams_on(service.config, bot) and not tags.has(bot.slug, BehaviorTag.INACTIVE)
            and _waiting(service.config, engine, bot.slug)
            and _can_dream(service, bot)]


def _can_dream(service: Any, bot: Any) -> bool:
    """Whether the bot's model can be called alone. No model, or one on a
    subscription sign-in, is an ordinary bot that doesn't dream, not a failure."""
    from ..background_clients import has_background_client

    try:
        return has_background_client(service.config, _model_ref(service, bot))
    except ValueError as error:  # no model to use
        log.debug("Bot %s has no model to dream with: %s", bot.slug, error)
        return False


def _model_ref(service: Any, bot: Any) -> str:
    from ...model_catalog import bot_model_ref

    return bot_model_ref(service.config, bot) or service._resolve_request_model(None, bot.slug, False)[0]


def _own_model(service: Any, bot: Any):
    """``ask(prompt, temperature)`` on the bot's own model, or :class:`DreamFailed`."""
    from ...core.base import bot_base_prompt
    from ...models.message import Message

    ref = _model_ref(service, bot)
    client, _ = service._get_background_client(model_override=ref, job="dreams")
    if client is None:
        raise DreamFailed(f"{ref} can't be called outside a conversation")
    personality = (bot_base_prompt(service.config, bot) or "").strip()

    def ask(prompt: str, temperature: float) -> str:
        messages = [Message(role="system", content=personality)] if personality else []
        return client.query(messages=[*messages, Message(role="user", content=prompt)],
                            plaintext_output=True, stream=False,
                            max_tokens=MAX_TOKENS, temperature=temperature)

    return ask


def _user_name(service: Any, user_id: str) -> str:
    from ...profiles import EntityType
    from ..dependencies import get_profile_manager

    profile = get_profile_manager(service.config).get_profile(EntityType.USER, user_id)
    return " ".join((getattr(profile, "display_name", None) or "").split()) or "The person you talk with"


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
                recent = dreams.recent_recipes(conn, bot_id, held.user_id, AVOID_LAST)

            def draw():
                with engine.connect() as conn:
                    return draw_scraps(conn, held)

            content, gist, recipe = make_dream(
                _own_model(service, bot), bot_id=bot_id, user_name=_user_name(service, held.user_id),
                draw=draw, recent=recent)
            with engine.begin() as conn:
                saved = dreams.publish(conn, held, content=content, gist=gist, recipe=recipe, now=time.time())
            result["dreamed" if saved else "superseded"] += 1
            if saved:
                _show(engine, held)
        except Exception as error:  # noqa: BLE001 - retried later; the next person still gets theirs
            # A database error can carry the dream in its parameters.
            detail = str(error) if isinstance(error, DreamFailed) else f"{type(error).__name__}: {safe_detail(error)}"
            log.warning("Dream for bot %s failed (try %s): %s", bot_id, held.attempts, detail)
            result["failed"].append(detail)
            with engine.begin() as conn:
                dreams.give_up(conn, held, detail, now=time.time())
    if result["failed"] and not result["dreamed"]:
        result["error"] = result["failed"][0]
    return result
