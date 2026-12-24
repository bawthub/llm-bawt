"""The dreams job (TASK-4061): one dream per quiet stretch, on the bot's own model.

Every call goes to the model the bot is bound to, with the bot's personality,
through a client that knows nothing of its conversation: no thread, tools,
delivery or saved history. A bot whose model has no such client has no dreams;
nothing else ever stands in for it.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from ...memory import dreams
from ...memory.dream_recipe import AVOID_LAST, MAX_TOKENS, DreamFailed, draw_scraps, make_dream
from ...runtime_settings import RuntimeSettingsResolver

log = logging.getLogger(__name__)

#: People one bot dreams about per run; the rest wait for the next one.
PER_RUN = 3


def dreaming_bots(config: Any) -> list[str]:
    """Chat bots whose Dreams setting is on."""
    from ...bots import BotManager

    return [bot.slug for bot in BotManager(config).list_bots()
            if getattr(bot, "bot_type", None) == "chat"
            and RuntimeSettingsResolver(config, bot=bot).resolve("dreams", False) is True]


def dream_due(engine, bot_id: str, *, quiet_hours: float) -> tuple[bool, str | None]:
    with engine.connect() as conn:
        due = dreams.quiet_users(conn, bot_id, quiet_seconds=quiet_hours * 3600, now=time.time())
    return (True, None) if due else (False, "Nobody has been away long enough since the last dream")


def _own_model(service: Any, bot: Any):
    """``ask(prompt, temperature)`` on the bot's own model, or :class:`DreamFailed`."""
    from ...core.base import bot_base_prompt
    from ...model_catalog import bot_model_ref
    from ...models.message import Message

    ref = bot_model_ref(service.config, bot) or service._resolve_request_model(None, bot.slug, False)[0]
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


def run_dreams(service: Any, bot_id: str, *, quiet_hours: float) -> dict[str, Any]:
    """Give ``bot_id`` the dreams it is owed. The result never quotes one."""
    from ...bots import BotManager
    from ...utils.db import get_shared_engine
    from ..maintenance_health import safe_detail

    engine = get_shared_engine(service.config)
    bot = BotManager(service.config).get_bot(bot_id)
    if bot is None or RuntimeSettingsResolver(service.config, bot=bot).resolve("dreams", False) is not True:
        return {"skipped": True, "reason": "Dreams are off"}
    result: dict[str, Any] = {"dreamed": 0, "superseded": 0, "failed": []}
    with engine.connect() as conn:
        waiting = dreams.quiet_users(conn, bot_id, quiet_seconds=quiet_hours * 3600, now=time.time())
    for last in waiting[:PER_RUN]:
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
