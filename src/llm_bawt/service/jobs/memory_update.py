"""The nightly memory update job (TASK-4089): a chat bot goes over its day.

From 3 AM on a person's clock (UTC where that isn't known), a bot with Memory on
reads what they said to each other since last time, on its own model
(``own_model``), and updates what it remembers. Nights it missed are read one
day at a time, oldest first. ``memory.memory_update`` says what it may change.

Like dreams, it has no ``scheduled_jobs`` row: what is due is worked out from
the messages and ``companion_memory_updates``.
"""
from __future__ import annotations

import logging
import time
from datetime import UTC, datetime
from typing import Any

from ...memory import companion_memories as memories
from ...memory import memory_update as updates
from ...user_time_zone import user_time_zone
from .own_model import CannotAsk, active_chat_bots, can_ask, model_ref, own_model, user_name

log = logging.getLogger(__name__)

CHECK_SECONDS = 15 * 60
#: Days one person gets per run, so a long catch-up shares the job pool.
PER_RUN = 12
MAX_TOKENS = 8000
TEMPERATURE = 0.3
#: A guess on the low side, so a prompt never outgrows the model's window.
CHARS_PER_TOKEN = 3


def _zone(config: Any, user_id: str) -> str:
    return user_time_zone(config, user_id) or "UTC"


def _due(config: Any, engine, bot_id: str) -> list[str]:
    now = time.time()
    with engine.connect() as conn:
        return [user for user in updates.people(conn, bot_id)
                if updates.is_due(conn, bot_id, user, until=updates.last_night(now, _zone(config, user)), now=now)]


def bots_due(service: Any) -> list[str]:
    """Active chat bots with Memory on, a day to go over, and a model that can do it."""
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    return [bot.slug for bot in active_chat_bots(service, memories.memory_on)
            if _due(service.config, engine, bot.slug) and can_ask(service, bot)]


def run(service: Any, bot_id: str, *, person: str | None = None, now_too: bool = False,
        accept: str | None = None) -> dict[str, Any]:
    """Go over what ``bot_id`` hasn't yet. The result counts changes and never quotes one.

    ``person`` keeps it to one person's conversations. ``now_too`` is their Update
    now: it reads up to this moment and doesn't wait for a retry's time.
    ``accept`` is the id of one refused update that may change as much as it
    wants; every other day and person keeps the limit.
    """
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    bot = BotManager(service.config).get_bot(bot_id)
    if not memories.memory_on(service.config, bot):
        return {"skipped": True, "reason": "Memory is off"}
    result: dict[str, Any] = {"days": 0, "added": 0, "revised": 0, "retired": 0, "refused": 0, "failed": []}
    with engine.connect() as conn:
        people = [user for user in updates.people(conn, bot_id)
                  if person is None or memories.person_key(user) == memories.person_key(person)]
    for user in people:
        for _ in range(PER_RUN):
            if not _one_stretch(service, engine, bot, user, result, now_too, accept):
                break
    if result["failed"]:
        result["error"] = result["failed"][0]
    return result


def _one_stretch(service: Any, engine, bot: Any, user_id: str, result: dict[str, Any], now_too: bool,
                 accept: str | None = None) -> bool:
    """Go over this person's next stretch. False when there is none, or it didn't finish."""
    from ..maintenance_health import safe_detail

    now, zone = time.time(), _zone(service.config, user_id)
    night = updates.last_night(now, zone)
    room = service.config.resolve_context_budget(model_ref(service, bot))[2] * CHARS_PER_TOKEN
    with engine.begin() as conn:
        stretch = updates.next_stretch(conn, bot.slug, user_id, until=now if now_too else night, zone=zone,
                                       max_chars=min(updates.MAX_STRETCH_CHARS, max(room // 2, 1)))
        held = updates.claim(conn, bot.slug, user_id, stretch, now=now, force=now_too) if stretch else None
    if held is None:
        return False
    _show(service, engine, bot, user_id)
    try:
        with engine.connect() as conn:
            known = updates.shown(memories.kept(conn, bot.slug, user_id),
                                  min(updates.MAX_SHOWN_CHARS, max(room // 4, 0)))
        reply = {"add": [], "revise": [], "drop": []}
        if stretch.lines:
            reply = _ask(own_model(service, bot, job="memory_update", max_tokens=MAX_TOKENS),
                         updates.build_prompt(bot.slug, user_name(service, user_id), stretch, known))
        with engine.begin() as conn:
            changes = updates.apply(conn, held, reply, known, now=time.time(),
                                    next_try=night + updates.DAY_SECONDS, accept=accept)
    except Exception as error:  # noqa: BLE001 - it stays due and is retried
        # A database error can carry the conversation in its parameters.
        ours = isinstance(error, (updates.UpdateFailed, CannotAsk))
        detail = str(error) if ours else safe_detail(error)
        log.warning("Memory update for bot %s failed (try %s): %s", bot.slug, held.attempts, detail)
        result["failed"].append(detail)
        with engine.begin() as conn:
            updates.give_up(conn, held, detail, now=time.time())
        _show(service, engine, bot, user_id)
        return False
    if changes is None:  # another worker took over an update that ran too long
        return False
    if changes.refused:
        log.warning("Memory update for bot %s refused: %s", bot.slug, changes.refused)
        result["refused"] += 1
    else:
        result["days"] += 1
        for kind in ("added", "revised", "retired"):
            result[kind] += len(getattr(changes, kind))
    _show(service, engine, bot, user_id, [*changes.added, *changes.revised, *changes.retired])
    return not changes.refused


def _ask(ask, prompt: str) -> dict[str, list[dict[str, Any]]]:
    """The model's changes, asked once more after a blank or unreadable reply."""
    try:
        return updates.parse(ask(prompt, TEMPERATURE))
    except updates.UpdateFailed:
        return updates.parse(ask(prompt, TEMPERATURE))


# ------------------------------------------------------------ the Memories page

_CANT = ("This bot's model runs on a subscription sign-in, which can't be used outside a chat, so there is no"
         " nightly update. It still remembers what you ask it to.")


def status(service: Any, bot: Any, user_id: str) -> dict[str, Any]:
    """For one person: whether memory is on, when it last saved, what each update changed and what is wrong."""
    from ...utils.db import get_shared_engine

    now = time.time()
    with get_shared_engine(service.config).connect() as conn:
        recent, saved = updates.recent(conn, bot.slug, user_id), updates.last_saved(conn, bot.slug, user_id)
    able = can_ask(service, bot)
    stuck = next((r for r in recent if r["status"] in ("waiting", "refused")), None)
    return {
        "on": memories.memory_on(service.config, bot),
        "can_update": able, "cannot_update_reason": None if able else _CANT,
        "updating": any(r["status"] == "claimed" and now - r["tried_at"] < updates.LEASE_SECONDS for r in recent),
        "last_saved_at": _iso(saved),
        "problem": stuck and {"update_id": stuck["id"], "kind": "refused" if stuck["status"] == "refused" else "failed",
                              "detail": stuck["last_error"], "since": _iso(stuck["failing_since"]),
                              "day": stuck["day"].isoformat(), "retry_at": _iso(stuck["retry_at"])},
        "updates": [{"id": r["id"], "user_id": r["user_id"], "day": r["day"].isoformat(), "status": r["status"],
                     "at": _iso(r["finished_at"] or r["tried_at"]), "added": r["added"], "revised": r["revised"],
                     "retired": r["retired"], "error": r["last_error"]} for r in recent],
    }


def _iso(at: float | None) -> str | None:
    return datetime.fromtimestamp(float(at), tz=UTC).isoformat() if at is not None else None


def for_json(memory: dict[str, Any]) -> dict[str, Any]:
    """A memory for the page. Its zoneless UTC times say so."""
    return {k: v.replace(tzinfo=UTC).isoformat() if isinstance(v, datetime)
            else v.isoformat() if hasattr(v, "isoformat") else v for k, v in memory.items()}


def publish(service: Any, bot: Any, user_id: str, changed: list[dict[str, Any]]) -> None:
    """Send this person's open Memories pages the new status and the memories that changed."""
    from ...redis_clients import publish_ui_event

    publish_ui_event(bot.slug, user_id, {
        "_type": "companion_memory", "bot_id": bot.slug, "user_id": user_id, "ts": time.time(),
        "status": status(service, bot, user_id), "memories": [for_json(m) for m in changed]}, service.config)


def _show(service: Any, engine, bot: Any, user_id: str, ids: list[str] | None = None) -> None:
    changed: list[dict[str, Any]] = []
    if ids:
        with engine.connect() as conn:
            changed = memories.for_page(conn, bot.slug, user_id, ids)
    try:
        publish(service, bot, user_id, changed)
    except Exception:  # noqa: BLE001 - the saved update stands; pages catch up on resync
        log.warning("Memory update of bot %s not shown live", bot.slug, exc_info=True)
