"""The nightly memory update job (TASK-4089): a chat bot goes over its day.

From 3 AM on a person's clock (UTC where that isn't known), a bot with Memory on
reads what they said to each other since last time, on its own model
(``own_model``), and updates what it remembers. Nights it missed are read one
day at a time, oldest first. ``memory.memory_update`` says what it may change.

Like dreams, it has no ``scheduled_jobs`` row: what is due is worked out from
the messages and ``companion_memory_updates``.
"""
from __future__ import annotations

import asyncio
import logging
import time
import uuid
from datetime import UTC, datetime
from typing import Any
from urllib.parse import quote

from ...memory import companion_memories as memories
from ...memory import memory_pauses
from ...memory import memory_update as updates
from ...user_time_zone import user_time_zone
from .own_model import CannotAsk, active_chat_bots, can_ask, has_model, model_ref, own_model, user_name

log = logging.getLogger(__name__)

CHECK_SECONDS = 15 * 60
#: Days one person gets per run, so a long catch-up shares the job pool.
PER_RUN = 12
MAX_TOKENS = 8000
TEMPERATURE = 0.3
#: A guess on the low side, so a prompt never outgrows the model's window.
CHARS_PER_TOKEN = 3


def _zone(config: Any, user_id: str, conn=None) -> str:
    return user_time_zone(config, user_id, connection=conn) or "UTC"


def _due(config: Any, engine, bot_id: str) -> list[str]:
    now = time.time()
    with engine.connect() as conn:
        return [user for user in updates.people(conn, bot_id)
                if updates.is_due(conn, bot_id, user, now=now,
                                  until=updates.last_night(now, _zone(config, user, conn)))]


def bots_due(service: Any) -> list[str]:
    """Active chat bots with Memory on, a day to go over, and a model that can do it."""
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    memory_pauses.settings_changed(service.config)
    return [bot.slug for bot in active_chat_bots(service, memories.memory_on)
            if _due(service.config, engine, bot.slug) and can_ask(service, bot)]


def run(service: Any, bot_id: str, *, person: str | None = None, now_too: bool = False) -> dict[str, Any]:
    """Go over what ``bot_id`` hasn't yet. The result counts changes and never quotes one.

    ``person`` keeps it to one person's conversations. ``now_too`` is their Update
    now: it reads up to this moment and doesn't wait for a retry's time.
    """
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(service.config)
    bot = BotManager(service.config).get_bot(bot_id)
    if not memories.memory_on(service.config, bot):
        return {"skipped": True, "reason": "Memory is off"}
    result: dict[str, Any] = {"days": 0, "added": 0, "revised": 0, "retired": 0, "refused": 0, "failed": []}
    with engine.connect() as conn:
        people = _people(conn, bot_id, person)
    run_id = str(uuid.uuid4())
    for user in people:
        for _ in range(PER_RUN):
            if not _one_stretch(service, engine, bot, user, result, now_too, run_id):
                break
    if result["failed"]:
        result["error"] = result["failed"][0]
    return result


def _people(conn, bot_id: str, person: str | None) -> list[str]:
    """Who the bot talks with, or that one person as their conversations spell them."""
    return [user for user in updates.people(conn, bot_id)
            if person is None or memories.person_key(user) == memories.person_key(person)]


def _one_stretch(service: Any, engine, bot: Any, user_id: str, result: dict[str, Any], now_too: bool,
                 run_id: str) -> bool:
    """Go over this person's next stretch. False when there is none, or it didn't finish."""
    from ..health.maintenance import plain_reason, safe_detail

    now, zone = time.time(), _zone(service.config, user_id)
    night = updates.last_night(now, zone)
    room = service.config.resolve_context_budget(model_ref(service, bot))[2] * CHARS_PER_TOKEN
    with engine.begin() as conn:
        stretch = updates.next_stretch(conn, bot.slug, user_id, until=now if now_too else night, zone=zone,
                                       max_chars=min(updates.MAX_STRETCH_CHARS, max(room // 2, 1)))
        held = updates.claim(conn, bot.slug, user_id, stretch, now=now, force=now_too, run_id=run_id) if stretch else None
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
                                    next_try=night + updates.DAY_SECONDS)
    except Exception as error:  # noqa: BLE001 - it stays due and is retried
        # A database error can carry the conversation in its parameters.
        ours = isinstance(error, (updates.UpdateFailed, CannotAsk))
        detail = str(error) if ours else safe_detail(error)
        log.warning("Memory update for bot %s failed (try %s): %s", bot.slug, held.attempts, detail)
        result["failed"].append(detail)
        with engine.begin() as conn:
            updates.give_up(conn, held, _reason(error) or plain_reason(error), now=time.time())
        _show(service, engine, bot, user_id)
        _alert(engine, bot, held)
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
    _show(service, engine, bot, user_id, changes.ids)
    if changes.refused:
        _alert(engine, bot, held)
    return not changes.refused


def _reason(error: Exception) -> str | None:
    """What the user is told about an error of ours; None leaves it to ``plain_reason``."""
    if isinstance(error, CannotAsk):
        return "its model couldn't be started, so check that its provider is connected"
    return str(error) if isinstance(error, updates.UpdateFailed) else None


def _alert(engine, bot: Any, held: updates.Claim) -> None:
    """Tell the person once, in the bell and on their phone, when their update has failed two nights running."""
    from ...houses.fallback import push_system_notice

    with engine.begin() as conn:
        status = updates.take_alert(conn, held.id, now=time.time())
    if status is None:
        return
    name = getattr(bot, "name", None) or bot.slug
    try:
        asyncio.run(push_system_notice(
            bot_id=bot.slug, user_id=held.user_id, title=f"{name} hasn't saved memories for 2 nights",
            message=("Its last update would change a lot of memories at once, so it's waiting for your go-ahead."
                     if status == "refused" else "Its nightly update keeps failing. Nothing is lost: the chats are"
                     " read once it works."),
            urgency="normal", link=f"/bots/memory?bot={quote(bot.slug, safe='')}",
            dedupe_key=f"memory-update:{held.id}", bell_first=True))
    except Exception:  # noqa: BLE001 - told at the next failed try instead
        log.warning("Couldn't alert about bot %s's memory update", bot.slug, exc_info=True)
        with engine.begin() as conn:
            updates.alert_unsent(conn, held.id)


def _ask(ask, prompt: str) -> dict[str, list[dict[str, Any]]]:
    """The model's changes, asked once more after a blank or unreadable reply."""
    try:
        return updates.parse(ask(prompt, TEMPERATURE))
    except updates.UpdateFailed:
        return updates.parse(ask(prompt, TEMPERATURE))


# ------------------------------------------------------------ the Memories page

_CANT = ("This bot's model runs on a subscription sign-in, which can't be used outside a chat, so there is no"
         " nightly update.")


def _why_not(service: Any, bot: Any) -> str:
    if has_model(service, bot):
        # It saves what it's asked to with a tool.
        return f"{_CANT} It still remembers what you ask it to." if bot.uses_tools else _CANT
    return f"{getattr(bot, 'name', None) or bot.slug} has no model yet, so there is no nightly update."


def status(service: Any, bot: Any, user_id: str) -> dict[str, Any]:
    """For one person: whether memory is on, when it last saved, what each update changed, what is
    wrong and what is still to read."""
    from ...utils.db import get_shared_engine

    now = time.time()
    with get_shared_engine(service.config).connect() as conn:
        recent, saved = updates.recent(conn, bot.slug, user_id), updates.last_saved(conn, bot.slug, user_id)
        off_since = memory_pauses.paused_since(conn, bot.slug)
        people = _people(conn, bot.slug, user_id)
        unread = [updates.waiting(conn, bot.slug, user, now=now) for user in people]
        first = next((day for user in people if (day := updates.first_progress(conn, bot.slug, user))), None)
        mind = [memory_id for memory_id, _ in memories.always_in_mind(
            memories.kept(conn, bot.slug, user_id), _zone(service.config, user_id, conn))]
    able = can_ask(service, bot)
    stuck = next((r for r in recent if r["status"] in ("waiting", "refused")), None)
    return {
        "on": memories.memory_on(service.config, bot),
        "can_update": able, "cannot_update_reason": None if able else _why_not(service, bot),
        "updating": any(r["status"] == "claimed" and now - r["tried_at"] < updates.LEASE_SECONDS for r in recent),
        "last_saved_at": _iso(saved),
        "off_since": _iso(off_since or None),
        "waiting": {k: sum(w[k] for w in unread) for k in ("messages", "from_you")},
        "first_update": first,
        "in_mind": mind,
        "problem": stuck and {"update_id": stuck["id"], "kind": "refused" if stuck["status"] == "refused" else "failed",
                              "detail": stuck["last_error"], "since": _iso(stuck["failing_since"]),
                              "day": stuck["day"].isoformat(), "retry_at": _iso(stuck["retry_at"]), "tried_at": _iso(stuck["tried_at"]),
                              "nights": updates.nights_failed(stuck), "held": _on_hold(stuck["held"])},
        "updates": [{"id": r["id"], "user_id": r["user_id"], "day": r["day"].isoformat(), "status": r["status"],
                     "at": _iso(r["finished_at"] or r["tried_at"]), "added": r["added"], "revised": r["revised"],
                     "retired": r["retired"], "error": r["last_error"], "run_id": r["run_id"],
                     "messages_read": r["messages_read"], "discarded": r["discarded"]} for r in recent],
    }


def _on_hold(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    """The changes an update is holding back, as the user reads them. None when there is nothing to decide."""
    return plan and {"touched": plan["touched"], "of": plan["of"],
                     "revise": [{k: c[k] for k in ("id", "before", "what")} for c in plan["revise"]],
                     "drop": [{k: c[k] for k in ("id", "before", "why")} for c in plan["drop"]],
                     "add": [{"what": c["what"]} for c in plan["add"]]}


def _iso(at: float | None) -> str | None:
    return datetime.fromtimestamp(float(at), tz=UTC).isoformat() if at is not None else None


def for_json(memory: dict[str, Any]) -> dict[str, Any]:
    """A memory for the page. Its zoneless UTC times say so."""
    return {k: v.replace(tzinfo=UTC).isoformat() if isinstance(v, datetime)
            else v.isoformat() if hasattr(v, "isoformat") else v for k, v in memory.items()}


def publish(service: Any, bot: Any, user_id: str, changed: list[dict[str, Any]],
            deleted: list[str] | None = None) -> None:
    """Send this person's open Memory pages the new status and the memories that changed or are gone for good."""
    from ...redis_clients import publish_ui_event

    publish_ui_event(bot.slug, user_id, {
        "_type": "companion_memory", "bot_id": bot.slug, "user_id": user_id, "ts": time.time(),
        "status": status(service, bot, user_id), "memories": [for_json(m) for m in changed],
        "deleted": deleted or []}, service.config)


def _show(service: Any, engine, bot: Any, user_id: str, ids: list[str] | None = None) -> None:
    changed: list[dict[str, Any]] = []
    if ids:
        with engine.connect() as conn:
            changed = memories.for_page(conn, bot.slug, user_id, ids)
    try:
        publish(service, bot, user_id, changed)
    except Exception:  # noqa: BLE001 - the saved update stands; pages catch up on resync
        log.warning("Memory update of bot %s not shown live", bot.slug, exc_info=True)
