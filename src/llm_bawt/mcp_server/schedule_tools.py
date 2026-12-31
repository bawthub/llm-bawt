"""``schedule_wakeup``: durable bot wake-ups over prompt schedules (TASK-1719).

Harness timers (Claude Code ``CronCreate``) live in one SDK session and die on
restart, ``/new`` or compaction. This tool writes a row in the durable
prompt-schedule system (``/v1/prompt-schedules``, the Schedules page) instead,
so the wake-up survives all of those.

The owning user and the creating bot come from the signed turn, never from
arguments: an unsigned client can't schedule, and a bot can't schedule as
another bot. Wake-ups are ordinary schedules owned by the caller's user (they
show on the Schedules page) named by their label or message. The
server proves and persists that creator (``creator_bot_id``), and runs are
authored by it (TASK-1790); list and cancel only see wake-ups the caller
created or that target the caller, never the user's own hand-made schedules.

Times are the user's (TASK-4078): one without a zone means the user's own
(``user_time_zone``), and every result says in words when the wake-up fires
there. An unknown zone is reported, never quietly read as UTC.

The caller must say whether the user asked for it (``for_user``, TASK-4087): the
system alerts them when such a reminder fires. A bot's own wake-up stays silent.
``ring`` calls their phone instead (TASK-4242). It is checked here, when it is set:
the user must have written in this turn, whatever the bot says, and one message of
theirs is one call, so a call can't repeat and takes the place of ringing now.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from datetime import datetime, timedelta
from datetime import timezone as dt_timezone
from typing import Annotated, Any, Literal
from uuid import uuid4

from pydantic import Field

from llm_bawt.service_urls import app_url
from llm_bawt.bot_access import BotAccessError
from llm_bawt.integrations.notify import RING_LIMITS
from llm_bawt.integrations.notify_store import SCHEDULED, NotifyStore
from llm_bawt.integrations.notify_web_push import can_ring
from llm_bawt.bot_tags import BehaviorTag, BotTags
from llm_bawt.task_refs import short_task_ref
from llm_bawt.user_time_zone import known_zone, spoken_time, user_time_zone
from . import notify_tools
from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access
from .task_api import path_id

logger = logging.getLogger(__name__)

_APP_BASE_URL = app_url()
_TIMEOUT_S = 30.0
_MISFIRE_GRACE_S = 604800
_NAME_CHARS = 60
Identifier = Annotated[str, Field(min_length=1, max_length=64)]


def _dump(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"), default=str)


def _error(error: str, message: str, **extra: Any) -> str:
    return _dump({"error": error, "message": message, **extra})


def _now() -> datetime:
    return datetime.now(dt_timezone.utc)


def current_turn_task() -> str | None:
    """The task ref (``TASK-N`` or a BawtHub cuid) the trusted current turn is on.

    Untagged wake-ups inherit it so a stale one can skip itself when it
    fires (TASK-2056). Associations stamp the canonical cuid, so callers
    resolve a cuid with :func:`short_task_id`. Any failure leaves the
    wake-up untagged, as before.
    """
    try:
        from llm_bawt.turn_task import resolve_turn_tasks
        from llm_bawt.utils.config import Config
        from llm_bawt.utils.db import get_shared_engine

        from .task_association import current_task_turn_context

        turn_id = current_task_turn_context().turn_id
        with get_shared_engine(Config()).connect() as conn:
            found = resolve_turn_tasks(conn, turn_ids=[turn_id])
    except Exception:
        logger.debug("No current-turn task for schedule_wakeup", exc_info=True)
        return None
    return found[0].task_ref if found else None


async def short_task_id(ref: str | None) -> str | None:
    """``TASK-N`` for a ``TASK-N`` or a cuid BawtHub knows; None otherwise."""
    if not ref:
        return None
    if short := short_task_ref(ref):
        return short
    try:
        from .task_api import api_get

        found = await api_get(f"/tasks/{path_id(ref)}")
    except Exception:
        logger.debug("No shortId for %s", ref, exc_info=True)
        return None
    return short_task_ref(found.get("shortId")) if isinstance(found, dict) else None


async def task_owner(task: str) -> str | None:
    """The task's current owner bot, recorded on the wake-up (TASK-2056)."""
    try:
        from .task_api import api_get

        found = await api_get(f"/tasks/{path_id(task)}")
    except Exception:
        logger.debug("No owner lookup for %s", task, exc_info=True)
        return None
    owner = str((found or {}).get("agentBotId") or "").strip().lower() if isinstance(found, dict) else ""
    return owner or None


def _target_refusal(target: str, caller_bot: str) -> str | None:
    if target == caller_bot:
        return None
    tags = BotTags().snapshot()
    if not tags.available:
        return "bot policy is unavailable; try again"
    # One answer for both, so it never confirms that a private bot exists.
    if target not in tags.known_bots or tags.has(target, BehaviorTag.PRIVATE):
        return f"{target!r} is unknown or private; only a private bot can schedule its own wake-ups"
    return None


async def _request(method: str, path: str, user: str, body: dict | None = None,
                   params: dict | None = None, *, headers: dict | None = None):
    import httpx
    from agent_bridge.shared_tls import shared_tls

    async with httpx.AsyncClient(verify=shared_tls()) as client:
        return await client.request(method, f"{_APP_BASE_URL}{path}", json=body, timeout=_TIMEOUT_S,
                                    params={"user": user, **(params or {})}, headers=headers)


async def _call(method: str, path: str, user: str, body: dict | None = None,
                params: dict | None = None, *, unknown: str, headers: dict | None = None) -> tuple[Any, str | None]:
    try:
        response = await _request(method, path, user, body, params, headers=headers)
    except Exception:
        logger.exception("schedule_wakeup call failed: %s %s", method, path)
        return None, _error("unavailable", unknown)
    try:
        payload = response.json()
    except ValueError:
        payload = {"detail": response.text}
    if response.status_code >= 400:
        detail = payload.get("detail") if isinstance(payload, dict) else payload
        return None, _error("rejected", str(detail), status_code=response.status_code)
    return payload, None


def _creator(schedule: dict) -> str | None:
    """Persisted server-verified creator; never infer from editable names/IDs."""
    return schedule.get("creator_bot_id") or None


def _visible(schedule: dict, bot: str) -> bool:
    creator = _creator(schedule)
    return creator is not None and bot in {creator, schedule.get("bot_id")}


def _user_zone(user: str) -> str | None:
    from llm_bawt.utils.config import Config

    return user_time_zone(Config(), user)


def _summary(schedule: dict, zone: str | None) -> dict:
    """One wake-up, with ``fires``: its next time in words, in the user's ``zone``."""
    out = {key: schedule.get(key) for key in (
        "id", "bot_id", "name", "description", "for_user", "ring", "next_run_at", "lifecycle", "timing")}
    try:
        due = datetime.fromisoformat(str(out["next_run_at"]))
    except ValueError:
        return out  # paused, cancelled or finished: nothing fires next
    if due.tzinfo is None:
        due = due.replace(tzinfo=dt_timezone.utc)
    out["fires"] = spoken_time(due, zone or known_zone((out["timing"] or {}).get("timezone")) or "UTC")
    return out


def _created(schedule: dict, zone: str | None, **extra: Any) -> str:
    if zone is None:
        extra["note"] = "The user's time zone is unknown, so check the fires time with them."
    return _dump({**_summary(schedule, zone), **extra})


def _timing(at: str | None, in_minutes: int | None, cron: str | None,
            zone: str | None) -> tuple[dict | None, str | None]:
    """The schedule's timing, reading a time without an offset in ``zone``."""
    from llm_bawt.utils.prompt_timing import resolve_local

    now = _now()
    clock = f"It is now {spoken_time(now, zone or 'UTC')}."
    if sum(value is not None for value in (at, in_minutes, cron)) != 1:
        return None, ("give exactly one of at (like 2026-10-30T07:17), in_minutes (like 30) "
                      f"or cron (like 0 9 * * *). {clock}")
    unknown = "the user's time zone is unknown: ask where they are, then pass timezone (like Europe/Paris)"
    if cron is not None:
        if zone is None:
            return None, unknown
        return {"kind": "cron", "cron_expression": cron, "timezone": zone}, None
    if in_minutes is not None:
        when = now + timedelta(minutes=in_minutes)
    else:
        try:
            when = datetime.fromisoformat(at.strip().replace("Z", "+00:00"))
        except ValueError:
            return None, f"at must be an ISO-8601 date and time, like 2026-10-30T07:17. {clock}"
        if when.tzinfo is None:
            if zone is None:
                return None, unknown
            try:
                when = resolve_local(when, zone)
            except ValueError as problem:
                return None, str(problem)
    return {"kind": "once", "once_at": when.isoformat(), "timezone": zone or "UTC"}, None


def _notify_store() -> NotifyStore:
    from llm_bawt.utils.config import Config

    return notify_tools._store(Config())


def _ring_asked(bot: str, user: str) -> str | None:
    return notify_tools.ring_request(_notify_store().engine, bot, user)


async def _create(user: str, body: dict, headers: dict, asked: str | None, bot: str) -> tuple[Any, str | None]:
    """Create the schedule. A call first takes the user's message ``asked``, and gives it back if refused."""
    store = row = None
    if asked:
        store = await asyncio.to_thread(_notify_store)
        row, taken = await asyncio.to_thread(
            store.admit, bot, "high", body["prompt"], notify_tools.ring_key(asked), RING_LIMITS)
        if taken != "sending":
            return None, _error("refused", notify_tools.RING_USED)
    payload, error = await _call("POST", "/v1/prompt-schedules", user, body, headers=headers,
                                 unknown="the create's outcome is unknown; check action=list")
    if store:
        # Only a 4xx says for sure that nothing was set.
        refused = error and json.loads(error).get("status_code", 500) < 500
        await asyncio.to_thread(store.finish, row, (
            "refused:not_scheduled" if refused else "unknown" if error else SCHEDULED))
    return payload, error


def _name(label: str | None, message: str) -> str:
    """What the Schedules page calls it: the label, else how the message starts."""
    text = " ".join((label or "").split()) or " ".join(message.split())
    return text if len(text) <= _NAME_CHARS else f"{text[:_NAME_CHARS - 1].rstrip()}…"


@mcp.tool(
    name="schedule_wakeup",
    access=Access.NOT_HISTORY,
    description=(
        "Set a reminder or wake-up: a durable future message to a bot (default you). create needs "
        "message, for_user and one of at, in_minutes, cron; times are the user's local time. Tell the user "
        "the returned fires time. Use instead of CronCreate. list/cancel your wake-ups."
    ),
)
async def schedule_wakeup(
    action: Literal["create", "list", "cancel"] = "create",
    message: Annotated[str | None, Field(
        max_length=20000, description="Required to create: what you'll be told when it fires.")] = None,
    for_user: Annotated[bool | None, Field(
        description="Required to create: true if the user asked for this reminder (they are alerted "
                    "when it fires), false for your own wake-up.")] = None,
    target_bot_id: Annotated[str | None, Field(max_length=64)] = None,
    at: Annotated[str | None, Field(
        max_length=64, description="Local date and time, e.g. 2026-10-30T07:17.")] = None,
    in_minutes: Annotated[int | None, Field(ge=1, le=525600)] = None,
    cron: Annotated[str | None, Field(max_length=120)] = None,
    timezone: Annotated[str | None, Field(
        max_length=64, description="IANA; only if not the user's own.")] = None,
    task_id: Annotated[str | None, Field(max_length=32)] = None,
    label: Annotated[str | None, Field(
        max_length=80, description="Required with for_user=true: what to remind them of, in a few of "
                                   "their own words.")] = None,
    ring: Annotated[bool, Field(
        description="Ring their phone as a call. Only when the user asked to be called; "
                    "to call right now, use notify_user ring.")] = False,
    idempotency_key: Annotated[str | None, Field(max_length=128)] = None,
    schedule_id: Annotated[str | None, Field(max_length=64)] = None,
) -> str:
    """Durable wake-up: a future message to a bot that survives restarts, /new and compaction.

    create: message, for_user and one of at (ISO; without an offset it is local time in
    timezone), in_minutes or cron (recurring, in timezone). timezone defaults to
    the user's own. target_bot_id defaults to you. An agent bot runs
    it in a fresh context, no memory augment/extract; a chat bot runs it as a
    normal turn in the user's current chat. A run missed by up to 7 days fires
    once on recovery. Reusing idempotency_key returns the original.
    list / cancel(schedule_id): wake-ups you created or that target you.
    """
    try:
        caller = signed_caller()
    except BotAccessError:
        return _error("unauthorized", "a signed bot turn is required")
    bot, user = caller.bot_id.strip().lower(), caller.user_id.strip().lower()
    from llm_bawt.service.scheduled_prompts.management import schedule_identifier, wakeup_create_key

    zone = await asyncio.to_thread(_user_zone, user)

    if action == "list":
        payload, error = await _call("GET", "/v1/prompt-schedules", user,
                                     params={"wakeup_bot_id": bot, "lifecycle": "active", "limit": 100},
                                     unknown="the schedule list is unavailable; try again")
        if error:
            return error
        mine = [_summary(s, zone) for s in payload.get("schedules", []) if _visible(s, bot)]
        return _dump({"wakeups": mine})

    if action == "cancel":
        if not schedule_id or not schedule_id.strip():
            return _error("invalid_request", "schedule_id is required")
        path = f"/v1/prompt-schedules/{path_id(schedule_id.strip())}"
        current, error = await _call("GET", path, user, unknown="the schedule is unavailable; try again")
        if error:
            return error
        if not _visible(current, bot):
            return _error("forbidden", "only wake-ups you created or that target you can be cancelled")
        payload, error = await _call("DELETE", path, user,
                                     unknown="the cancel's outcome is unknown; check action=list")
        return error or _dump(_summary(payload, zone))

    chosen = (timezone or "").strip()
    if chosen and known_zone(chosen) is None:
        return _error("invalid_request", f"unknown timezone {chosen!r}: use an IANA name like Europe/Paris, "
                                         "or leave it out for the user's own")
    timing, problem = _timing(at or None, in_minutes, cron or None, chosen or zone)
    if not message or not message.strip():
        # Both gaps at once: a model fixing one per call needs a call for each.
        missing = "message is required: the text you'll be told when it fires"
        problem = f"{missing}; also {problem}" if problem else missing
    if for_user is None:
        missing = ("for_user is required: true if the user asked for this reminder (they are alerted "
                   "when it fires), false for your own wake-up")
        problem = f"{problem}; also {missing}" if problem else missing
    if for_user and not (label or "").strip():
        # The user reads it if the bot is too busy to reply.
        missing = "label is required for a user's reminder: what to remind them of, in a few of their own words"
        problem = f"{problem}; also {missing}" if problem else missing
    if ring and for_user is False:
        missing = "ring needs for_user=true: only a call the user asked for rings their phone"
        problem = f"{problem}; also {missing}" if problem else missing
    if ring and cron is not None:
        missing = "a call can't repeat: use at or in_minutes, or set the reminder without ring"
        problem = f"{problem}; also {missing}" if problem else missing
    if problem:
        return _error("invalid_request", problem)
    asked = await asyncio.to_thread(_ring_asked, bot, user) if ring else None
    if ring and not asked:
        return _error("refused", notify_tools.RING_NOT_ASKED)
    target = (target_bot_id or bot).strip().lower()
    refusal = await asyncio.to_thread(_target_refusal, target, bot)
    if refusal:
        return _error("refused", refusal)
    task = short_task_ref(task_id)
    if task is None and (task_id or "").strip():
        return _error("invalid_request", "task_id must look like TASK-123")
    if task is None and not for_user:
        # A person's reminder isn't about the work this turn happens to be on.
        task = await short_task_id(await asyncio.to_thread(current_turn_task))
    replayable = bool(idempotency_key and idempotency_key.strip())
    nonce = (hashlib.sha256(idempotency_key.strip().encode()).hexdigest()[:16]
             if replayable else uuid4().hex[:16])
    key = wakeup_create_key(bot, nonce)
    if replayable:
        # A retry returns the original even when in_minutes moved once_at.
        existing, _ = await _call("GET", f"/v1/prompt-schedules/{schedule_identifier(user, key)}", user,
                                  unknown="")
        if existing is not None:
            if _creator(existing) != bot:
                return _error("rejected", "Idempotency key already used by another creator", status_code=409)
            return _created(existing, zone, duplicate=True)
    if at and datetime.fromisoformat(timing["once_at"]) <= _now():
        return _error("invalid_request",
                      f"at is already past. It is now {spoken_time(_now(), chosen or zone or 'UTC')}.")
    source = bot + (f", {task}" if task else "")
    header = (f"[Call the user asked {source} for: their phone rings as a call from you when your reply ends, "
              "and shows it]" if ring else
              f"[Reminder the user asked {source} for: your reply is sent to them as an alert]"
              if for_user else f"[Scheduled wake-up from {source}]")
    body = {
        "name": _name(label, message), "description": f"task_id={task}" if task else "",
        "task_id": task, "task_owner_bot_id": await task_owner(task) if task else None,
        "prompt": f"{header}\n\n{message.strip()}", "for_user": for_user,
        "ring": ring, "bot_id": target, "target_mode": "specific",
        "timing": timing, "clear_context": True, "augment_memory": False,
        # A late wake-up beats none: missed runs fire on recovery for up to
        # the API's maximum grace (7 days), not the 1h UI default.
        "missed_policy": "run_latest", "misfire_grace_seconds": _MISFIRE_GRACE_S,
        "idempotency_key": key,
    }
    from llm_bawt.bot_access.service import SERVICE_HEADER, ServicePrincipal
    from llm_bawt.service.scheduled_prompts.identity import CREATE_PURPOSE, create_invocation

    proof = ServicePrincipal(bot, user).mint(CREATE_PURPOSE, create_invocation(user, body))
    payload, error = await _create(user, body, {SERVICE_HEADER: proof}, asked, bot)
    if error:
        return error
    rings = ring and await can_ring(user) is not False
    if rings:
        return _created(payload, zone, rings=True, ring_note=(
            "Tell the user now that you will call them, and the fires time, so they can stop a wrong one."))
    no_phone = await notify_tools.no_phone_note(
        user, f"as a message in {target}'s chat" + (" and under the bell" if for_user else ""))
    extra = {"phone_note": no_phone} if no_phone else {}
    if ring:
        extra |= {"rings": False, "ring_note": (
            f"Tell the user now, with the fires time: {notify_tools.CANNOT_RING}."
            + ("" if no_phone else " Unless that changes, this comes as a normal notification that opens the chat."))}
    return _created(payload, zone, **extra)
