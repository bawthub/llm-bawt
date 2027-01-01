"""Tell an agent which task cards are assigned to it (TASK-2432).

Bots lose track of their own cards across session resets: parked WAITING work
is forgotten once the transcript that parked it is gone. Each agent turn reads
the live task board and builds a short list of the bot's open cards (short ID,
status, WAITING kind, title) and of the REVIEW cards it coordinates, which wait
on its check. Coordinators also get one fleet line: each bot's active card and
its waiting count.

The list rides the outbound user message on every eligible turn, never the
pinned system prompt, so the cacheable prefix stays byte-stable. Every
failure is logged and the turn continues without the list.
"""
from __future__ import annotations

import json
import logging
import re
import threading
import time
from collections.abc import Callable
from concurrent.futures import Future
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text
from .prompts.text import prompt_text

logger = logging.getLogger(__name__)

ASSIGNED_CARDS_KEY = "agents.assigned_cards"
#: The role capability whose holders get the fleet line.
FLEET_CAPABILITY = "coordinate"

#: Display order of the open statuses; closed ones (COMPLETED, CANCELLED, DELETED) are left out.
STATUS_ORDER = ("IN_PROGRESS", "WAITING", "BLOCKED", "REVIEW", "NEEDS_USER", "QUEUED", "PLANNING", "REFINED", "BUG")
MAX_LINES = 12
TITLE_CHARS = 90
QUEUED_SHOWN = 3  # the user's waiting messages quoted in full view, each up to QUEUED_CHARS
QUEUED_CHARS = 500
BOARD_TTL_SECONDS = 10.0
BOARD_TIMEOUT_SECONDS = 3.0
FRESH_BOARD_TIMEOUT_SECONDS = 10.0

_board_lock = threading.Lock()
_board_cache: tuple[float, list[dict]] | None = None
_board_request: Future | None = None  # the cached read now running, if any


# -- rendering (pure) ---------------------------------------------------------

def _title(row: dict) -> str:
    title = " ".join(str(row.get("title") or "").split())
    return title if len(title) <= TITLE_CHARS else title[: TITLE_CHARS - 1].rstrip() + "…"


def _status(row: dict) -> str:
    status = str(row.get("status") or "")
    waiting_on = row.get("waitingOn")
    return f"{status} {waiting_on}" if status == "WAITING" and waiting_on else status


def _rank(row: dict) -> tuple[int, int]:
    number = str(row.get("shortId") or "").removeprefix("TASK-")
    return STATUS_ORDER.index(row["status"]), int(number) if number.isdigit() else 0


def card_lines(rows: list[dict], bot_id: str) -> list[str]:
    """The bot's open cards, one line each, capped with a ``+N more`` line."""
    mine = sorted(
        (r for r in rows if r.get("agentBotId") == bot_id and r.get("status") in STATUS_ORDER
         and not r.get("archivedAt")),
        key=_rank,
    )
    return _capped([f"- {r.get('shortId')} {_status(r)}: {_title(r)}" for r in mine])


def check_lines(rows: list[dict], bot_id: str) -> list[str]:
    """The REVIEW cards ``bot_id`` coordinates, one line each (TASK-4685)."""
    waiting = sorted((r for r in rows if r.get("coordinatorBotId") == bot_id and r.get("status") == "REVIEW"
                      and not r.get("archivedAt")), key=_rank)
    return _capped([f"- {r.get('shortId')} REVIEW, yours to check (done by {r.get('agentBotId')}): {_title(r)}"
                    for r in waiting])


def _capped(lines: list[str]) -> list[str]:
    return lines[:MAX_LINES] + ([f"- +{len(lines) - MAX_LINES} more"] if len(lines) > MAX_LINES else [])


def _fleet_rows(rows: list[dict]):
    return (r for r in rows if isinstance(r.get("agentBotId"), str) and r["agentBotId"]
            and not r.get("archivedAt") and r.get("status") in STATUS_ORDER)


def job_label(job: dict) -> str:
    """``test-run TASK-3227 6m``: the operation without its repo prefix, its card, its age."""
    name = str(job.get("operation") or "job").rsplit(".", 1)[-1]
    minutes = int(job.get("age_seconds") or 0) // 60
    state = "" if job.get("state") == "running" else f" {job.get('state')}"
    card = f" {job['task']}" if job.get("task") else ""
    return f"{name}{card}{state} {minutes}m{_wait_label(job.get('progress'))}"


def _wait_label(progress) -> str:
    """`` (waiting memory 9216+8192MB, host 9600MB, 29m)``: why a running test job isn't running yet."""
    waits = progress.get("waits") if isinstance(progress, dict) else None
    if not waits:
        return ""
    w = max(waits, key=lambda x: x.get("waited_s") or 0)
    minutes = int(w.get("waited_s") or 0) // 60
    if w.get("reason") == "queue":
        why = f"queued behind {w.get('behind_job')}"
    elif w.get("reason") == "cpu":
        why = "waiting CPU"
    else:
        why = (f"waiting memory {w.get('need_mb')}+{w.get('headroom_mb')}MB,"
               f" {w.get('host') or 'host'} {w.get('available_mb')}MB")
    return f" ({why}, {minutes}m)"


def fleet_line(rows: list[dict], activity: dict[str, str],
               roster: dict[str, frozenset[str]] | None = None,
               jobs: dict[str, list[dict]] | None = None) -> str:
    """Every roster bot (with its tags) plus any other card holder.

    ``roster`` is the active, non-private agent bots and their tags, so an
    idle bot with no cards still shows and an untagged one is visibly
    untagged. A card holder outside the roster is listed without tags.
    ``jobs`` are each bot's unfinished ops jobs: a bot with one is never
    shown idle (TASK-3232).
    """
    roster = roster or {}
    jobs = jobs or {}
    bots: dict[str, dict[str, Any]] = {bot: {"active": [], "waiting": 0} for bot in {*roster, *jobs}}
    for r in _fleet_rows(rows):
        bot = r["agentBotId"]
        entry = bots.setdefault(bot, {"active": [], "waiting": 0})
        if r["status"] == "IN_PROGRESS":
            entry["active"].append(str(r.get("shortId")))
        elif r["status"] == "WAITING":
            entry["waiting"] += 1
    parts = []
    for bot in sorted(bots):
        entry = bots[bot]
        cards = "+".join(sorted(entry["active"])) or "—"
        label = f"{bot}[{','.join(sorted(roster[bot])) or 'untagged'}]" if bot in roster else bot
        state = activity.get(bot, "unknown")
        own_jobs = jobs.get(bot) or []
        if own_jobs and state == "idle":
            state = "ops-job"
        job_text = f" job {', '.join(job_label(j) for j in own_jobs)}" if own_jobs else ""
        parts.append(f"{label} {state} {cards} W{entry['waiting']}{job_text}")
    return "; ".join(parts) if parts else "no agent bots or open assigned cards"


def render(rows: list[dict], bot_id: str, coordinator: bool, *,
           activity: dict[str, str] | None = None,
           roster: dict[str, frozenset[str]] | None = None,
           jobs: dict[str, list[dict]] | None = None) -> tuple[str, str]:
    """``(cards, fleet)`` placeholder values; fleet is empty for non-coordinators."""
    lines = card_lines(rows, bot_id) + check_lines(rows, bot_id)
    cards = "\n".join(lines) if lines else "- none"
    fleet = (f"\nFleet (bot[tags], live turn, IN_PROGRESS card, W=waiting, running ops job card age): "
             f"{fleet_line(rows, activity or {}, roster, jobs)}"
             if coordinator else "")
    return cards, fleet


# -- reads ---------------------------------------------------------------------

def board_rows(*, fresh: bool = False) -> list[dict]:
    """Open-lane rows of the whole board, cached briefly across turns.

    ``fresh`` skips the cache, for a caller acting on a card that may have just
    changed; no turn waits on that one, so it also allows a slow answer. The
    other callers share one request, and its failure, while it is running.
    """
    global _board_request
    if fresh:
        return _fetch_board(FRESH_BOARD_TIMEOUT_SECONDS)
    with _board_lock:
        if _board_cache and time.monotonic() - _board_cache[0] < BOARD_TTL_SECONDS:
            return _board_cache[1]
        request, mine = _board_request, _board_request is None
        if mine:
            request = _board_request = Future()
    if not mine:
        return request.result()
    try:
        rows = _fetch_board(BOARD_TIMEOUT_SECONDS)
    except BaseException as exc:
        request.set_exception(exc)
        raise
    else:
        request.set_result(rows)
        return rows
    finally:
        with _board_lock:
            _board_request = None


def _fetch_board(timeout: float) -> list[dict]:
    global _board_cache
    import httpx

    from .bawthub_auth import service_auth
    from .bawthub_auth.task_api import API_PREFIX
    from .service_urls import web_url

    resp = httpx.get(
        f"{web_url()}{API_PREFIX}/board",
        params={"view": "status", "rows": "active", "updated": "all"},  # no limit: every row
        auth=service_auth(), timeout=timeout,
    )
    resp.raise_for_status()
    rows = [row for lane in resp.json().get("lanes") or [] for row in lane.get("rows") or []
            if isinstance(row, dict)]
    with _board_lock:
        _board_cache = (time.monotonic(), rows)
    return rows


def is_coordinator(engine, bot_id: str) -> bool:
    from .bot_tags import grants

    with engine.connect() as conn:
        return grants.holds_capability(conn, bot_id, FLEET_CAPABILITY)


def fleet_roster(engine) -> dict[str, frozenset[str]]:
    """Active, non-private agent bots and their tags: the ``bots_list_available``
    visibility rule, limited to agent bots. Empty (card holders only) when unreadable."""
    from sqlalchemy import text

    from .bot_tags.facade import BotTags
    from .bot_types import normalize_bot_type

    try:
        tags = BotTags(engine).snapshot()
        with engine.connect() as conn:
            profiles = conn.execute(text("SELECT slug, bot_type, agent_backend FROM bot_profiles")).mappings().all()
        return {
            p["slug"]: tags.tags[p["slug"]] for p in profiles
            if normalize_bot_type(p["bot_type"], p["agent_backend"]) == "agent"
            and p["slug"] in tags.known_bots and tags.excluded_reason(p["slug"]) is None
        }
    except Exception:
        logger.warning("Fleet roster unavailable; listing card holders only", exc_info=True)
        return {}


def fleet_activity(engine, rows: list[dict], roster: dict[str, frozenset[str]] | None = None) -> dict[str, str]:
    """One advisory admission snapshot, only for visible roster bots and card holders."""
    from .bot_tags.facade import BotTags
    from .delivery.turn_admission import peek_targets

    bots = {row["agentBotId"] for row in _fleet_rows(rows)} | set(roster or ())
    if not bots:
        return {}
    try:
        tags = BotTags(engine).snapshot()
        visible = [bot for bot in sorted(bots & tags.searchable_bots) if not tags.excluded_reason(bot)]
        labels = {"executing": "busy", "reserved": "reserved", "ambiguous": "busy (ambiguous)", "idle": "idle"}
        return {bot: labels[state.kind] for bot, state in peek_targets(engine, visible).items()} if visible else {}
    except Exception:
        logger.warning("Fleet turn state unavailable; keeping the task list", exc_info=True)
        return {}


_TASK_REF = re.compile(r"TASK-\d+", re.IGNORECASE)


def fleet_jobs(engine) -> dict[str, list[dict]]:
    """Each bot's unfinished ops jobs with their card: the card the requesting
    turn worked on, else a ``TASK-N`` in the idempotency key. Empty when unreadable."""
    from sqlalchemy import text

    from .ops.models import JOB_OPEN_STATES
    from .turn_task import resolve_turn_tasks

    try:
        with engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT caller_bot_id, caller_turn_id, operation_slug, state, idempotency_key, progress_json,"
                " EXTRACT(EPOCH FROM now() - COALESCE(started_at, submitted_at)) AS age"
                " FROM ops_jobs WHERE state = ANY(:open) AND caller_bot_id IS NOT NULL"
                " ORDER BY submitted_at"), {"open": list(JOB_OPEN_STATES)}).mappings().all()
            turns = [r["caller_turn_id"] for r in rows if r["caller_turn_id"]]
            cards = {t.turn_id: t.task_ref for t in resolve_turn_tasks(conn, turn_ids=turns)} if turns else {}
    except Exception:
        logger.warning("Fleet ops jobs unavailable; listing turns only", exc_info=True)
        return {}
    jobs: dict[str, list[dict]] = {}
    for r in rows:
        key = _TASK_REF.search(str(r["idempotency_key"] or ""))
        jobs.setdefault(r["caller_bot_id"], []).append({
            "operation": r["operation_slug"], "state": r["state"], "age_seconds": float(r["age"] or 0),
            "task": cards.get(r["caller_turn_id"]) or (key.group(0).upper() if key else None),
            "progress": _json_or_none(r["progress_json"]),
        })
    return jobs


def _json_or_none(raw):
    try:
        return json.loads(raw) if raw else None
    except ValueError:
        return None


def now_line(now: datetime | None = None, tz_name: str | None = None) -> str:
    """``[Now: Mon Dec 14 9:25 PM EST (02:25 UTC)]`` in the zone ``tz_name``.

    Without one (or with an unknown name) only UTC is shown. Kept out of the
    system prompt for caching.
    """
    now = (now or datetime.now(timezone.utc)).astimezone(timezone.utc)
    utc = now.strftime("%H:%M UTC")
    name = (tz_name or "").strip()
    try:
        zone = ZoneInfo(name) if name and name.upper() not in {"UTC", "ETC/UTC"} else None
    except Exception:
        zone = None
    if zone is None:
        return f"[Now: {now.strftime('%a %b')} {now.day} {now.strftime('%Y')} {utc}]"
    local = now.astimezone(zone)
    hour = local.hour % 12 or 12
    return (f"[Now: {local.strftime('%a %b')} {local.day} {local.strftime('%Y')} "
            f"{hour}:{local.strftime('%M %p %Z')} ({utc})]")


def render_block(bot_id: str, cards: str, fleet: str) -> str:
    from .prompts.text import prompt_text

    return prompt_text(ASSIGNED_CARDS_KEY, bot_id, {"cards": cards, "fleet": fleet}).rstrip()


def assigned_cards_notice(engine, *, bot_id: str | None, session_id: str | None,
                          decision: Any, eligible: bool = True, tz_name: str | None = None,
                          user_id: str | None = None, own_reply: Callable | None = None) -> str | None:
    """The block for this turn, or None. Never raises."""
    if engine is None or not bot_id or not session_id or not eligible or decision is None:
        return None
    try:
        from .working_memory.policy import is_protected

        if is_protected(bot_id, engine):
            return None
        rows = board_rows()
        coordinator = is_coordinator(engine, bot_id)
        roster = fleet_roster(engine) if coordinator else None
        activity = fleet_activity(engine, rows, roster) if coordinator else None
        jobs = fleet_jobs(engine) if coordinator else None
        cards, fleet = render(rows, bot_id, coordinator, activity=activity, roster=roster, jobs=jobs)
        waiting = user_queue_line(engine, bot_id, user_id, own_reply)
        from .service.task_session_route import side_work_lines

        side = side_work_lines(engine, bot_id=bot_id, session_id=session_id)
        return f"{now_line(tz_name=tz_name)}\n{waiting}{side}{render_block(bot_id, cards, fleet)}"
    except Exception:
        logger.warning("assigned cards block failed for %s session %s; the turn continues without it",
                       bot_id, session_id, exc_info=True)
        return None


def user_queue_line(engine, bot_id: str, user_id: str | None = None, own_reply: Callable | None = None) -> str:
    """``[User messages queued for you: N, oldest Xs ...]`` or empty (TASK-3257).

    After a restart the user's messages waited minutes behind bot deliveries
    while the bot, on a delivery turn, couldn't see anyone was waiting. The
    first few from ``user_id``, whose turn this is, follow in their own words
    (TASK-4807); a private message or another person's is only counted. One that
    BawtHub answers itself (``own_reply(message, session_id=...)``) is left out:
    a small model answers it here, wrongly, in place of what this turn asked for
    (TASK-5043).
    """
    from .retrieval.tool_call_scrub import clip
    from .sessions.private_prompts import PROMPT_KEY, session_is_private

    try:
        with engine.connect() as conn:
            rows = conn.execute(text("""
                SELECT created_at, message, author_entity_id, payload_json->>:private AS private,
                       payload_json->>'session_id' AS session_id
                FROM inter_bot_deliveries
                WHERE target_bot_id=:bot AND lane='normal' AND status='QUEUED'
                  AND author_entity_type='user'
                  AND metadata_json->'ordinary_chat' IS NOT NULL
                ORDER BY ordinal
            """), {"bot": bot_id, "private": PROMPT_KEY}).mappings().all()
            if own_reply is not None and user_id:
                rows = [row for row in rows if row["author_entity_id"] != user_id or row["private"]
                        or not own_reply(row["message"] or "", session_id=row["session_id"])]
            shown = []
            for row in rows:
                if len(shown) == QUEUED_SHOWN:
                    break
                # The session decides, not the marker: older private rows lack it.
                if (user_id and row["author_entity_id"] == user_id and (row["message"] or "").strip()
                        and not row["private"] and not session_is_private(conn, row["session_id"])):
                    shown.append(row)
    except Exception:
        logger.debug("user queue count failed for %s", bot_id, exc_info=True)
        return ""
    if not rows:
        return ""

    def age(row) -> int:
        at = row["created_at"]
        at = at if at.tzinfo else at.replace(tzinfo=timezone.utc)
        return max(0, int((datetime.now(timezone.utc) - at).total_seconds()))

    line = prompt_text("chat.queued_user_messages",
                       variables={"count": len(rows), "oldest": max(map(age, rows))})
    said = [f"- {age(row)}s ago: {clip(' '.join(row['message'].split()), QUEUED_CHARS)}" for row in shown]
    return "\n".join([line, *said]) + "\n"


def apply_assigned_cards(ctx: Any, messages: list, decision: Any, *, own_reply: Callable | None = None) -> list:
    """``messages`` with the block on the last user message of an eligible turn.

    A scheduled run gets no cards but keeps the clock: without it the bot goes by
    the server's UTC date, which is already tomorrow on a US evening (TASK-4980).
    """
    from .user_time_zone import user_time_zone
    from .working_memory.turn import append_to_last_user, is_maintenance_command, scheduler_turn, takes_cards

    if decision is not None and scheduler_turn(ctx.svc, ctx.request) and not is_maintenance_command(ctx.user_prompt):
        return append_to_last_user(messages, now_line(tz_name=user_time_zone(ctx.svc.config, ctx.user_id)))
    block = assigned_cards_notice(
        ctx.svc._turn_log_store.engine,
        bot_id=ctx.bot_id,
        session_id=str((ctx.thread_binding or {}).get("thread_session_id") or "").strip(),
        decision=decision,
        eligible=not is_maintenance_command(ctx.user_prompt) and takes_cards(ctx.svc, ctx.request),
        tz_name=user_time_zone(ctx.svc.config, ctx.user_id),
        user_id=ctx.user_id,
        own_reply=own_reply,
    )
    return append_to_last_user(messages, block) if block else messages


__all__ = [
    "ASSIGNED_CARDS_KEY", "apply_assigned_cards", "assigned_cards_notice", "card_lines", "check_lines",
    "fleet_line", "now_line", "render",
]
