"""Run a card's delivered turn in the session that last worked that card (TASK-3261 stage 2b).

A bot has one main session, the one its user's own messages land in. A
delivery tied to a card can instead run in the card's own session
(``origin=task``, made here for that card). The delivery's
``metadata["session"]`` chooses:

- ``auto`` (default): a card's handoff (the marker or BawtHub's assignment
  text) runs in the card's session when usable, else a fresh one. Any other
  automatic card event (review findings, chain notices, ops receipts and
  decisions, card-tagged wake-ups) runs where the bot last worked the card:
  its usable card session, or the main session when main last worked it and
  is still the active one; otherwise the current session. Free-text bot
  messages run in the current session as before.
- ``task``: the same for any delivery on the card.
- ``fresh``: always a fresh session for the card.
- ``current``: the current session, as before.

A card's session is usable while a turn ran in it within ``MAX_AGE_HOURS``,
its last resident context is under the auto-new limit
(``agent_auto_new_percent`` of the model's compact threshold, TASK-3279), no
``/new`` started a main session after it, and the bot's model is the one it
was made for. Card sessions are born ``archived`` (background threads, as
automation runs are); only ``deleted`` retires a row for good.

The user's own messages never route here: only bot and system deliveries do.
A delivered turn bound to a session that is not the active one stays in the
background (TASK-2144), so the main session pointer never moves.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any, Mapping

from sqlalchemy import text

log = logging.getLogger(__name__)

MAX_AGE_HOURS = 12
MODES = ("auto", "task", "current", "fresh")
TASK_ORIGIN = "task"
# Automatic notices about a card; their turn is work on that card.
CARD_EVENT_KINDS = frozenset({
    "TASK_CHAIN_EVENT", "TASK_CHAIN_BREAK", "OPS_RECEIPT", "OPS_CATALOG_DECISION",
})


@dataclass(frozen=True)
class Delivery:
    task_ref: str | None
    message_kind: str | None
    author_type: str
    metadata: Mapping[str, Any]


def requested_mode(metadata: Mapping[str, Any] | None) -> str:
    value = str((metadata or {}).get("session") or "auto").strip().lower()
    return value if value in MODES else "auto"


def is_card_event(delivery: Delivery) -> bool:
    meta = delivery.metadata or {}
    return bool(
        (delivery.message_kind or "").upper() in CARD_EVENT_KINDS
        or meta.get("card_event")
        or meta.get("review_callback")
        or meta.get("prompt_schedule")
        or is_handoff(delivery)
    )


_HANDOFF_RE = re.compile(r"^TASK-\d+ \".*\" is assigned to you by .+, and it's yours now\.", re.S)


def is_handoff(delivery: Delivery) -> bool:
    """A card assignment: the marker, or BawtHub's assignment text itself.

    The text match keeps handoffs recognised on a BawtHub without the marker.
    """
    meta = delivery.metadata or {}
    if meta.get("card_event") == "handoff":
        return True
    return bool(_HANDOFF_RE.match(str(meta.get("_text") or "").strip()))


def _last_worked(conn, *, bot_id: str, user_id: str,
                 names: list[str]) -> Mapping[str, Any] | None:
    """The session of this bot's latest turn on the card (any origin), within the age limit.

    A turn only guessed onto the card because the bot holds it
    (``active_assignment``, e.g. the user's unrelated chat) is not work on it.
    """
    return conn.execute(text("""
        SELECT s.id AS session_id, s.status, s.session_metadata->>'origin' AS origin
        FROM turn_logs t LEFT JOIN messages m ON m.id = t.trigger_message_id
        JOIN sessions s ON s.id = COALESCE(t.history_session_id, m.session_id)
        WHERE t.bot_id = :bot AND s.user_id = :user AND s.status <> 'deleted'
          AND upper(t.task_ref) = ANY(CAST(:names AS text[]))
          AND COALESCE(t.task_attribution_source, '') <> 'active_assignment'
          AND t.created_at > now() - make_interval(hours => :hours)
        ORDER BY t.created_at DESC LIMIT 1
    """), {"bot": bot_id, "user": user_id, "names": names,
           "hours": MAX_AGE_HOURS}).mappings().first()


def card_aliases(conn, task_ref: str) -> list[str]:
    """Every name of the card, upper-cased: ``TASK-N`` and its id.

    Turns are attributed under either name (an association stamps the id), so
    both must match. Auto deliveries record both names at send; a card with
    none of those in the last week matches its own name only.
    """
    ref = task_ref.strip()
    found = conn.execute(text("""
        SELECT payload_json::jsonb->'task_aliases' FROM inter_bot_deliveries
        WHERE created_at > now() - interval '7 days'
          AND payload_json::jsonb->'task_aliases' ?| CAST(:refs AS text[])
        ORDER BY created_at DESC LIMIT 1
    """), {"refs": [ref, ref.upper(), ref.lower()]}).scalar()
    names = {ref.upper()}
    for name in found or []:
        if isinstance(name, str) and name.strip():
            names.add(name.strip().upper())
    return sorted(names)


def _card_session(conn, *, bot_id: str, user_id: str, task_ref: str,
                  aliases: list[str] | None = None) -> Mapping[str, Any] | None:
    """The card's own session (``origin=task``), newest first, with its state.

    Only a session made for this card counts; a card worked in the bot's main
    session has none yet, and its next card event starts one. ``last_at`` is
    the session's latest turn (its start when it has none), ``resident`` its
    own latest gauge, ``main_started`` the bot's active main session start
    when it replaced an earlier main session (a ``/new`` after the card
    session retires it; a bot's first main session is no ``/new``) and
    ``model`` the model the
    session was made for.
    """
    names = aliases or card_aliases(conn, task_ref)
    return conn.execute(text("""
        WITH card AS (
          SELECT s.id, s.status, s.started_at, s.session_metadata->>'model' AS model
          FROM sessions s
          WHERE s.bot_id = :bot AND s.user_id = :user AND s.status <> 'deleted'
            AND s.session_metadata->>'origin' = :origin
            AND upper(s.session_metadata->>'task_ref') = ANY(CAST(:names AS text[]))
          ORDER BY s.started_at DESC LIMIT 1
        ), turns AS (
          SELECT t.created_at, t.token_usage_json
          FROM turn_logs t LEFT JOIN messages m ON m.id = t.trigger_message_id, card
          WHERE t.bot_id = :bot
            AND COALESCE(t.history_session_id, m.session_id) = card.id
            AND t.created_at > now() - make_interval(hours => :hours)
        )
        SELECT card.id AS session_id, card.status, 'task' AS origin, card.model,
               COALESCE((SELECT max(created_at) FROM turns), card.started_at) AS last_at,
               (SELECT (token_usage_json::jsonb->>'resident_tokens')::bigint FROM turns
                 WHERE token_usage_json IS NOT NULL
                   AND token_usage_json::jsonb ? 'resident_tokens'
                 ORDER BY created_at DESC LIMIT 1) AS resident,
               (SELECT a.started_at FROM sessions a WHERE a.bot_id = :bot
                 AND a.user_id = :user AND a.status = 'active'
                 AND EXISTS (SELECT 1 FROM sessions p WHERE p.bot_id = :bot
                   AND p.user_id = :user AND p.id <> a.id AND p.status <> 'deleted'
                   AND p.started_at < a.started_at
                   AND COALESCE(p.session_metadata->>'origin', '')
                       NOT IN ('task', 'automation'))
                 LIMIT 1) AS main_started,
               card.started_at,
               (card.started_at > now() - make_interval(hours => :hours)
                OR EXISTS (SELECT 1 FROM turns)) AS recent
        FROM card
    """), {"bot": bot_id, "user": user_id, "names": names, "origin": TASK_ORIGIN,
           "hours": MAX_AGE_HOURS}).mappings().first()


def model_key(config, ref) -> str | None:
    """The catalog model key for an endpoint id or model ref; None when unknown.

    Both paths key a card session by this, so a wake-up's bound ``name@path``
    and a turn's endpoint id agree whatever the SDK model id looks like.
    """
    if config is None or ref in (None, ""):
        return None
    try:
        found = config.resolve_model(ref, default={}) or {}
    except Exception:
        return None
    key = found.get("model_key") if isinstance(found, dict) else None
    return str(key) if key else None


def routes_to_card(task_ref: str | None, message_kind: str | None,
                   metadata: Mapping[str, Any] | None, text: str | None = None) -> bool:
    """Whether a delivery with these fields runs in a card session.

    Such a delivery never takes the main session's automatic health reset and
    never shares a batched turn: its session is the card's, chosen at claim.
    """
    if not (task_ref or "").strip():
        return False
    meta = metadata or {}
    if meta.get("ordinary_chat") is not None:
        return False
    mode = requested_mode(meta)
    if mode in ("task", "fresh"):
        return True
    if text:
        meta = {**meta, "_text": text}
    return mode == "auto" and is_card_event(Delivery(task_ref, message_kind, "", meta))


def usable(row: Mapping[str, Any] | None, *, threshold: int, percent: int,
           model: str | None = None) -> bool:
    """The card's session may take this turn.

    Retired by age (no turn within ``MAX_AGE_HOURS``), size (auto-new limit),
    a ``/new`` since it started, or a model change since it was made.
    """
    if not row or not row.get("session_id"):
        return False
    if row.get("status") == "deleted" or row.get("origin") != TASK_ORIGIN:
        return False
    if row.get("recent") is False:
        return False
    main_started, started = row.get("main_started"), row.get("started_at")
    if main_started is not None and started is not None and main_started > started:
        return False
    if model and row.get("model") and row["model"] != model:
        return False
    from .session_lifecycle.auto_new import trigger_ratio_reached

    return not trigger_ratio_reached(row.get("resident"), threshold, percent)


def fresh_session(conn, *, bot_id: str, user_id: str, task_ref: str,
                  model: str | None = None) -> str:
    from ..memory.postgresql_short_term import PostgreSQLShortTermManager

    meta = {"created_inactive": True, "origin": TASK_ORIGIN, "task_ref": task_ref.upper(),
            "title": task_ref.upper(), "title_source": "task"}
    if model:
        meta["model"] = model
    return PostgreSQLShortTermManager.create_inactive_session_row(
        conn, bot_id=bot_id, user_id=user_id, session_metadata=meta,
    )


def choose(conn, delivery: Delivery, *, bot_id: str, user_id: str,
           threshold: int, percent: int, aliases: list[str] | None = None,
           model: str | None = None) -> str | None:
    """The session id this delivered turn runs in, or None for the current one.

    A card event (``auto``) or ``task`` runs in the card's own session when it
    is usable, else in a fresh one made for the card; the bot's main session
    is never borrowed. ``current`` and free-text messages under ``auto`` stay
    where they are.
    """
    # The user's own chat (ordinary_chat rows) is filtered out by the caller;
    # a user-authored card handoff is card work like any other.
    task_ref = (delivery.task_ref or "").strip()
    if not task_ref:
        return None
    mode = requested_mode(delivery.metadata)
    if mode == "current" or (mode == "auto" and not is_card_event(delivery)):
        return None
    names = aliases or card_aliases(conn, task_ref)
    if mode != "fresh":
        last = _last_worked(conn, bot_id=bot_id, user_id=user_id, names=names)
        if last is not None and last.get("origin") != TASK_ORIGIN:
            # The card was last worked outside a card session (main): an auto
            # card event stays there while it is still the bot's main session,
            # named explicitly so the wake path marks it card_session. A handoff
            # or an explicit ``task`` choice gets the card's own session instead.
            if (mode == "auto" and last.get("status") == "active"
                    and not is_handoff(delivery) and last.get("session_id")):
                return str(last["session_id"])
        if mode == "task" or last is None or last.get("origin") == TASK_ORIGIN:
            row = _card_session(conn, bot_id=bot_id, user_id=user_id, task_ref=task_ref,
                                aliases=names)
            if usable(row, threshold=threshold, percent=percent, model=model):
                return str(row["session_id"])
        if not is_handoff(delivery) and mode == "auto":
            return None
    named = next((n for n in (aliases or []) if n.upper().startswith("TASK-")), task_ref)
    return fresh_session(conn, bot_id=bot_id, user_id=user_id, task_ref=named, model=model)


def _remote_aliases(task_ref: str) -> list[str]:
    """Both names from BawtHub; called only outside any lock. [] on failure."""
    try:
        import asyncio

        from ..inter_bot_auto_delivery import resolve_task_aliases

        return [n.upper() for n in asyncio.run(resolve_task_aliases(task_ref)) if n]
    except Exception:
        return []


def resolve_aliases(conn, task_ref: str) -> list[str]:
    """Both card names: local delivery rows first, then BawtHub. Never call under a lock."""
    names = card_aliases(conn, task_ref)
    if len(names) < 2:
        names = sorted(set(names) | set(_remote_aliases(task_ref)))
    return names


def route_delivery(engine, *, delivery_id: str, bot_id: str, user_id: str,
                   threshold: int, percent: int, pinned: str | None = None,
                   model: str | None = None) -> str | None:
    """Load the delivery row and choose; None (keep the request's session) on any failure.

    A caller-pinned ``session_id`` always wins: a wake-up is routed when its
    run is prepared (``prompt_delivery``), so its pinned thread is already
    the routed one. Runs in a worker thread, never under a lock.
    """
    if engine is None or not delivery_id or pinned:
        return None
    try:
        with engine.connect() as conn:
            row = conn.execute(text("""
                SELECT task_id, message_kind, author_entity_type, metadata_json,
                       payload_json::jsonb->'messages'->-1->>'content' AS body
                FROM inter_bot_deliveries WHERE id = :id AND target_bot_id = :bot
            """), {"id": delivery_id, "bot": bot_id}).mappings().first()
            if row is None or not row["task_id"]:
                return None
            meta = row["metadata_json"] or {}
            if isinstance(meta, str):
                import json
                meta = json.loads(meta)
            if meta.get("ordinary_chat") is not None:
                return None
            meta = {**meta, "_text": row["body"] or ""}
            delivery = Delivery(task_ref=row["task_id"], message_kind=row["message_kind"],
                                author_type=row["author_entity_type"], metadata=meta)
            mode = requested_mode(meta)
            if mode == "current" or (mode == "auto" and not is_card_event(delivery)):
                return None
            aliases = card_aliases(conn, row["task_id"])
        if len(aliases) < 2:
            aliases = sorted(set(aliases) | set(_remote_aliases(row["task_id"])))
        with engine.begin() as conn:
            return choose(conn, delivery, bot_id=bot_id, user_id=user_id,
                          threshold=threshold, percent=percent, aliases=aliases,
                          model=model)
    except Exception:
        log.warning("task session routing failed for delivery %s; current session", delivery_id,
                    exc_info=True)
        return None


_SIDE_WORK_SQL = """
WITH t AS (
  SELECT t.created_at, t.task_ref, t.status, t.response_text,
         COALESCE(t.history_session_id, m.session_id) AS session_id
  FROM turn_logs t LEFT JOIN messages m ON m.id = t.trigger_message_id
  WHERE t.bot_id = :bot AND t.created_at > now() - make_interval(hours => :hours)
), mine AS (
  -- Finished turns only: the turn now being built is already logged as open.
  SELECT max(created_at) AS last FROM t
  WHERE session_id = :sid AND status NOT IN ('pending', 'streaming', 'reserved')
)
SELECT DISTINCT ON (upper(t.task_ref)) t.task_ref, t.created_at,
       t.response_text
FROM t JOIN sessions s ON s.id = t.session_id, mine
WHERE t.session_id <> :sid AND t.task_ref IS NOT NULL
  AND s.session_metadata->>'origin' = :origin
  AND t.status = 'ok'
  AND t.created_at > COALESCE(mine.last, now() - make_interval(hours => :hours))
ORDER BY upper(t.task_ref), t.created_at DESC
"""


def side_work_lines(engine, *, bot_id: str, session_id: str, limit: int = 5) -> str:
    """One line per card worked in a card session since this session's last turn.

    Empty for a card session itself, or when nothing ran elsewhere. Never raises.
    """
    if engine is None or not bot_id or not session_id:
        return ""
    try:
        with engine.connect() as conn:
            origin = conn.execute(text(
                "SELECT session_metadata->>'origin' FROM sessions WHERE id = :sid"
            ), {"sid": session_id}).scalar()
            if origin == TASK_ORIGIN:
                return ""
            raw = conn.execute(text(_SIDE_WORK_SQL), {
                "bot": bot_id, "sid": session_id, "origin": TASK_ORIGIN,
                "hours": MAX_AGE_HOURS,
            }).mappings().all()
            # One line per card, under its TASK-N name, whichever name a turn used.
            newest: dict[str, dict] = {}
            looked: dict[str, list[str]] = {}
            for row in raw:
                ref = row["task_ref"]
                if ref not in looked:
                    looked[ref] = resolve_aliases(conn, ref)
                names = looked[ref]
                shown = next((n for n in names if n.startswith("TASK-")), row["task_ref"])
                kept = newest.get(shown)
                if kept is None or row["created_at"] > kept["created_at"]:
                    newest[shown] = {**row, "task_ref": shown}
    except Exception:
        log.debug("side work recap failed for %s", bot_id, exc_info=True)
        return ""
    if not newest:
        return ""
    rows = sorted(newest.values(), key=lambda r: r["created_at"], reverse=True)[:limit]
    lines = []
    for row in rows:
        gist = " ".join(str(row["response_text"] or "").split())
        if len(gist) > 160:
            gist = gist[:157].rstrip() + "..."
        lines.append(f"- {row['task_ref']}: {gist or '(no reply text)'}")
    return ("[Since your last turn here, you worked on these cards in their own sessions:\n"
            + "\n".join(lines) + "]\n")
