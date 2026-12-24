"""Which session a delivered card turn runs in (TASK-3261).

Every delivery runs in the bot's current (active) session by default:
handoffs, receipts, reviews, wake-ups and messages alike. A switch costs a
full-price read of the other session's context, so it happens only when it is
cheap or asked for. The delivery's ``metadata["session"]`` chooses:

- ``auto`` (default): the current session, unless the session that last
  worked the card is another one whose prompt cache is still warm (a turn ran
  in it within ``CACHE_WARM_SECONDS``); then that one.
- ``task``: the session that last worked the card (within ``MAX_AGE_HOURS``),
  else the current one.
- ``fresh``: a new session for the card, seeded from it.
- ``current``: the current session.

A session is resumed only while it is under the auto-new limit
(``agent_auto_new_percent`` of the model's compact threshold, TASK-3279) and
was made for the bot's current model; ``auto`` also never returns to a session
a ``/new`` left behind. There are no background sessions: a turn that runs in
another session makes it the bot's active one (``activate``), so the user's
own messages, typed while watching, land in the session doing the work.

The user's own messages never route here: only bot and system deliveries do.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Mapping

from sqlalchemy import text
from ..memory.read_scope import not_private_session
from ..prompt_text import prompt_text

from ..utils.bot_partition import sanitize_table_name
from ..utils.error_text import note_fallback

log = logging.getLogger(__name__)

MAX_AGE_HOURS = 12
# The SDK prompt cache TTL: a session idle longer is re-read at full price.
CACHE_WARM_SECONDS = 300
MODES = ("auto", "task", "current", "fresh")
TASK_ORIGIN = "task"


@dataclass(frozen=True)
class Delivery:
    task_ref: str | None
    message_kind: str | None
    author_type: str
    metadata: Mapping[str, Any]


def requested_mode(metadata: Mapping[str, Any] | None) -> str:
    value = str((metadata or {}).get("session") or "auto").strip().lower()
    return value if value in MODES else "auto"


def _last_worked(conn, *, bot_id: str, user_id: str,
                 names: list[str]) -> Mapping[str, Any] | None:
    """The session of this bot's latest turn on the card (any origin), with its state.

    A turn only guessed onto the card because the bot holds it
    (``active_assignment``, e.g. the user's unrelated chat) is not work on it.
    ``warm`` is whether any turn ran in that session within the cache TTL,
    ``resident`` its latest context gauge, ``after_new`` whether a ``/new``
    started the bot's active session after the card was last worked there.
    """
    return conn.execute(text(f"""
        WITH last AS (
          SELECT s.id, s.status, s.session_metadata->>'model' AS model,
                 t.created_at AS worked_at
          FROM turn_logs t LEFT JOIN messages m
            ON m.bot_id = :storage_bot AND m.id = t.trigger_message_id
          JOIN sessions s ON s.id = COALESCE(t.history_session_id, m.session_id)
          WHERE t.bot_id = :bot AND s.user_id = :user AND s.status <> 'deleted'
            AND {not_private_session()}
            AND t.lane = 'main'
            AND upper(t.task_ref) = ANY(CAST(:names AS text[]))
            AND COALESCE(t.task_attribution_source, '') <> 'active_assignment'
            AND t.created_at > now() - make_interval(hours => :hours)
          ORDER BY t.created_at DESC LIMIT 1
        ), turns AS (
          SELECT t.created_at, t.token_usage_json
          FROM turn_logs t LEFT JOIN messages m
            ON m.bot_id = :storage_bot AND m.id = t.trigger_message_id, last
          WHERE t.bot_id = :bot
            AND COALESCE(t.history_session_id, m.session_id) = last.id
            AND t.created_at > now() - make_interval(hours => :hours)
        )
        SELECT last.id AS session_id, last.status, last.model,
               EXISTS (SELECT 1 FROM turns
                        WHERE created_at > now() - make_interval(secs => :warm)) AS warm,
               (SELECT (token_usage_json::jsonb->>'resident_tokens')::bigint FROM turns
                 WHERE token_usage_json IS NOT NULL
                   AND token_usage_json::jsonb ? 'resident_tokens'
                 ORDER BY created_at DESC LIMIT 1) AS resident,
               EXISTS (SELECT 1 FROM sessions a WHERE a.bot_id = :bot
                 AND a.user_id = :user AND a.status = 'active' AND a.id <> last.id
                 AND a.started_at > last.worked_at
                 AND jsonb_array_length(COALESCE(
                       a.session_metadata::jsonb->'reset_predecessor_ids',
                       '[]'::jsonb)) > 0) AS after_new
        FROM last
    """), {"bot": bot_id, "storage_bot": sanitize_table_name(bot_id), "user": user_id,
           "names": names, "hours": MAX_AGE_HOURS,
           "warm": CACHE_WARM_SECONDS}).mappings().first()


# Repeats the predicate of ix_inter_bot_delivery_task_aliases, so it is used.
_NAMES_CARD = ("payload_json ? 'task_aliases'"
               " AND payload_json->'task_aliases' ?| CAST(:refs AS text[])")


def card_aliases(conn, task_ref: str) -> list[str]:
    """Every name of the card, upper-cased: ``TASK-N`` and its id.

    Turns are attributed under either name (an association stamps the id), so
    both must match. Auto deliveries record both names at send; a card with
    none of those in the last week matches its own name only.
    """
    ref = task_ref.strip()
    found = conn.execute(text(f"""
        SELECT payload_json->'task_aliases' FROM inter_bot_deliveries
        WHERE created_at > now() - interval '7 days' AND {_NAMES_CARD}
        ORDER BY created_at DESC LIMIT 1
    """), {"refs": [ref, ref.upper(), ref.lower()]}).scalar()
    names = {ref.upper()}
    for name in found or []:
        if isinstance(name, str) and name.strip():
            names.add(name.strip().upper())
    return sorted(names)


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
                   metadata: Mapping[str, Any] | None) -> bool:
    """Whether a delivery with these fields asks for a session of its own.

    Such a delivery never takes the main session's automatic health reset and
    never shares a batched turn: its session is chosen at claim. An ``auto``
    delivery batches and steers as an ordinary one; its warm resume applies
    only when it runs on its own.
    """
    if not (task_ref or "").strip():
        return False
    meta = metadata or {}
    if meta.get("ordinary_chat") is not None:
        return False
    return requested_mode(meta) in ("task", "fresh")


def resumable(row: Mapping[str, Any] | None, *, threshold: int, percent: int,
              model: str | None = None) -> bool:
    """The session that last worked the card may take this turn.

    Not when it is gone, over the auto-new limit, or made for another model.
    """
    if not row or not row.get("session_id") or row.get("status") == "deleted":
        return False
    if model and row.get("model") and row["model"] != model:
        return False
    from .session_lifecycle.auto_new import trigger_ratio_reached

    return not trigger_ratio_reached(row.get("resident"), threshold, percent)


def fresh_session(conn, *, bot_id: str, user_id: str, task_ref: str,
                  model: str | None = None) -> str:
    """A new session row for the card; the turn binding makes it the active one."""
    from ..memory.postgresql_short_term import PostgreSQLShortTermManager

    meta = {"origin": TASK_ORIGIN, "task_ref": task_ref.upper(),
            "title": task_ref.upper(), "title_source": "task"}
    if model:
        meta["model"] = model
    return PostgreSQLShortTermManager.create_inactive_session_row(
        conn, bot_id=bot_id, user_id=user_id, session_metadata=meta,
    )


def choose(conn, delivery: Delivery, *, bot_id: str, user_id: str,
           threshold: int, percent: int, aliases: list[str] | None = None,
           model: str | None = None) -> str | None:
    """The session id this delivered turn runs in, or None for the current one."""
    # The user's own chat (ordinary_chat rows) is filtered out by the caller.
    task_ref = (delivery.task_ref or "").strip()
    if not task_ref:
        return None
    mode = requested_mode(delivery.metadata)
    if mode == "current":
        return None
    names = aliases or card_aliases(conn, task_ref)
    if mode == "fresh":
        named = next((n for n in names if n.upper().startswith("TASK-")), task_ref)
        return fresh_session(conn, bot_id=bot_id, user_id=user_id, task_ref=named, model=model)
    last = _last_worked(conn, bot_id=bot_id, user_id=user_id, names=names)
    if not last or last.get("status") == "active":
        return None
    if not resumable(last, threshold=threshold, percent=percent, model=model):
        return None
    if mode == "task" or (last.get("warm") and not last.get("after_new")):
        return str(last["session_id"])
    return None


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
                SELECT task_id, message_kind, author_entity_type, metadata_json
                FROM inter_bot_deliveries WHERE id = :id AND target_bot_id = :bot
            """), {"id": delivery_id, "bot": bot_id}).mappings().first()
            if row is None or not row["task_id"]:
                return None
            meta = row["metadata_json"] or {}
            if isinstance(meta, str):
                import json
                meta = json.loads(meta)
            if meta.get("ordinary_chat") is not None or requested_mode(meta) == "current":
                return None
            delivery = Delivery(task_ref=row["task_id"], message_kind=row["message_kind"],
                                author_type=row["author_entity_type"], metadata=meta)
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


def is_card_wakeup(engine, delivery_id: str | None) -> bool:
    """Whether this delivery is a card-tagged wake-up routed at prepare (``card_session``)."""
    if engine is None or not delivery_id:
        return False
    try:
        with engine.connect() as conn:
            snap = conn.execute(text(
                "SELECT snapshot_json FROM prompt_occurrences WHERE delivery_id = :id"
            ), {"id": delivery_id}).scalar()
        if isinstance(snap, str):
            import json
            snap = json.loads(snap)
        note_fallback("card wake-ups", None)
        return bool((snap or {}).get("card_session"))
    except Exception as exc:
        note_fallback("card wake-ups", exc)
        return False


def activate(db_backend, *, session_id: str, bot_id: str, user_id: str) -> bool:
    """Make the routed session the bot's active one; True when it switched.

    No-op (False) when it already is. Never raises.
    """
    try:
        get_sess = getattr(db_backend, "get_session", None)
        row = get_sess(session_id) if callable(get_sess) else None
        if not row or row.get("status") == "active":
            return False
        switch = getattr(db_backend, "activate_session", None)
        return bool(callable(switch) and switch(session_id, bot_id=bot_id, user_id=user_id))
    except Exception:
        log.warning("activating routed session %s for %s failed", session_id, bot_id,
                    exc_info=True)
        return False


_SIDE_WORK_SQL = """
WITH t AS (
  SELECT t.created_at, t.task_ref, t.status, t.response_text,
         COALESCE(t.history_session_id, m.session_id) AS session_id
  FROM turn_logs t LEFT JOIN messages m
            ON m.bot_id = :storage_bot AND m.id = t.trigger_message_id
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
                "bot": bot_id, "storage_bot": sanitize_table_name(bot_id),
                "sid": session_id, "origin": TASK_ORIGIN, "hours": MAX_AGE_HOURS,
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
    return prompt_text("chat.task_work_recap", variables={"cards": "\n".join(lines)}) + "\n"
