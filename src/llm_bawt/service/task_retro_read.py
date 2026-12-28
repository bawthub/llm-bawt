"""Bounded, read-only usage projection. No prompts, results or task mutations."""
from __future__ import annotations

import json
from datetime import datetime

from sqlalchemy import text

from .task_retro_accounting import usage_facts, usage_totals

MAX_RETRO_TURNS = 20_000
MAX_RETRO_LINKS = 20_000

# Almost all of a read is unpacking each turn's stored usage, which the planner
# does not price, so it never splits the scan across workers by itself.
_PARALLEL = text("""
    SELECT set_config('max_parallel_workers_per_gather', '4', true),
           set_config('parallel_setup_cost', '0', true),
           set_config('parallel_tuple_cost', '0', true),
           set_config('min_parallel_table_scan_size', '0', true),
           set_config('min_parallel_index_scan_size', '0', true)
""")

# The usage record is mostly context detail; only the fields usage_facts() reads leave the DB.
# A lateral join, not a scalar subquery: Postgres runs those outside the workers.
_READ = text("""
    WITH links AS (
        SELECT bot_id, trigger_message_id, array_agg(DISTINCT task_ref) AS refs
        FROM jsonb_to_recordset(CAST(:links AS jsonb))
             AS l(bot_id text, trigger_message_id text, task_ref text)
        GROUP BY bot_id, trigger_message_id
    )
    SELECT t.id, t.bot_id, t.trigger_message_id, t.created_at, t.ended_at,
           t.status, t.model, t.task_ref, t.task_attribution_source,
           row_to_json(u) AS usage, d.task_id AS delivery_task, d.message_kind,
           l.refs AS linked_tasks
    FROM turn_logs t
    LEFT JOIN inter_bot_deliveries d
      ON d.turn_id=t.id AND d.target_bot_id=t.bot_id
     AND d.payload_json->>'user'=t.user_id
    LEFT JOIN links l ON l.bot_id=t.bot_id AND l.trigger_message_id=t.trigger_message_id
    LEFT JOIN LATERAL json_to_record(
        CASE WHEN t.token_usage_json IS JSON OBJECT THEN CAST(t.token_usage_json AS json) END
    ) AS u(access_path json, turn_request_totals json, total_cost_usd json,
           output_tokens json, cost_source json, usage_status json) ON true
    WHERE t.user_id=:user AND t.bot_id=ANY(CAST(:bots AS text[]))
      AND t.status <> 'reserved'
      AND (CAST(:start AS timestamptz) IS NULL OR t.created_at>=CAST(:start AS timestamptz))
      AND (CAST(:end AS timestamptz) IS NULL OR t.created_at<CAST(:end AS timestamptz))
      AND (CAST(:refs AS text[]) IS NULL
           OR t.task_ref=ANY(CAST(:refs AS text[]))
           OR d.task_id=ANY(CAST(:refs AS text[]))
           OR l.refs && CAST(:refs AS text[]))
    ORDER BY t.created_at, t.id
    LIMIT :limit
""")


def attribution(row):
    """Strong explicit evidence first; never charge one turn to several tasks."""
    ref, source = row["task_ref"], row["task_attribution_source"]
    linked = row["linked_tasks"] or []
    if ref and source == "association":
        return ref, source
    if len(linked) > 1:
        return None, "ambiguous"
    if len(linked) == 1:
        return linked[0], "task_turn_link"
    if row["delivery_task"]:
        return row["delivery_task"], "delivery"
    return ref, source or "unattributed"


def read_retro_turns(conn, *, user, bots, links, refs=None, start=None, end=None):
    conn.execute(_PARALLEL)
    rows = conn.execute(_READ, {
        "user": user, "bots": bots, "links": json.dumps(links),
        "refs": refs, "start": start, "end": end, "limit": MAX_RETRO_TURNS + 1,
    }).mappings().all()
    truncated = len(rows) > MAX_RETRO_TURNS
    rows = rows[:MAX_RETRO_TURNS]
    turns = []
    for row in rows:
        ref, source = attribution(row)
        turns.append({
            "id": row["id"], "bot_id": row["bot_id"],
            "trigger_message_id": row["trigger_message_id"],
            "created_at": row["created_at"].isoformat(),
            "ended_at": row["ended_at"].isoformat() if row["ended_at"] else None,
            "task_ref": ref, "attribution_source": source,
            "linked_tasks": row["linked_tasks"] or [],
            "candidate_task_refs": list(dict.fromkeys(filter(None, [
                row["task_ref"], row["delivery_task"], *(row["linked_tasks"] or []),
            ]))),
            "status": row["status"], "model": row["model"],
            "message_kind": row["message_kind"], **usage_facts(row["usage"]),
        })
    return {"turns": turns, "truncated": truncated, "limit": MAX_RETRO_TURNS}


def read_quota_fleet(conn, *, user, bots, start, end, access_path, window=None):
    """Whole-fleet spend on one Claude subscription in [start, end), as totals.

    Each subscription has its own weekly limit, so only turns on ``access_path``,
    the one the snapshot describes, count towards it.

    ``window`` is an unfiltered (start, end, read_retro_turns result) already in
    hand; only the parts of the quota week it doesn't cover are read again.
    """
    turns, truncated, gaps = [], False, [(start, end)]
    if window is not None and window[0] < end and window[1] > start:
        covered_from, covered_to, read = window
        turns = [t for t in read["turns"] if start <= datetime.fromisoformat(t["created_at"]) < end]
        truncated = read["truncated"]
        gaps = [(start, covered_from), (covered_to, end)]
    for gap_start, gap_end in gaps:
        if gap_start < gap_end:
            read = read_retro_turns(conn, user=user, bots=bots, links=[], start=gap_start, end=gap_end)
            turns += read["turns"]
            truncated = truncated or read["truncated"]
    totals = usage_totals([t for t in turns if t["billing_mode"] == "subscription"
                           and (t["model"] or "").endswith(f"@{access_path}")])
    return {"fleet": {"turns": totals["turns"], "priced_turns": totals["measured_turns"]["cost_usd"],
                      "cost_usd": totals["cost_usd"]},
            "truncated": truncated or len(turns) > MAX_RETRO_TURNS}


def read_retro_messages(conn, *, user, bots, refs=None, start=None, end=None):
    """Structured, task-indexed deliveries only; includes steering and queued rows."""
    rows = conn.execute(text("""
        SELECT id, task_id, sender_bot_id, target_bot_id, created_at
        FROM inter_bot_deliveries
        WHERE payload_json->>'user'=:user AND task_id IS NOT NULL
          AND sender_bot_id=ANY(CAST(:bots AS text[]))
          AND target_bot_id=ANY(CAST(:bots AS text[]))
          AND (CAST(:refs AS text[]) IS NULL OR task_id=ANY(CAST(:refs AS text[])))
          AND (CAST(:start AS timestamptz) IS NULL OR created_at>=CAST(:start AS timestamptz))
          AND (CAST(:end AS timestamptz) IS NULL OR created_at<CAST(:end AS timestamptz))
        ORDER BY created_at, id LIMIT :limit
    """), {"user": user, "bots": bots, "refs": refs, "start": start,
           "end": end, "limit": MAX_RETRO_TURNS + 1}).mappings().all()
    return {
        "messages": [{"id": row["id"], "task_ref": row["task_id"],
                      "created_at": row["created_at"].isoformat()}
                     for row in rows[:MAX_RETRO_TURNS]],
        "messages_truncated": len(rows) > MAX_RETRO_TURNS,
    }


def cached_claude_quota():
    """Only an existing snapshot; this read never refreshes provider usage."""
    from ..claude_accounts import DEFAULT_ACCESS_PATH, DEFAULT_PROVIDER_ID
    from .usage import get_cached

    snapshot = get_cached(DEFAULT_PROVIDER_ID)
    if snapshot is None or snapshot.status != "ok" or not snapshot.fetched_at:
        return None
    for window in snapshot.limits:
        if (window.id == "weekly_all" and window.resets_at is not None
                and window.used_pct is not None
                and window.resets_at - 604800 <= snapshot.fetched_at < window.resets_at):
            return {"start": window.resets_at - 604800, "end": window.resets_at,
                    "fetched_at": snapshot.fetched_at, "utilization_pct": window.used_pct,
                    "access_path": DEFAULT_ACCESS_PATH}
    return None


def window_datetime(seconds):
    from datetime import timezone
    return datetime.fromtimestamp(seconds, tz=timezone.utc)
