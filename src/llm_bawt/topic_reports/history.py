"""A person's reports of the last days, each with what its turn cost (TASK-4786).

The numbers are the ones the turn, the bot's other model calls and the searches left behind. Nothing is
counted twice or worked out later, and a subscription or a local model has no price.
"""
from __future__ import annotations

import json
from collections.abc import Collection
from datetime import datetime, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from sqlalchemy import text

from .sources import resolve
from .store import KEPT_DAYS

_REPORTS = """
    SELECT r.*, w.bot_id, w.timezone, coalesce(b.name, w.bot_id) AS bot_name,
           t.model, t.latency_ms, t.created_at AS asked_at, t.ended_at, t.token_usage_json,
           t.response_text AS reply, t.error_text
    FROM topic_reports r JOIN topic_watches w ON w.id = r.watch_id
    LEFT JOIN bot_profiles b ON b.slug = w.bot_id
    LEFT JOIN turn_logs t ON t.id = r.turn_id
    WHERE w.user_id = :user AND r.slot >= :since AND (CAST(:bots AS text[]) IS NULL OR w.bot_id = ANY(:bots))
      AND r.status NOT IN ('collecting', 'writing')
    ORDER BY r.slot DESC
"""
#: The app asks the bot's model for a topic's names while the bot waits for its stories.
_HELPERS = """
    SELECT input_tokens, output_tokens, cost_usd FROM utility_usage
    WHERE caller = 'topic_reports' AND bot_id = :bot AND created_at BETWEEN :start AND :end
"""


def week(conn, user_id: str, *, now: datetime, bots: Collection[str] | None = None) -> list[dict[str, Any]]:
    """The finished reports of the last days, newest first; ``bots`` limits whose."""
    rows = conn.execute(text(_REPORTS), {
        "user": user_id, "since": now - timedelta(days=KEPT_DAYS),
        "bots": None if bots is None else sorted(bots)}).mappings()
    return [_report(conn, dict(row)) for row in rows]


def _report(conn, row: dict[str, Any]) -> dict[str, Any]:
    zone = ZoneInfo(row["timezone"])
    return {
        "id": row["id"], "bot_id": row["bot_id"], "bot_name": row["bot_name"],
        "topic": row["topic"], "label": resolve(row["topic"]).label, "status": row["status"],
        "at": (row["ended_at"] or row["updated_at"]).astimezone(zone).isoformat(),
        "day": row["slot"].astimezone(zone).date().isoformat(), "timezone": row["timezone"],
        "turn_id": row["turn_id"], "message_id": row["message_id"], "attempt": row["attempt"],
        "opened": row["opened_at"] is not None,
        "stories": row["items"], "sources": row["sources"], "missing": row["missing"],
        "reply": row["reply"] if row["message_id"] else None, "error": row["error_text"],
        "usage": _usage(conn, row) if row["token_usage_json"] or row["model"] else None,
    }


def _usage(conn, row: dict[str, Any]) -> dict[str, Any]:
    """What the turn used. ``cost_usd`` is what was charged for it, or None with ``billing`` saying why."""
    used = json.loads(row["token_usage_json"] or "{}")
    access = used.get("access_path") or {}
    # Without totals it was one request, counted in parts.
    totals = {**used, "input_tokens": sum(used.get(key) or 0 for key in (
        "input_tokens", "cache_read_tokens", "cache_creation_tokens")), **(used.get("turn_request_totals") or {})}
    kind = used.get("cost_kind")
    local = access.get("vendor") == "local" or access.get("engine_kind") in ("llama-cpp", "vllm", "ollama")
    billing = ("local" if local else "subscription" if access.get("billing_mode") == "subscription"
               else "billed" if kind == "billed" else "unknown")
    helpers = [dict(call) for call in conn.execute(text(_HELPERS), {
        "bot": row["bot_id"], "start": row["asked_at"], "end": row["ended_at"] or row["updated_at"]}).mappings()]
    cost = None
    if billing == "billed":  # the helper calls run on the same model, so they are billed too
        cost = float(used["total_cost_usd"] or 0) + sum(float(call["cost_usd"] or 0) for call in helpers)
    return {
        "model": (row["model"] or "").split("@")[0] or None, "seconds": round((row["latency_ms"] or 0) / 1000, 1),
        "tokens_in": (totals.get("input_tokens") or 0) + sum(call["input_tokens"] for call in helpers),
        "tokens_out": (totals.get("output_tokens") or 0) + sum(call["output_tokens"] for call in helpers),
        "cached_in": totals.get("cache_read_tokens") or 0,
        "billing": billing, "cost_usd": None if cost is None else round(cost, 6),
        # BawtHub isn't told what a search costs, only that its key was used.
        "paid_searches": {source["label"]: source["searches"] for source in row["sources"]
                          if source["paid"] and source["searches"]},
    }
