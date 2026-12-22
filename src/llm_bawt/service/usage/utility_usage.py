"""One usage row per background model call (TASK-1538, TASK-3841).

``complete_utility`` (recall synthesis, session titles, media prompt expansion,
``/v1/llm/complete`` summaries and consolidation) writes one ``utility_usage``
row per call on every access path, subscription and local included. Every other
job (summaries, profile upkeep, image captions) gets its row from
:func:`job_call`, which the monitored job client opens around each call and
which stays out of the way when ``complete_utility`` is already recording it.
This table answers "what does each background job use and cost". A provider's
balance still comes only from ``api_balance_ledger`` (TASK-1733); both take the
cost of a call from the same place, the client's spend recorder.

Token counts come from the provider response that the client hands to
``report_usage``: :func:`capture` opens a per-call box and :func:`note_response`
fills it. A call whose provider reported nothing is stored with an estimate and
``estimated=true``. ``cost_usd`` is NULL when the cost is unknown, never 0; 0
means a local model. No prompt, query, evidence or completion text is stored.
"""

from __future__ import annotations

import logging
import time
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any, Iterator

from sqlalchemy import inspect, text

logger = logging.getLogger(__name__)

TOKEN_KEYS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")
MAX_ROLLUP_DAYS = 90
UTILITY_USAGE_SCHEMA_REVISION = "0016_utility_usage_cost"

_CALL: ContextVar[dict | None] = ContextVar("utility_usage_call", default=None)


@contextmanager
def capture() -> Iterator[dict]:
    """Collect provider usage reported during one utility call."""
    box: dict = {}
    token = _CALL.set(box)
    try:
        yield box
    finally:
        _CALL.reset(token)


def note_response(response: Any) -> None:
    """Add a completed response's provider usage to the open call, if any.

    Summed, so a client that makes more than one request for a call counts all
    of them. Never raises.
    """
    box = _CALL.get()
    if box is None or response is None:
        return
    try:
        from .background_spend import normalize_usage

        usage = normalize_usage(response)
    except Exception:  # noqa: BLE001
        return
    if not usage or "input_tokens" not in usage:
        return
    totals = box.setdefault("usage", dict.fromkeys(TOKEN_KEYS, 0))
    for key in TOKEN_KEYS:
        totals[key] += int(usage.get(key) or 0)


def note_cost(cost: Decimal | None) -> None:
    """Add one response's cost to the open call, if any; None is an unknown cost."""
    box = _CALL.get()
    if box is not None:
        box.setdefault("costs", []).append(cost)


def _text_chars(messages: Any) -> int:
    return sum(len(str(getattr(m, "content", "") or "")) for m in messages or [])


@contextmanager
def job_call(job: str, model: str | None, messages: Any) -> Iterator[dict]:
    """Record one background job call under its job name.

    Set ``box["reply"]`` to the result. Inside an open call (``complete_utility``
    names the caller and writes its own row) this records nothing, so no call
    is counted twice.
    """
    if _CALL.get() is not None:
        yield {}
        return
    start = time.perf_counter()
    outcome = "ok"
    with capture() as box:
        try:
            yield box
        except BaseException as error:
            outcome = "timeout" if isinstance(error, TimeoutError) or "timeout" in type(error).__name__.lower() else "error"
            raise
        finally:
            reply = box.get("reply")
            if outcome == "ok" and isinstance(reply, str):
                if not reply.strip():
                    outcome = "empty"
                elif reply.lstrip().startswith("ERROR:"):
                    outcome, reply = "error", ""
            record(build_row(
                caller=job, bot_id=None, model=model, box=box,
                estimate={"input_tokens": _text_chars(messages) // 4,
                          "output_tokens": len(reply) // 4 if isinstance(reply, str) else 0},
                elapsed_ms=(time.perf_counter() - start) * 1000, outcome=outcome,
            ))


def bootstrap_utility_usage_schema(conn) -> None:
    """Idempotent DDL shared by compatibility startup and revision 0006."""
    if getattr(getattr(conn, "dialect", None), "name", None) != "postgresql":
        return
    catalog = inspect(conn)
    if not catalog.has_table("utility_usage"):
        conn.execute(text("""
        CREATE TABLE IF NOT EXISTS utility_usage (
            id BIGSERIAL PRIMARY KEY,
            created_at TIMESTAMPTZ NOT NULL,
            caller VARCHAR(64) NOT NULL,
            bot_id VARCHAR(64),
            model VARCHAR(128),
            input_tokens INTEGER NOT NULL DEFAULT 0,
            cache_read_tokens INTEGER NOT NULL DEFAULT 0,
            cache_write_tokens INTEGER NOT NULL DEFAULT 0,
            output_tokens INTEGER NOT NULL DEFAULT 0,
            estimated BOOLEAN NOT NULL,
            elapsed_ms INTEGER NOT NULL,
            outcome VARCHAR(32) NOT NULL,
            cost_usd NUMERIC(18, 8)
        )
        """))
    elif "cost_usd" not in {column["name"] for column in catalog.get_columns("utility_usage")}:
        # TASK-3841. NULL: the cost is unknown, as for every row written before this.
        conn.execute(text("ALTER TABLE utility_usage ADD COLUMN IF NOT EXISTS cost_usd NUMERIC(18, 8)"))
    indexes = {index["name"] for index in inspect(conn).get_indexes("utility_usage")}
    if "ix_utility_usage_created" not in indexes:
        conn.execute(text(
            "CREATE INDEX IF NOT EXISTS ix_utility_usage_created ON utility_usage (created_at)"
        ))


def ensure_utility_usage_schema(conn) -> None:
    """Retain runtime DDL only until Alembic owns it, on the caller's connection."""
    if getattr(getattr(conn, "dialect", None), "name", None) != "postgresql":
        return
    from ...utils.alembic_state import is_at_or_after, read_revision

    if not is_at_or_after(read_revision(conn), UTILITY_USAGE_SCHEMA_REVISION):
        bootstrap_utility_usage_schema(conn)


def build_row(*, caller: str, bot_id: str | None, model: str | None, box: dict,
              estimate: dict[str, int] | None, elapsed_ms: float, outcome: str) -> dict:
    """The stored row: provider usage when reported, else the flagged estimate."""
    usage = box.get("usage")
    estimated = usage is None
    costs = box.get("costs")
    cost = sum(costs, Decimal(0)) if costs and None not in costs else None
    tokens = usage if usage is not None else {**dict.fromkeys(TOKEN_KEYS, 0), **(estimate or {})}
    return {
        "created_at": datetime.now(timezone.utc), "caller": caller[:64],
        "bot_id": bot_id[:64] if bot_id else None, "model": model[:128] if model else None,
        **{key: int(tokens.get(key) or 0) for key in TOKEN_KEYS},
        "estimated": estimated, "elapsed_ms": max(int(elapsed_ms), 0), "outcome": outcome[:32],
        "cost_usd": cost,
    }


def _default_engine():
    from ..dependencies import get_service

    return get_service()._turn_log_store.engine


def record(row: dict, *, engine: Any = None) -> None:
    """Insert one row. Never raises: recording must not fail the call that ran."""
    try:
        engine = engine if engine is not None else _default_engine()
        if engine is None or engine.dialect.name != "postgresql":
            return
        with engine.begin() as conn:
            conn.execute(text("""
                INSERT INTO utility_usage (created_at, caller, bot_id, model, input_tokens,
                    cache_read_tokens, cache_write_tokens, output_tokens, estimated, elapsed_ms, outcome, cost_usd)
                VALUES (:created_at, :caller, :bot_id, :model, :input_tokens, :cache_read_tokens,
                    :cache_write_tokens, :output_tokens, :estimated, :elapsed_ms, :outcome, :cost_usd)
            """), row)
            # TASK-1184: wake the state watcher (topic ``utility_usage``) so an
            # open usage view refreshes, including for calls outside a turn.
            from ..commit_wake import notify_in_transaction

            notify_in_transaction(conn)
    except Exception as error:  # noqa: BLE001
        # No traceback: this can run while a provider error is being raised, and
        # the chained text may hold prompt content or a key.
        logger.warning("utility usage row not recorded (%s): %s", row.get("caller"), type(error).__name__)


def rollup(conn, *, days: int, now: datetime | None = None) -> list[dict]:
    """Per UTC day x caller totals for the last ``days`` days, newest first.

    ``unpriced_calls`` are calls that ran but whose cost is unknown. A failed
    call the provider reported nothing for is only a failure.
    """
    days = min(max(int(days), 1), MAX_ROLLUP_DAYS)
    now = now or datetime.now(timezone.utc)
    since = (now - timedelta(days=days - 1)).replace(hour=0, minute=0, second=0, microsecond=0)
    rows = conn.execute(text("""
        SELECT (created_at AT TIME ZONE 'UTC')::date AS day, caller,
               COUNT(*) AS calls,
               COALESCE(SUM(input_tokens), 0) AS input_tokens,
               COALESCE(SUM(cache_read_tokens), 0) AS cache_read_tokens,
               COALESCE(SUM(cache_write_tokens), 0) AS cache_write_tokens,
               COALESCE(SUM(output_tokens), 0) AS output_tokens,
               COUNT(*) FILTER (WHERE estimated) AS estimated_calls,
               COUNT(*) FILTER (WHERE outcome <> 'ok') AS failed_calls,
               COALESCE(SUM(cost_usd), 0) AS cost_usd,
               COUNT(*) FILTER (WHERE cost_usd IS NULL AND (outcome = 'ok' OR NOT estimated)) AS unpriced_calls
        FROM utility_usage WHERE created_at >= :since
        GROUP BY 1, 2 ORDER BY 1 DESC, 2
    """), {"since": since}).mappings().all()
    return [{**{k: int(v) for k, v in row.items() if k not in ("day", "caller", "cost_usd")},
             "cost_usd": float(row["cost_usd"]),
             "day": row["day"].isoformat(), "caller": row["caller"]} for row in rows]
