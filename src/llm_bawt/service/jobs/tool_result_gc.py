"""Prune transient overflow tool-result blobs + legacy payload rows (TASK-594).

Large tool results are content-addressed (``toolblobs/<sha256>``) in the object
store and are transient by nature — read on a rare "download full result" click,
never part of the durable conversation. This nightly sweep expires them so the
object store (and the pre-migration Postgres fallback table) stay lean.

What it prunes past ``retention_days``:

* **Object-store blobs.** A blob is a *candidate* if some ``tool_call_records``
  row older than the cutoff points at it. Because keys are content-addressed,
  the SAME blob can be shared by a NEWER record — so we subtract the *keep-set*
  (keys referenced by any row within retention) before deleting. Only keys that
  no surviving record needs are removed. Records whose blob we actually deleted
  get ``result_blob_key`` cleared and ``result_payload_available`` set false, so
  the UI stops offering a dead download link (the inline preview stays).
* **Legacy Postgres overflow rows.** ``tool_call_result_payloads`` rows attached
  to records older than the cutoff are deleted outright (this is the fallback
  table; the record keeps its preview).
* **Captured provider requests.** Bodies in ``turn_egress_requests`` older than
  the cutoff are cleared; each row keeps its size and hash.
* **Contents of edited files** that no changed-file row names, whatever the
  retention: their chat, bot or person was deleted, or the file was edited again.

The ``tool_call_records`` rows THEMSELVES are never deleted — they are the tool
timeline / audit. Only the heavy result body is reclaimed.

Re-entrancy: each blob delete commits with its own pointer clear, in paced
batches; legacy pruning is one short transaction. A crash
mid-run is safe because the next sweep recomputes the remaining set.
Blob deletes are idempotent (missing keys are not an error).

Result payload
--------------
``{"retention_days", "dry_run", "blob_candidates", "blobs_deleted",
   "records_cleared", "legacy_rows_pruned", "request_bodies_expired",
   "edit_contents_deleted", "errors"}``
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from typing import Any

from sqlalchemy import bindparam, text

from ..http_errors import safe_error_text

logger = logging.getLogger(__name__)

#: Default retention for overflow tool results. Overridable per task via
#: ``payload["retention_days"]`` (scheduler reads it from ``config_json``).
DEFAULT_RETENTION_DAYS = 14

#: Blob deletes between pauses. Each can take a quarter second of disk, and a
#: burst of 50 made every turn's save wait behind it (TASK-5203).
BLOB_DELETE_BATCH = 5

#: Pause between blob batches. An unpaced 80k-blob backlog saturated the disks
#: Postgres and Grafana share and caused statement/lock timeouts (TASK-2815);
#: pacing keeps the sweep to a fraction of the disk while it drains a backlog.
BLOB_BATCH_PAUSE_SECONDS = 2.0


def _distinct_keys(conn, *, older_than: bool, retention_days: int) -> set[str]:
    """DISTINCT non-null result_blob_key for records on one side of the cutoff."""
    comparison = "<" if older_than else ">="
    sql = text(
        f"""
        SELECT DISTINCT result_blob_key
        FROM tool_call_records
        WHERE result_blob_key IS NOT NULL
          AND created_at {comparison} NOW() - make_interval(days => :days)
        """
    )
    rows = conn.execute(sql, {"days": retention_days}).fetchall()
    return {row[0] for row in rows if row[0]}


def run_tool_result_gc(
    config: Any,
    *,
    retention_days: int = DEFAULT_RETENTION_DAYS,
    dry_run: bool = False,
    blob_backend=None,
    pause: Callable[[float], bool | None] = time.sleep,
) -> dict[str, Any]:
    """Execute one tool-result GC sweep. Returns the counts payload.

    Parameters
    ----------
    config:
        Object exposing the shared engine via
        :func:`llm_bawt.utils.db.get_shared_engine`.
    retention_days:
        Overflow results older than this are eligible for pruning (default 14).
    dry_run:
        Compute the counts without deleting anything.
    blob_backend:
        Optional pre-built backend; defaults to the shared tool-results backend.
        ``None`` (no object store) skips blob deletion but still prunes legacy
        Postgres rows.
    pause:
        Rests between batches; returning True leaves the rest for the next
        run. The nightly job passes :class:`~.pacing.SweepPace`.
    """
    from llm_bawt.utils.db import get_shared_engine

    from ..changed_files.store import delete_unused_contents
    from ..egress_capture_store import EgressCaptureStore
    from ...sessions.tool_call_store import _get_tool_blob_backend, delete_blob_if_unused

    engine = get_shared_engine(config)
    if engine is None:
        raise RuntimeError(
            "tool_result_gc requires a Postgres engine; config has no DB credentials"
        )

    backend = blob_backend if blob_backend is not None else _get_tool_blob_backend()

    result: dict[str, Any] = {
        "retention_days": retention_days,
        "dry_run": dry_run,
        "blob_candidates": 0,
        "blobs_deleted": 0,
        "records_cleared": 0,
        "legacy_rows_pruned": 0,
        "request_bodies_expired": 0,
        "edit_contents_deleted": 0,
        "errors": [],
    }

    captures = EgressCaptureStore(engine)
    result["request_bodies_expired"] = captures.expire_bodies(
        retention_days=retention_days, dry_run=dry_run, pause=pause)
    try:
        result["edit_contents_deleted"] = delete_unused_contents(engine, dry_run=dry_run, pause=pause)
    except Exception as exc:  # the next run finds the rest
        logger.warning("tool_result_gc: edited files' contents not cleaned up: %s", exc)
        result["errors"].append({"key": "turn_diffs", "error": safe_error_text(exc)})

    with engine.begin() as conn:
        expired = _distinct_keys(conn, older_than=True, retention_days=retention_days)
        keep = _distinct_keys(conn, older_than=False, retention_days=retention_days)
        to_delete = sorted(expired - keep)  # content-addressed keep-set guard
        result["blob_candidates"] = len(to_delete)

        legacy_count_sql = text(
            """
            SELECT COUNT(*)
            FROM tool_call_result_payloads p
            JOIN tool_call_records r ON r.id = p.tool_call_record_id
            WHERE r.created_at < NOW() - make_interval(days => :days)
            """
        )

        if dry_run:
            result["legacy_rows_pruned"] = int(
                conn.execute(legacy_count_sql, {"days": retention_days}).scalar() or 0
            )
            logger.info(
                "tool_result_gc DRY RUN: %d blob(s) eligible, %d legacy row(s) eligible (retention=%dd)",
                result["blob_candidates"],
                result["legacy_rows_pruned"],
                retention_days,
            )
            return result

    # Each delete is its own short transaction: one spanning thousands of network
    # deletes outlived idle_in_transaction_session_timeout, rolled back every
    # night and left the same backlog to redo (TASK-2789).
    if backend is not None:
        for start in range(0, len(to_delete), BLOB_DELETE_BATCH):
            if start and pause(BLOB_BATCH_PAUSE_SECONDS):
                break
            for key in to_delete[start : start + BLOB_DELETE_BATCH]:
                try:
                    # Rechecks the keep-set: a new turn may have adopted the
                    # blob since it was listed.
                    cleared = delete_blob_if_unused(engine, backend, key, expire_days=retention_days)
                except Exception as exc:  # pragma: no cover - backend transport
                    logger.warning("tool_result_gc: blob delete failed key=%s: %s", key, exc)
                    result["errors"].append({"key": key, "error": safe_error_text(exc)})
                    continue
                if cleared is not None:
                    result["blobs_deleted"] += 1
                    result["records_cleared"] += cleared
    elif to_delete:
        logger.warning(
            "tool_result_gc: %d blob(s) eligible but no object store available; "
            "leaving keys in place",
            len(to_delete),
        )

    with engine.begin() as conn:
        # Prune legacy payloads and clear their availability in one DB transaction.
        # Preserve previews and any surviving object-store reference.
        prune_sql = text(
            """
            DELETE FROM tool_call_result_payloads
            WHERE tool_call_record_id IN (
                SELECT id FROM tool_call_records
                WHERE created_at < NOW() - make_interval(days => :days)
            )
            RETURNING tool_call_record_id
            """
        )
        pruned_ids = conn.execute(prune_sql, {"days": retention_days}).scalars().all()
        result["legacy_rows_pruned"] = len(pruned_ids)
        if pruned_ids:
            clear_legacy_sql = text(
                """
                UPDATE tool_call_records
                SET result_payload_available = FALSE
                WHERE id IN :ids AND result_blob_key IS NULL
                  AND result_payload_available
                """
            ).bindparams(bindparam("ids", expanding=True))
            cleared = conn.execute(clear_legacy_sql, {"ids": pruned_ids})
            result["records_cleared"] += cleared.rowcount or 0

    logger.info(
        "tool_result_gc: deleted %d blob(s), cleared %d record(s), pruned %d legacy row(s), "
        "expired %d captured request(s), deleted %d unused edit content(s) "
        "(retention=%dd, errors=%d)",
        result["blobs_deleted"],
        result["records_cleared"],
        result["legacy_rows_pruned"],
        result["request_bodies_expired"],
        result["edit_contents_deleted"],
        retention_days,
        len(result["errors"]),
    )
    return result
