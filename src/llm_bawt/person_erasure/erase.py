"""Delete one person's data from this store, for "Delete my account" (TASK-4766).

BawtHub checks who is asking, calls this, and removes the sign-in only after it
succeeds. So every step here can be run again: a failure leaves someone who can
still sign in and finish.

1. Refuse while one of their turns or server jobs is running.
2. One transaction deletes their rows and strips them from the records that stay.
3. Stored files and bridge transcripts go after the commit. A stored file's row stays until the
   file is gone, and the bridges say when a transcript is, so the next try finds what is left.
4. Look for rows written meanwhile; report the deletion incomplete if any remain.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from redis.exceptions import RedisError
from sqlalchemy import text
from sqlalchemy.exc import IntegrityError, SQLAlchemyError

from ..bot_reference_sweep import schema_columns
from . import traces
from .rules import GONE, KEPT, LAST, LINKED, deleted_predicates

log = logging.getLogger(__name__)

LOCK_TIMEOUT = "5s"
# Their rows can be written while the first pass runs; a second one takes those.
PASSES = 3
# Deleted after the commit, each file with its row, by the column that says whose it is.
_FILED = {"tool_call_records": "user_id", "media_generations": "owner_user_id", "media_assets": "owner_user_id"}
# A chat shows none of these, so a picture only they name isn't in use.
_RAW_LOGS = frozenset({"turn_egress_requests", "turn_logs", "llm_response_records"})
SCAN_SECONDS = 120


class ErasureRefused(RuntimeError):
    """Nothing was deleted."""

    def __init__(self, message: str, code: str):
        super().__init__(message)
        self.code = code


class ErasureIncomplete(RuntimeError):
    """Some of it is deleted. Running it again finishes the job."""


def _predicates(schema: dict[str, set[str]]) -> list[tuple[str, str]]:
    """``(table, predicate)`` for the person's own rows, the ones others are found through last."""
    found = []
    for table, columns in schema.items():
        mine = deleted_predicates(table, columns)
        if mine and table not in _FILED:
            found.append((table, " OR ".join(f"({p})" for p in mine.values())))
    return sorted(found, key=lambda item: (LAST.index(item[0]) + 1 if item[0] in LAST else 0, item[0]))


def _refuse_while_active(conn, user: str, schema: dict[str, set[str]]) -> None:
    if "turn_logs" in schema and conn.execute(text(
            "SELECT 1 FROM turn_logs WHERE user_id = :user AND ended_at IS NULL LIMIT 1"), {"user": user}).first():
        raise ErasureRefused("A bot is still working on something for you. Stop it or wait for it to finish, "
                             "then try again.", "active")
    if "ops_jobs" in schema:
        from ..ops.models import JOB_TERMINAL_STATES

        if conn.execute(text("SELECT 1 FROM ops_jobs WHERE caller_user_id = :user AND state <> ALL(:done) LIMIT 1"),
                        {"user": user, "done": sorted(JOB_TERMINAL_STATES)}).first():
            raise ErasureRefused("A server job you started is still running. Wait for it to finish, then try again.",
                                 "active")


def _close_open_approvals(conn, user: str, schema: dict[str, set[str]]) -> None:
    """Nobody is left to answer them, and nothing may run from one whose details are gone."""
    from ..approvals.models import (
        CONT_DISPATCHING, CONT_PENDING, CONT_SUPPRESSED, EXEC_PENDING, EXEC_RUNNING, EXEC_SKIPPED,
        KIND_MCP, REQ_APPROVED, REQ_CANCELLED, REQ_PENDING,
    )

    if "tool_approval_requests" not in schema:
        return
    # Unanswered, or approved with the work not done: cancelled, and its claim revoked.
    conn.execute(text(
        "UPDATE tool_approval_requests SET status = :cancelled, continuation_state = :suppressed, "
        "continuation_claim_token = NULL, continuation_next_attempt_at = NULL, execution_claim_token = NULL, "
        "execution_state = CASE WHEN request_kind = :mcp THEN :skipped ELSE execution_state END "
        "WHERE user_id = :user AND (status = :pending "
        "OR (status = :approved AND request_kind = :mcp AND execution_state = ANY(:unfinished)))"),
        {"user": user, "cancelled": REQ_CANCELLED, "suppressed": CONT_SUPPRESSED, "pending": REQ_PENDING,
         "approved": REQ_APPROVED, "mcp": KIND_MCP, "skipped": EXEC_SKIPPED,
         "unfinished": [EXEC_PENDING, EXEC_RUNNING]})
    # Done, with its result still to be told to a bot: it stays approved and is told to nobody.
    conn.execute(text(
        "UPDATE tool_approval_requests SET continuation_state = :suppressed, continuation_claim_token = NULL, "
        "continuation_next_attempt_at = NULL WHERE user_id = :user AND continuation_state = ANY(:open)"),
        {"user": user, "suppressed": CONT_SUPPRESSED, "open": [CONT_PENDING, CONT_DISPATCHING]})


def _retire_playground(conn, user: str) -> None:
    from ..playground.store import PlaygroundStore

    PlaygroundStore.retire_owned_by(conn, user)


def _claim_stored_results(conn, user: str) -> None:
    """Some tool calls say whose they are only through their turn, which is about to go."""
    conn.execute(text(
        "UPDATE tool_call_records SET user_id = :user WHERE result_blob_key IS NOT NULL "
        "AND turn_id IN (SELECT id FROM turn_logs WHERE user_id = :user)"), {"user": user})


def _erase_rows(engine, user: str, redis) -> dict[str, int]:
    """Step 2. Returns the rows changed per table."""
    changed: dict[str, int] = {}

    def run(table: str, sql: str, params: dict[str, Any]) -> None:
        count = conn.execute(text(sql), params).rowcount
        if count:
            changed[table] = changed.get(table, 0) + count

    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
        schema = schema_columns(conn)
        _refuse_while_active(conn, user, schema)
        jobs = list(conn.execute(text("SELECT job_id FROM prompt_schedules WHERE owner_user_id = :user FOR UPDATE"),
                                 {"user": user}).scalars()) if "prompt_schedules" in schema else []
        if {"tool_call_records", "turn_logs"} <= schema.keys():
            _claim_stored_results(conn, user)
        outside = traces.find(conn, user) if {"sessions", "turn_logs"} <= schema.keys() else []
        _close_open_approvals(conn, user, schema)
        if "playground_artifacts" in schema:
            _retire_playground(conn, user)
        mine = {"user": user, "jobs": jobs}
        for link in LINKED:
            if {link.table, *link.needs} <= schema.keys():
                run(link.table, f"DELETE FROM {link.table} WHERE {link.predicate}", mine)
        for rule in KEPT:
            if rule.table not in schema:
                continue
            changes = ", ".join(f'"{c}" = {v}' for c, v in rule.changes.items() if c in schema[rule.table])
            run(rule.table, f"UPDATE {rule.table} SET {changes} WHERE {rule.predicate}", {"user": user, "gone": GONE})
        for table, predicate in _predicates(schema):
            run(table, f'DELETE FROM "{table}" WHERE {predicate}', {"user": user})
        if "runtime_settings" in schema:
            # The server has no owner until somebody sets it up again.
            conn.execute(text("DELETE FROM runtime_settings WHERE scope_type = 'global' "
                              "AND key = 'install_owner_user_id' AND value_json = to_json(CAST(:user AS text))::text"),
                         {"user": user})
        traces.park(redis, user, outside)
    return changed


def _files_to_delete(engine, user: str, media, keep: frozenset[str]) -> list[str]:
    """Identical uploads are one file, owned by whoever sent it first. One that anything left
    here, a page in somebody's Playground or a task (``keep``) names stays, no longer as this person's. So does one somebody else
    uploaded lately, for a message they may not have sent yet. It gets ``GONE`` and not "no
    owner", which would let everyone see it. A file already left that way goes too once nothing
    names it: the nightly cleanup deletes nothing on a server with no chats or tasks left."""
    from ..media.assets import SHARED_LATELY
    from ..media.references import DEFAULT_GRACE_DAYS, collect_local_references

    who = {"user": user, "gone": GONE}
    with engine.connect() as conn:
        if not conn.execute(text("SELECT 1 FROM media_assets WHERE owner_user_id IN (:user, :gone) LIMIT 1"), who).first():
            return []
    with engine.connect() as conn:
        shown, _ = collect_local_references(
            conn, read_blob=lambda key: media.backend.get(key), deadline=time.monotonic() + SCAN_SECONDS, skip=_RAW_LOGS)
    stays = ("(id = ANY(:shown) OR id IN (SELECT asset_id FROM media_generations WHERE asset_id IS NOT NULL) "
             f"OR {SHARED_LATELY})")
    rules = {**who, "shown": sorted(keep | shown), "days": DEFAULT_GRACE_DAYS}
    with engine.begin() as conn:
        conn.execute(text(f"UPDATE media_assets SET owner_user_id = :gone WHERE owner_user_id = :user AND {stays}"), rules)
        return list(conn.execute(text("SELECT id FROM media_assets WHERE owner_user_id = :user "
                                      f"OR (owner_user_id = :gone AND NOT {stays})"), rules).scalars())


def _erase_files(engine, user: str, media, studio, keep: frozenset[str]) -> int:
    """Step 3: each of their stored files, then its row."""
    from ..media.references import DEFAULT_GRACE_DAYS
    from ..sessions.tool_call_store import delete_stored_results

    results = delete_stored_results(engine, user)
    with engine.connect() as conn:
        made = conn.execute(text("SELECT id, file_path, thumbnail_path FROM media_generations "
                                 "WHERE owner_user_id = :user"), {"user": user}).all()
    for row in made:  # first: a Studio row can point at an asset
        for path in filter(None, (row.file_path, row.thumbnail_path)):
            with engine.connect() as conn:
                shared = conn.execute(text("SELECT 1 FROM media_generations WHERE id <> :id "
                                           "AND :path IN (file_path, thumbnail_path)"),
                                      {"id": row.id, "path": path}).first()
            if not shared:
                studio.delete(path)
        with engine.begin() as conn:
            conn.execute(text("DELETE FROM media_generations WHERE id = :id"), {"id": row.id})
    assets = _files_to_delete(engine, user, media, keep)
    for asset in assets:  # one somebody else uploaded since the scan stays theirs until the next pass
        media.delete_unless_shared(asset, days=DEFAULT_GRACE_DAYS)
    return results + len(made) + len(assets)


def remaining(engine, user: str) -> dict[str, int]:
    """Rows that still name the person, by table."""
    left = {}
    with engine.connect() as conn:
        schema = schema_columns(conn)
        checks = [*_predicates(schema), *((table, f"{column} = :user") for table, column in _FILED.items()),
                  *((rule.table, rule.predicate) for rule in KEPT)]
        for table, predicate in checks:
            if table not in schema:
                continue
            count = conn.execute(text(f'SELECT count(*) FROM "{table}" WHERE {predicate}'), {"user": user}).scalar_one()
            if count:
                left[table] = left.get(table, 0) + count
    return left


def erase_person(engine, user: str, *, keep: frozenset[str] = frozenset(), media=None, studio=None,
                 redis=None) -> dict[str, int]:
    """Delete everything of ``user``'s here; the rows changed per table.

    Raises ``ErasureRefused`` with nothing deleted, or ``ErasureIncomplete``
    when a later try has to finish it. ``redis`` is None only on a server
    that has none, so no bridge either. ``keep``: stored files the tasks show.
    """
    user = (user or "").strip()
    if not user or user == GONE:
        raise ValueError("a person's id is required")
    if media is None:
        from ..media.store import get_media_store

        media = get_media_store()
    if studio is None:
        from ..media.storage import MediaStorage

        studio = MediaStorage()

    total: dict[str, int] = {}
    left: dict[str, int] = {}
    for attempt in range(PASSES):
        try:
            changed = _erase_rows(engine, user, redis)
        except ErasureRefused as exc:
            if attempt:
                raise ErasureIncomplete(str(exc)) from exc
            raise
        except IntegrityError as exc:
            log.warning("a record still points at a deleted person's data", exc_info=True)
            raise ErasureIncomplete("Some records couldn't be deleted.") from exc
        except (SQLAlchemyError, RedisError) as exc:
            log.warning("could not delete a person's rows", exc_info=True)
            if attempt:
                raise ErasureIncomplete("The database stopped answering.") from exc
            raise ErasureRefused("The database is busy. Try again in a moment.", "busy") from exc
        for table, count in changed.items():
            total[table] = total.get(table, 0) + count
        try:
            files = _erase_files(engine, user, media, studio, keep)
            traces.delete(redis, user)
        except traces.BridgeSilent as exc:
            log.warning("a deleted person's transcripts are still there: %s", exc)
            raise ErasureIncomplete(str(exc)) from exc
        except Exception as exc:  # noqa: BLE001 - the rows are gone; the next try takes the files
            log.warning("could not delete a person's stored files", exc_info=True)
            raise ErasureIncomplete("Some stored files couldn't be deleted.") from exc
        if files:
            total["files"] = total.get("files", 0) + files
        left = remaining(engine, user)
        if not left:
            return total
    log.warning("rows still name a deleted person: %s", sorted(left))
    raise ErasureIncomplete("New records appeared while yours were being deleted.")
