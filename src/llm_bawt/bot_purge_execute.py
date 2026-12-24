"""Guarded execution of an exact, fresh bot purge preview (TASK-2045).

The caller confirms the ``manifest_digest`` of a ``purge-preview`` for the same
slug and action. Inside one PostgreSQL REPEATABLE READ transaction this module
fences profile/tag/prompt writers, recomputes the preview, refuses a changed
digest, refuses protected or active bots, then deletes exactly the rows the
recomputed preview selected (plus the profile and its tag rows for the combined
action) and commits once. Any refusal or database error rolls everything back:
there is never a partial profile delete.

Turn and delivery admission for the bot is fenced for the whole purge by its
admission lock, taken before the snapshot. Limits, stated rather than hidden:
other message/memory writers are not table-locked
(that would stall every bot). A row a writer commits after the snapshot is not
seen by the DELETE and survives; for a deleted profile it becomes orphan
storage that System → Clean up orphans covers. Stores outside local PostgreSQL
are reported ``unknown`` and are untouched.
"""
from __future__ import annotations

import re
import time
from typing import Any

from sqlalchemy import inspect, text
from sqlalchemy.exc import DBAPIError, IntegrityError, SQLAlchemyError

from .bot_identities import RESERVED_JOB_BOT_IDS
from .bot_purge_preview import collect_preview, normalize_slug

_DIGEST = re.compile(r"^[a-f0-9]{64}$")
LOCK_TIMEOUT = "3s"
ADMISSION_WAIT_SECONDS = 3.0
_ADMISSION_POLL_SECONDS = 0.05


class PurgeRefused(RuntimeError):
    """Nothing was deleted. ``status`` is the HTTP mapping of the 1897 contract."""

    status = 409
    code = "refused"

    def __init__(self, message: str, *, code: str | None = None):
        super().__init__(message)
        if code:
            self.code = code


class PurgeStale(PurgeRefused):
    status = 409
    code = "stale_preview"


class PurgeLocked(PurgeRefused):
    """Protected identity, active work or a busy writer fence (423)."""

    status = 423
    code = "locked"


class PurgeUnavailable(PurgeRefused):
    status = 503
    code = "unavailable"


class NotThrowaway(PurgeRefused):
    """The bot is older than the throwaway window: a throwaway delete refuses it."""

    status = 409
    code = "not_throwaway"


# TASK-3321: ``throwaway=true`` deletes a test bot and its data in one call
# with no preview, but only one created this recently. Fixtures live minutes to
# hours; an older bot needs the previewed purge.
THROWAWAY_MAX_AGE_HOURS = 48


PARTITION_PARENTS = ("messages", "forgotten_messages")


def tool_blob_keys(conn, slug: str) -> list[str]:
    """Stored large tool results of the bot's calls, read before the rows are deleted."""
    return list(conn.execute(text(
        "SELECT DISTINCT result_blob_key FROM tool_call_records "
        "WHERE bot_id=:s AND result_blob_key IS NOT NULL"), {"s": slug}).scalars())


def delete_scoped_rows(conn, slug: str, prompt_purge) -> dict[str, int]:
    """Delete exactly the standalone-purge selection on the caller's transaction.

    ``prompt_purge.guard`` must already have run on this connection. The
    predicates mirror ``bot_purge_inventory.DELETED``; partition rows use the
    sanitized storage key. Profile, tags, receipts and audit rows are retained.
    """
    storage = re.sub(r"[^a-z0-9_]", "", slug) or "default"
    deleted: dict[str, int] = {}

    def run(key: str, sql: str, value: str = slug) -> None:
        deleted[key] = conn.execute(text(sql), {"s": value}).rowcount

    # Partition parents (TASK-571): DELETE rows, never DROP the partition.
    for parent in PARTITION_PARENTS:
        run(parent, f"DELETE FROM {parent} WHERE bot_id=:s", storage)
    # Messages hold a non-cascading session FK: a foreign reference must roll
    # back the whole purge rather than erase another bot's rows.
    if "sessions" in prompt_purge.tables:
        run("sessions", "DELETE FROM sessions WHERE bot_id=:s")
    if "session_resumption_receipts" in prompt_purge.tables:
        run("session_resumption_receipts", "DELETE FROM session_resumption_receipts WHERE bot_id=:s")
    # companion_digests exists only if v0.1.222 or older ran again after 0023.
    for table in ("companion_person_digests", "companion_digests", "companion_moments", "companion_moment_cursors",
                  "bot_dreams"):
        if table in prompt_purge.tables:
            run(table, f"DELETE FROM {table} WHERE bot_id=:s")
    run("runtime_settings", "DELETE FROM runtime_settings WHERE scope_type='bot' AND scope_id=:s")
    # Attributes first: there is no FK cascade between the entity tables.
    for table in ("entity_profile_attributes", "entity_profiles"):
        run(table, f"DELETE FROM {table} WHERE CAST(entity_type AS TEXT) IN ('BOT','bot') AND entity_id=:s")
    if "entity_profile_attributes" in prompt_purge.tables:
        run("private_user_facts", "DELETE FROM entity_profile_attributes WHERE owner_bot_id=:s")
    deleted.update(prompt_purge.delete_jobs(slug))
    for table in ("prompt_template_versions", "prompt_templates"):
        run(table, f"DELETE FROM {table} WHERE scope_type='bot' AND scope_id=:s")
    # Legacy overflow payloads have no FK; select them through owned records.
    if "tool_call_result_payloads" in prompt_purge.tables:
        run("tool_call_result_payloads", "DELETE FROM tool_call_result_payloads WHERE tool_call_record_id IN "
            "(SELECT id FROM tool_call_records WHERE bot_id=:s)")
    run("tool_call_records", "DELETE FROM tool_call_records WHERE bot_id=:s")
    if "llm_response_records" in prompt_purge.tables:
        run("llm_response_records", "DELETE FROM llm_response_records WHERE bot_id=:s")
    if "worker_lifecycle_records" in prompt_purge.tables:
        run("worker_lifecycle_records", "DELETE FROM worker_lifecycle_records WHERE bot_id=:s")
    if "turn_egress_requests" in prompt_purge.tables:
        run("turn_egress_requests", "DELETE FROM turn_egress_requests WHERE turn_id IN "
            "(SELECT id FROM turn_logs WHERE bot_id=:s)")
    run("turn_logs", "DELETE FROM turn_logs WHERE bot_id=:s")
    # Content provenance (TASK-3307): edges first, they reference turn ids.
    if {"agent_content_lineage", "agent_content_turns"} <= prompt_purge.tables:
        run("agent_content_lineage", "DELETE FROM agent_content_lineage WHERE "
            "source_id IN (SELECT id FROM agent_content_turns WHERE bot_id=:s) "
            "OR target_id IN (SELECT id FROM agent_content_turns WHERE bot_id=:s)")
    for table in ("agent_content_turns", "agent_content_write_decisions", "chat_pending_questions",
                  "response_audio"):
        if table in prompt_purge.tables:
            run(table, f"DELETE FROM {table} WHERE bot_id=:s")
    return deleted


def drop_empty_partitions(engine, slug: str) -> list[str]:
    """Drop a profile-less bot's message partitions once they are empty (TASK-3307).

    Runs after the purge commits, in its own short transaction: a live bot (a
    profile exists, or any row is left) keeps its partitions, and a lock that
    can't be had quickly leaves them in place for the next purge. Returns the
    dropped table names.

    Partitions are named by the sanitized storage ID, which other slugs can
    share (``a-b`` and ``ab``). Under the storage lock bot creation takes, any
    profile or reserved alias with this storage ID keeps them; each partition
    is locked exclusively before its emptiness check, so no write can land
    between the check and the DROP (TASK-3327).
    """
    from . import bot_slug_aliases
    from .memory.postgresql import partition_name
    from .utils.bot_partition import lock_bot_storage, sanitize_table_name

    storage = sanitize_table_name(slug)
    dropped: list[str] = []
    try:
        with engine.begin() as conn:
            conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
            lock_bot_storage(conn, storage)
            slugs = conn.execute(text("SELECT slug FROM bot_profiles")).scalars()
            if any(sanitize_table_name(s) == storage for s in slugs):
                return []
            if bot_slug_aliases.storage_id_reserved(conn, storage):
                return []
            names = [partition_name(p, slug) for p in PARTITION_PARENTS]
            present = [n for n in names if conn.execute(text("SELECT to_regclass(:n)"), {"n": n}).scalar()]
            for name in present:
                conn.execute(text(f'LOCK TABLE "{name}" IN ACCESS EXCLUSIVE MODE'))
                if conn.execute(text(f'SELECT 1 FROM "{name}" LIMIT 1')).first():
                    return []
            for name in present:
                conn.execute(text(f'DROP TABLE "{name}"'))
                dropped.append(name)
    except SQLAlchemyError:
        return []
    evict_partition_caches(slug)
    return dropped


def evict_partition_caches(slug: str) -> None:
    """Drop cached partition Table objects so a later write re-resolves them."""
    storage = re.sub(r"[^a-z0-9_]", "", slug) or "default"
    try:
        from .memory.message_store import _forgotten_table_cache, _message_table_cache
    except ImportError:  # pragma: no cover - memory backend not importable
        return
    keys = {f"messages_p_{storage}", f"forgotten_messages_p_{storage}"}
    for cache in (_message_table_cache, _forgotten_table_cache):
        for key in list(cache):
            if key in keys:
                cache.pop(key, None)


def _check_protected(conn, slug: str, preview: dict) -> bool:
    """Refuse protected/unavailable scopes; return whether partition rows are owned."""
    from . import bot_slug_aliases

    if slug in RESERVED_JOB_BOT_IDS:
        raise PurgeLocked(f"{slug} is a reserved system identity and cannot be purged", code="protected")
    retired = bot_slug_aliases.aliases_for(conn, slug)
    if retired:
        raise PurgeRefused(f"{slug} still has retired slug aliases ({', '.join(retired)}); remove them first",
                           code="aliases")
    if preview["storage_ownership"]["status"] == "incomplete":
        raise PurgeUnavailable("A store needed to prove ownership is unavailable", code="unavailable")
    for entry in preview["inventory"]:
        if entry["store"] == "local_postgresql" and entry["coverage"] == "missing_table_or_columns" \
                and entry["key"] in _REQUIRED_DELETED_TABLES:
            raise PurgeUnavailable(f"Store {entry['key']} is unavailable", code="unavailable")
    # Delete partition rows only when the preview itself claimed them. Shared or
    # profile-less storage is reported unknown and left alone.
    rows = {e["key"]: e for e in preview["inventory"]}
    owned = all(rows[p]["disposition"] == "deleted" for p in PARTITION_PARENTS) or (
        preview["storage_ownership"]["status"] == "unproven_profileless" and _partitions_empty(preview))
    return owned and not bot_slug_aliases.storage_id_reserved(conn, preview["storage_id"])


def _partitions_empty(preview: dict) -> bool:
    """Unattributed message storage that holds no rows: nothing to misattribute.

    Only for ``unproven_profileless`` storage (no other bot claims it; an
    ambiguous one is still refused). A deleted test bot that never got a message has empty partitions whose
    ownership can't be proven from rows; purging it deletes nothing there and
    lets ``drop_empty_partitions`` remove them (TASK-3327).
    """
    rows = {e["key"]: e for e in preview["inventory"]}
    return all(rows.get(p, {}).get("observed_storage_count") == 0 for p in PARTITION_PARENTS)


# Executed unconditionally by delete_scoped_rows; other deleted tables are optional.
_REQUIRED_DELETED_TABLES = frozenset({
    "messages", "forgotten_messages", "runtime_settings", "entity_profile_attributes",
    "entity_profiles", "prompt_template_versions", "prompt_templates", "tool_call_records", "turn_logs",
})


def _acquire_admission_fence(raw, slug: str) -> None:
    """Hold the bot's turn-admission lock for the whole purge.

    Same key as ``turn_admission.lock_target`` and the delivery claim, so no
    turn or delivery can be admitted for this bot until the purge ends. It is
    taken at session level *before* the REPEATABLE READ transaction begins: a
    lock acquired by a statement inside that transaction would fix the snapshot
    before the wait, hiding a turn admitted while we waited. Non-blocking polls
    keep the session's lock_timeout untouched.
    """
    raw.execution_options(isolation_level="AUTOCOMMIT")
    deadline = time.monotonic() + ADMISSION_WAIT_SECONDS
    while True:
        with raw.begin():
            got = raw.execute(text("SELECT pg_try_advisory_lock(hashtext(:target))"), {"target": slug}).scalar_one()
        if got:
            return
        if time.monotonic() >= deadline:
            raise PurgeLocked(f"{slug} is starting or finishing a turn; try again in a moment", code="busy")
        time.sleep(_ADMISSION_POLL_SECONDS)


def _release_admission_fence(raw, slug: str) -> None:
    """Release the session lock; a connection that can't is discarded, which also frees it."""
    try:
        raw.execution_options(isolation_level="AUTOCOMMIT")
        with raw.begin():
            released = raw.execute(text("SELECT pg_advisory_unlock(hashtext(:target))"), {"target": slug}).scalar_one()
        if not released:
            raw.invalidate()
    except Exception:  # noqa: BLE001 — never return a pooled connection that may still hold it
        raw.invalidate()


def _check_active(conn, slug: str, tables: set[str]) -> None:
    from .delivery.turn_admission import MAIN_LANE, SIDE_LANE, classify_target

    if {"turn_logs"} <= tables:
        # The admission authority's own view, under its lock: any open turn row
        # (running, reserved or unrecovered) blocks. Age is not proof of
        # termination; an abandoned turn must be recovered first. A side chat's
        # turn writes the same bot's data, so both lanes count.
        for lane in (MAIN_LANE, SIDE_LANE):
            state = classify_target(conn, slug, exclude_turn_id=None, lane=lane)
            if not state.idle:
                raise PurgeLocked(f"{slug} has an open turn ({state.describe()}); stop it or wait for it to finish, "
                                  "then preview again", code="active")
    if "inter_bot_deliveries" in tables:
        pending = conn.execute(text(
            "SELECT count(*) FROM inter_bot_deliveries WHERE target_bot_id=:s "
            "AND (status IS NULL OR status NOT IN ('DELIVERED','FAILED','CANCELLED'))"), {"s": slug}).scalar_one()
        if pending:
            raise PurgeLocked(f"{slug} has {pending} undelivered message(s) addressed to it; cancel them or wait, "
                              "then preview again", code="active")


def _is_older_than_throwaway(conn, slug: str) -> bool:
    """True only for an existing profile created before the throwaway window."""
    young = conn.execute(text(
        "SELECT created_at >= now() - make_interval(hours => :h) FROM bot_profiles WHERE slug=:s"),
        {"s": slug, "h": THROWAWAY_MAX_AGE_HOURS}).scalar()
    return young is False


def _purge_in_snapshot(raw, slug: str, manifest_digest: str | None, delete_profile: bool,
                       tables: set[str]) -> tuple[dict[str, Any], dict[str, int], list[str]]:
    """The confirmed purge in one REPEATABLE READ transaction (admission already fenced).

    ``manifest_digest=None`` is the throwaway delete (TASK-3321): no preview
    round trip, allowed only for a profile created within
    ``THROWAWAY_MAX_AGE_HOURS``, checked under the same locks.
    """
    from .prompt_purge import PromptPurgeGuard

    conn = raw.execution_options(isolation_level="REPEATABLE READ")
    with conn.begin():
        conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
        conn.execute(text("LOCK TABLE bot_profiles, bot_profile_tags IN SHARE ROW EXCLUSIVE MODE"))
        prompt_purge = PromptPurgeGuard(conn, tables)
        try:
            prompt_purge.guard({slug})
        except ValueError as exc:
            raise PurgeLocked(str(exc), code="active") from exc
        # After the guard's table locks: the first SELECT fixes the snapshot.
        if manifest_digest is None:
            young = conn.execute(text(
                "SELECT created_at >= now() - make_interval(hours => :h) FROM bot_profiles WHERE slug=:s"),
                {"s": slug, "h": THROWAWAY_MAX_AGE_HOURS}).scalar()
            if young is None:
                raise PurgeRefused(f"Bot profile {slug} not found", code="not_found")
            if not young:
                raise NotThrowaway(f"{slug} is older than {THROWAWAY_MAX_AGE_HOURS}h")
        current = collect_preview(conn, slug, delete_profile=delete_profile)
        if manifest_digest is not None and current["manifest_digest"] != manifest_digest:
            raise PurgeStale("The bot's data changed since the preview; preview again")
        if delete_profile and current["profile_version"]["state"] != "present":
            raise PurgeRefused(f"Bot profile {slug} not found", code="not_found")
        owned = _check_protected(conn, slug, current)
        _check_active(conn, slug, prompt_purge.tables)

        if not owned:
            # Unattributable message storage cannot be purged, and its rows
            # still reference this bot's sessions, so a partial purge would
            # either fail on the FK or misreport sessions.
            raise PurgeLocked(f"Message storage for {slug} can't be tied to this bot alone, so its data "
                              "can't be purged. Delete the profile only, or resolve the shared storage "
                              "first.", code="protected")
        blobs = tool_blob_keys(conn, slug)
        deleted = delete_scoped_rows(conn, slug, prompt_purge)
        if delete_profile:
            deleted["bot_profile_tags"] = conn.execute(
                text("DELETE FROM bot_profile_tags WHERE bot_slug=:s"), {"s": slug}).rowcount
            deleted["bot_profiles"] = conn.execute(
                text("DELETE FROM bot_profiles WHERE slug=:s"), {"s": slug}).rowcount
            from .bot_policy_events import policy_changed
            policy_changed(conn)
        if manifest_digest is None:
            # Throwaway (TASK-3401): nothing that names the bot survives, including
            # the receipts and audit rows a previewed purge keeps.
            from .bot_reference_sweep import SweepIncomplete, sweep_bot_references
            try:
                swept = sweep_bot_references(conn, slug)
            except SweepIncomplete as exc:
                raise PurgeRefused(str(exc), code="dependent") from exc
            for key, n in swept.items():
                deleted[f"swept:{key}"] = n
    return current, deleted, blobs


def execute_bot_purge(engine, slug: str, *, manifest_digest: str | None, delete_profile: bool,
                      throwaway: bool = False) -> dict[str, Any]:
    """Run one confirmed purge; raise ``PurgeRefused`` (nothing deleted) otherwise.

    ``throwaway=True`` deletes the profile and its data with no preview digest,
    only for a bot created within ``THROWAWAY_MAX_AGE_HOURS``; an older bot
    raises ``NotThrowaway`` and nothing is deleted.
    """
    slug = normalize_slug(slug)
    if throwaway:
        if not delete_profile:
            raise ValueError("a throwaway purge always deletes the profile")
        manifest_digest = None
    elif not manifest_digest or not _DIGEST.match(manifest_digest):
        raise PurgeStale("A manifest_digest from a fresh purge preview is required", code="preview_required")
    if engine is None or engine.dialect.name != "postgresql":
        raise PurgeUnavailable("PostgreSQL is unavailable")
    try:
        # Discover tables first, on its own connection: any query in the purge
        # transaction would fix its REPEATABLE READ snapshot before the locks.
        with engine.connect() as probe:
            tables = set(inspect(probe).get_table_names())
            if throwaway and _is_older_than_throwaway(probe, slug):
                # Refuse early; rechecked under the purge locks.
                raise NotThrowaway(f"{slug} is older than {THROWAWAY_MAX_AGE_HOURS}h, so it is not a "
                                   "throwaway; use the previewed purge")
            from .bot_reference_sweep import clear_redis_streams, recent_run_ids
            run_ids = recent_run_ids(probe, slug) if "turn_logs" in tables else []
        with engine.connect() as raw:
            _acquire_admission_fence(raw, slug)
            try:
                current, deleted, blobs = _purge_in_snapshot(raw, slug, manifest_digest, delete_profile, tables)
            finally:
                _release_admission_fence(raw, slug)
    except PurgeRefused:
        raise
    except IntegrityError as exc:
        # Never echo SQL/parameters; the transaction is already rolled back.
        raise PurgeRefused("Purge blocked by dependent records owned by another bot", code="dependent") from exc
    except DBAPIError as exc:
        if getattr(exc.orig, "pgcode", None) in {"55P03", "40001", "40P01"}:
            raise PurgeLocked("Another change to this bot is in progress; preview again", code="busy") from exc
        raise PurgeUnavailable("PostgreSQL is unavailable") from exc
    except SQLAlchemyError as exc:
        raise PurgeUnavailable("PostgreSQL is unavailable") from exc

    from .service.tool_call_store import delete_unreferenced_blobs
    deleted["tool_result_files"] = delete_unreferenced_blobs(engine, blobs)
    evict_partition_caches(slug)
    dropped = drop_empty_partitions(engine, slug)
    cleared = clear_redis_streams(slug, run_ids=run_ids)
    if cleared:
        deleted["redis:streams"] = cleared
    return {
        "slug": slug,
        "action": current["scope"],
        "manifest_digest": current["manifest_digest"],
        "throwaway": throwaway,
        "profile_deleted": bool(delete_profile),
        "deleted_rows": deleted,
        "dropped_partitions": dropped,
        "retained": [
            {k: e.get(k) for k in ("key", "store", "count", "reason")}
            for e in current["inventory"] if e["disposition"] != "deleted"
            # A throwaway sweep removed every local row naming the bot.
            and not (throwaway and e["store"] == "local_postgresql")
        ],
    }
