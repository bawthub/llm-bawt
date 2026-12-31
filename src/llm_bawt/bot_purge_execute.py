"""Guarded execution of an exact, fresh bot purge preview (TASK-2045).

The caller confirms the ``manifest_digest`` of a ``purge-preview`` for the same
slug and action. Inside one PostgreSQL REPEATABLE READ transaction this module
recomputes the preview, refuses a changed digest, refuses protected or active
bots, then deletes exactly the rows the recomputed preview selected (plus the
profile and its tag rows for the combined action) and commits once. Any refusal
or database error rolls everything back: there is never a partial profile delete.

Nothing here locks a shared table, because a purge takes seconds and that would
stall every bot (TASK-4185). The bot's own advisory locks, taken before the
snapshot, fence its turn and delivery admission, creation and tag writes; its
profile and schedule rows are locked by row. A row changed after the snapshot
fails the purge with a serialization error, which is retried from the start.
Limits, stated rather than hidden: a row a writer inserts after the snapshot is
not seen by the DELETE and survives; for a deleted profile it becomes orphan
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
from .bot_purge_inventory import DELETED, REQUIRED
from .bot_purge_preview import collect_preview, normalize_slug
from .utils.bot_partition import lock_bot_storage, sanitize_table_name

_DIGEST = re.compile(r"^[a-f0-9]{64}$")
LOCK_TIMEOUT = "3s"
FENCE_WAIT_SECONDS = 3.0
_FENCE_POLL_SECONDS = 0.05
SNAPSHOT_ATTEMPTS = 3
# Dropping a partition locks the shared ``messages`` table, and every bot queues
# behind that wait. So wait briefly, let them through, and try again.
DROP_LOCK_TIMEOUT = "150ms"
DROP_ATTEMPTS = 10
_DROP_RETRY_SECONDS = 0.3
# Another transaction changed a row this purge selected, or the two deadlocked.
_RETRYABLE = frozenset({"40001", "40P01"})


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


def delete_scoped_rows(conn, slug: str, tables: set[str]) -> dict[str, int]:
    """Delete everything ``bot_purge_inventory.DELETED`` selects, on the caller's transaction.

    ``PromptPurgeGuard.guard`` must already have run on this connection.
    Partition rows are deleted, never the partition dropped (TASK-571). Messages
    hold a non-cascading session FK: a foreign reference rolls back the whole
    purge rather than erase another bot's rows.
    """
    params = {"slug": slug, "storage": sanitize_table_name(slug)}
    return {spec.key: conn.execute(text(f"DELETE FROM {spec.table} WHERE {spec.predicate}"), params).rowcount
            for spec in DELETED if spec.present(tables)}


def drop_empty_partitions(engine, slug: str) -> list[str]:
    """Drop a profile-less bot's message partitions once they are empty (TASK-3307).

    Runs after the purge commits, in its own short transaction: a live bot (a
    profile exists, or any row is left) keeps its partitions, and a lock that
    can't be had in ``DROP_ATTEMPTS`` short tries leaves them in place for the
    next purge. Returns the dropped table names.

    Partitions are named by the sanitized storage ID, which other slugs can
    share (``a-b`` and ``ab``). Under the storage lock bot creation takes, any
    profile or reserved alias with this storage ID keeps them; each partition
    is locked exclusively before its emptiness check, so no write can land
    between the check and the DROP (TASK-3327).
    """
    for attempt in range(1, DROP_ATTEMPTS + 1):
        try:
            dropped = _drop_empty_partitions_once(engine, slug)
            break
        except SQLAlchemyError as exc:
            busy = getattr(getattr(exc, "orig", None), "pgcode", None) in _RETRYABLE | {"55P03"}
            if not busy or attempt == DROP_ATTEMPTS:
                return []
            time.sleep(_DROP_RETRY_SECONDS)
    if dropped:
        evict_partition_caches(slug)
    return dropped


def _drop_empty_partitions_once(engine, slug: str) -> list[str]:
    from . import bot_slug_aliases
    from .memory.postgresql import partition_name

    storage = sanitize_table_name(slug)
    with engine.begin() as conn:
        conn.execute(text(f"SET LOCAL lock_timeout = '{DROP_LOCK_TIMEOUT}'"))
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
    return present


def evict_partition_caches(slug: str) -> None:
    """Drop cached partition Table objects so a later write re-resolves them."""
    storage = sanitize_table_name(slug)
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
                and entry["key"] in REQUIRED:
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


def _fence_keys(slug: str) -> list[tuple[str, dict[str, str]]]:
    """Advisory lock arguments that stop every writer admitting work for this bot.

    The same keys as ``turn_admission.lock_target`` (turns, deliveries),
    ``lock_bot_storage`` (creation) and ``bot_tags.catalog.lock_bot`` (tags and
    profile saves).
    """
    return [("hashtext(:key)", {"key": slug}),
            ("hashtext('bot-storage'), hashtext(:key)", {"key": sanitize_table_name(slug)}),
            ("hashtext('bot-tags'), hashtext(:key)", {"key": slug})]


def _acquire_fences(raw, slug: str) -> None:
    """Hold the bot's own locks for the whole purge.

    They are taken at session level *before* the REPEATABLE READ transaction
    begins: a lock acquired by a statement inside that transaction would fix the
    snapshot before the wait, hiding a turn admitted while we waited.
    Non-blocking polls keep the session's lock_timeout untouched and can't
    deadlock with a writer that takes the same locks in another order.
    """
    raw.execution_options(isolation_level="AUTOCOMMIT")
    deadline = time.monotonic() + FENCE_WAIT_SECONDS
    for args, params in _fence_keys(slug):
        while True:
            with raw.begin():
                got = raw.execute(text(f"SELECT pg_try_advisory_lock({args})"), params).scalar_one()
            if got:
                break
            if time.monotonic() >= deadline:
                raise PurgeLocked(f"{slug} is being changed or is starting or finishing a turn; "
                                  "try again in a moment", code="busy")
            time.sleep(_FENCE_POLL_SECONDS)


def _release_fences(raw) -> None:
    """Release the session locks; a connection that can't is discarded, which also frees them."""
    try:
        raw.execution_options(isolation_level="AUTOCOMMIT")
        with raw.begin():
            raw.execute(text("SELECT pg_advisory_unlock_all()"))
    except Exception:  # noqa: BLE001 — never return a pooled connection that may still hold one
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
                       tables: set[str]) -> tuple[dict[str, Any], dict[str, int], list[str], list[str]]:
    """The confirmed purge in one REPEATABLE READ transaction (the bot's fences already held).

    ``manifest_digest=None`` is the throwaway delete (TASK-3321): no preview
    round trip, allowed only for a profile created within
    ``THROWAWAY_MAX_AGE_HOURS``, checked in the same snapshot.
    """
    from .prompts.purge import PromptPurgeGuard

    conn = raw.execution_options(isolation_level="REPEATABLE READ")
    with conn.begin():
        conn.execute(text(f"SET LOCAL lock_timeout = '{LOCK_TIMEOUT}'"))
        # Only this bot's row: a save committed after the snapshot is a retry.
        conn.execute(text("SELECT 1 FROM bot_profiles WHERE slug=:s FOR UPDATE"), {"s": slug})
        prompt_purge = PromptPurgeGuard(conn, tables)
        try:
            prompt_purge.guard({slug})
        except ValueError as exc:
            raise PurgeLocked(str(exc), code="active") from exc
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
        if "bot_workspaces" in prompt_purge.tables:
            from .agent_backends.workspace_files import retire
            retire(conn, slug)
        deleted = delete_scoped_rows(conn, slug, prompt_purge.tables)
        freed: list[str] = []
        if delete_profile:
            from .renaming import bot_renames
            freed = bot_renames.forget(conn, slug)
            if "bot_portraits" in prompt_purge.tables:  # would cascade; counted for the receipt
                deleted["bot_portraits"] = conn.execute(
                    text("DELETE FROM bot_portraits WHERE bot_id=:s"), {"s": slug}).rowcount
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
    return current, deleted, blobs, freed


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
        # transaction would fix its REPEATABLE READ snapshot before the fences.
        with engine.connect() as probe:
            tables = set(inspect(probe).get_table_names())
            if throwaway and _is_older_than_throwaway(probe, slug):
                # Refuse early; rechecked under the purge locks.
                raise NotThrowaway(f"{slug} is older than {THROWAWAY_MAX_AGE_HOURS}h, so it is not a "
                                   "throwaway; use the previewed purge")
            from .bot_reference_sweep import clear_redis_streams, recent_run_ids
            run_ids = recent_run_ids(probe, slug) if "turn_logs" in tables else []
        with engine.connect() as raw:
            try:
                _acquire_fences(raw, slug)
                for attempt in range(1, SNAPSHOT_ATTEMPTS + 1):
                    try:
                        current, deleted, blobs, freed = _purge_in_snapshot(
                            raw, slug, manifest_digest, delete_profile, tables)
                        break
                    except DBAPIError as exc:
                        if attempt == SNAPSHOT_ATTEMPTS or getattr(exc.orig, "pgcode", None) not in _RETRYABLE:
                            raise
            finally:
                _release_fences(raw)
    except PurgeRefused:
        raise
    except IntegrityError as exc:
        # Never echo SQL/parameters; the transaction is already rolled back.
        raise PurgeRefused("Purge blocked by dependent records owned by another bot", code="dependent") from exc
    except DBAPIError as exc:
        if getattr(exc.orig, "pgcode", None) in _RETRYABLE | {"55P03"}:
            raise PurgeLocked("Another change to this bot is in progress; preview again", code="busy") from exc
        raise PurgeUnavailable("PostgreSQL is unavailable") from exc
    except SQLAlchemyError as exc:
        raise PurgeUnavailable("PostgreSQL is unavailable") from exc

    from .sessions.tool_call_store import delete_unreferenced_blobs
    deleted["tool_result_files"] = delete_unreferenced_blobs(engine, blobs)
    evict_partition_caches(slug)
    dropped = [name for old in (slug, *freed) for name in drop_empty_partitions(engine, old)]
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
