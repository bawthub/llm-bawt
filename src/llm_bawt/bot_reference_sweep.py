"""Remove every row that names a deleted bot, found from the live schema (TASK-3401).

The previewed purge keeps operational and audit records on purpose. A throwaway
test bot must leave nothing behind, so its delete also runs this sweep: every
base table (partitions are reached through their parent) with a column that
holds a bot identity loses the rows naming the slug. Columns are discovered
from ``information_schema`` on every call, so a new bot-keyed table is covered
without editing a list here, as long as its column follows the naming below.

``classify_column`` is the single rule. A column whose name looks like it could
hold a bot identity but isn't one is listed in ``NOT_BOT_REFERENCES``; the
schema test fails on any unclassified look-alike so the rule can't go stale.
"""
from __future__ import annotations

import re
from contextlib import closing

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from .redis_clients import app_redis

# Columns that hold a bot slug directly.
BOT_COLUMNS = frozenset({
    "bot_id", "bot_slug", "sender_bot_id", "target_bot_id", "selected_bot_id", "caller_bot_id",
    "approver_bot_id", "owner_bot_id", "creator_bot_id", "task_owner_bot_id",
    "revised_by_bot_id",
})
# Secondary references on rows another bot owns (a schedule created by, or
# linked to a task owned by, the bot but run for someone else; an item it only
# revised): the column is set to NULL instead of deleting the row. A NOT NULL
# one refuses the delete.
DETACH_COLUMNS = frozenset({"task_owner_bot_id", "creator_bot_id", "revised_by_bot_id"})
# Columns swept only for part of their rows, with that rule.
PARTIAL_COLUMNS = {
    # History of another bot's item belongs to that item, so it stays.
    "playground_versions.author_bot_id":
        '"author_bot_id" = :slug AND NOT EXISTS (SELECT 1 FROM playground_artifacts a'
        " WHERE a.id = playground_versions.artifact_id AND a.sender_bot_id <> :slug)",
}
# Columns that hold a bot slug only when a sibling type column says so.
TYPED_COLUMNS = {
    # column: (type column, values meaning "bot")
    "entity_id": ("entity_type", ("BOT", "bot")),
    "actor_id": (("actor_type", "actor_kind"), ("bot", "BOT", "agent")),
    "scope_id": ("scope_type", ("bot",)),
}
# Look-alike names that never hold a bot identity (or are handled elsewhere).
NOT_BOT_REFERENCES = frozenset({
    # Bot definition, tags and aliases are deleted (or refused) by the purge itself.
    "bot_profiles.slug", "bot_tag_catalog.slug", "bot_profile_tags.tag_slug",
    "bot_slug_aliases.old_slug", "bot_renames.old_slug", "bot_renames.new_slug",
    "bot_renames.bawthub_slug",
    # Other identities and opaque ids/types.
    "mcp_servers.slug", "mcp_server_grants.server_slug", "ops_operations.slug", "ops_helper_pcs.slug",
    "ops_catalog_proposals.operation_slug", "ops_operation_revisions.operation_slug",
    "ops_jobs.operation_slug", "remote_installs.connection_slug", "ops_operations.target_host",
    "bot_profiles.bot_type", "bot_profiles.agent_backend", "bot_profiles.agent_backend_config",
    "turn_logs.agent_backend", "ops_jobs.caller_backend",
    # A JSON candidate list on a schedule that belongs to another bot.
    "prompt_schedules.candidate_bot_ids",
    # The media GC deletes the picture, file included, once the bot's messages are gone.
    "media_assets.private_bot_id",
    # What the user made in Studio from a private bot's picture is the user's and stays private.
    "media_generations.private_bot_id",
})
LOOKALIKE = re.compile(r"(^|_)(bot|bots|slug)(_|$)")


def classify_column(table: str, column: str, table_columns: set[str]):
    """``(column, predicate)`` when this column can name a bot, else ``None``."""
    if f"{table}.{column}" in NOT_BOT_REFERENCES:
        return None
    if f"{table}.{column}" in PARTIAL_COLUMNS:
        return PARTIAL_COLUMNS[f"{table}.{column}"]
    if column in BOT_COLUMNS:
        return f'"{column}" = :slug'
    if column in TYPED_COLUMNS:
        type_cols, values = TYPED_COLUMNS[column]
        type_cols = (type_cols,) if isinstance(type_cols, str) else type_cols
        present = [c for c in type_cols if c in table_columns]
        if not present:
            return None
        vals = ", ".join(f"'{v}'" for v in values)
        return f'"{column}" = :slug AND CAST("{present[0]}" AS TEXT) IN ({vals})'
    return None


def unclassified_lookalikes(columns: dict[str, set[str]]) -> list[str]:
    """Columns named like a bot reference that the rule neither sweeps nor excludes."""
    out = []
    for table, cols in columns.items():
        for col in cols:
            if not LOOKALIKE.search(col) or f"{table}.{col}" in NOT_BOT_REFERENCES:
                continue
            if classify_column(table, col, cols) is None:
                out.append(f"{table}.{col}")
    return sorted(out)


def schema_columns(conn) -> dict[str, set[str]]:
    """Base tables of the current schema (no partitions) and their text-like columns."""
    rows = conn.execute(text("""
        SELECT c.table_name, c.column_name
        FROM information_schema.columns c
        JOIN pg_class k ON k.relname = c.table_name
        JOIN pg_namespace n ON n.oid = k.relnamespace AND n.nspname = c.table_schema
        WHERE c.table_schema = current_schema() AND k.relkind IN ('r','p') AND NOT k.relispartition
    """)).all()
    out: dict[str, set[str]] = {}
    for table, column in rows:
        out.setdefault(table, set()).add(column)
    return out


def reference_targets(conn) -> list[tuple[str, str, str]]:
    """``(table, column, predicate)`` for every column that can name a bot."""
    targets = []
    for table, cols in sorted(schema_columns(conn).items()):
        for col in sorted(cols):
            predicate = classify_column(table, col, cols)
            if predicate:
                targets.append((table, col, predicate))
    return targets


def count_references(conn, slug: str) -> dict[str, int]:
    """Rows still naming ``slug``, by ``table.column`` (nonzero only)."""
    found = {}
    for table, col, predicate in reference_targets(conn):
        n = conn.execute(text(f'SELECT count(*) FROM "{table}" WHERE {predicate}'), {"slug": slug}).scalar_one()
        if n:
            found[f"{table}.{col}"] = int(n)
    return found


class SweepIncomplete(RuntimeError):
    """Rows naming the bot could not be removed (a foreign key held them)."""


def sweep_bot_references(conn, slug: str) -> dict[str, int]:
    """Delete every row naming ``slug`` on the caller's transaction.

    Foreign keys between swept tables decide the order: each DELETE runs in a
    savepoint, one blocked by a child row is retried after the others, and
    rows that still can't go raise ``SweepIncomplete`` so the caller rolls the
    whole delete back.
    """
    if "playground_artifacts" in schema_columns(conn):
        # What its items hold names the item, not the bot (TASK-4926).
        from .playground.store import PlaygroundStore
        PlaygroundStore.retire_sent_by(conn, slug)
    pending = reference_targets(conn)
    deleted: dict[str, int] = {}
    while pending:
        blocked = []
        for table, col, predicate in pending:
            sp = conn.begin_nested()
            try:
                if col in DETACH_COLUMNS:
                    # The row belongs to someone else; only forget the bot.
                    sql = f'UPDATE "{table}" SET "{col}" = NULL WHERE {predicate}'
                else:
                    sql = f'DELETE FROM "{table}" WHERE {predicate}'
                n = conn.execute(text(sql), {"slug": slug}).rowcount
                sp.commit()
            except IntegrityError:
                sp.rollback()
                blocked.append((table, col, predicate))
                continue
            if n:
                key = f"{table}.{col}"
                deleted[key] = deleted.get(key, 0) + n
        if len(blocked) == len(pending):
            raise SweepIncomplete("Rows naming the bot are held by foreign keys: "
                                  + ", ".join(f"{t}.{c}" for t, c, _ in blocked))
        pending = blocked
    return deleted


def recent_run_ids(conn, slug: str) -> list[str]:
    """The bot's bridge runs whose streams (``agent:run:<id>``) may still exist:
    they are kept seven days at most."""
    return list(conn.execute(text(
        "SELECT agent_request_id FROM turn_logs WHERE bot_id=:s AND agent_request_id IS NOT NULL "
        "AND created_at >= now() - interval '8 days'"), {"s": slug}).scalars())


def clear_redis_streams(slug: str, config=None, run_ids=()) -> int:
    """Delete the bot's per-user event streams (``events:<slug>:<user>``) and
    these run streams. Best effort."""
    try:
        from agent_bridge.publisher import RUN_STREAM_PREFIX, UNIFIED_EVENTS_PREFIX

        client = app_redis(config)
        if client is None:
            return 0
        with closing(client):
            literal = re.sub(r"([*?\[\]\\])", r"\\\1", slug)
            keys = list(client.scan_iter(match=f"{UNIFIED_EVENTS_PREFIX}{literal}:*", count=500))
            keys += [f"{RUN_STREAM_PREFIX}{rid}" for rid in run_ids]
            return sum(int(client.delete(*keys[i:i + 500])) for i in range(0, len(keys), 500))
    except Exception:  # noqa: BLE001 - the database delete is already committed
        return 0
