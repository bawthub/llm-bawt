"""A rename reaches every place the real schema can name a bot (TASK-4564).

One row naming the bot goes into every such table of a disposable full-store
database. After the move nothing anywhere may hold the old ID but its history.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.full_store_fixture import full_store_db  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

OLD, NEW = "old-front-desk", "new-front-desk"
OLD_STORAGE, NEW_STORAGE = "oldfrontdesk", "newfrontdesk"
#: The record of the rename itself, and the name an idle turn's thread had.
HISTORY = {("bot_renames", "old_slug"), ("bot_renames", "requested_by"),
           ("bot_slug_aliases", "old_slug"), ("bot_slug_aliases", "renamed_from"),
           ("bot_profile_changes", "changes")}
#: What makes a filled row count as finished, waiting or free, so the bot is idle.
IDLE = {("turn_logs", "status"): "completed", ("turn_logs", "ended_at"): "now",
        ("inter_bot_deliveries", "status"): "QUEUED",
        ("prompt_occurrences", "status"): "done", ("job_runs", "status"): "SUCCESS",
        ("system_gates", "status"): "released"}
#: Columns that can hold a bot's name.
KINDS = {"text", "character varying", "json", "jsonb"}


def _columns(conn) -> dict[str, list]:
    tables: dict[str, list] = {}
    for row in conn.execute(text("""
        SELECT c.table_name, c.column_name, c.data_type, c.udt_name, c.is_nullable = 'NO' AS required,
               c.column_default IS NOT NULL OR c.is_identity = 'YES' AS filled
        FROM information_schema.columns c JOIN information_schema.tables t USING (table_schema, table_name)
        JOIN pg_class k ON k.relname = c.table_name AND k.relnamespace = 'public'::regnamespace
        WHERE c.table_schema = 'public' AND t.table_type = 'BASE TABLE' AND NOT k.relispartition
          AND c.is_generated = 'NEVER'
        ORDER BY c.ordinal_position""")):
        tables.setdefault(row.table_name, []).append(row)
    return tables


def _sample(conn, column) -> str:
    kind = column.data_type
    if kind == "USER-DEFINED":
        labels = conn.execute(text("SELECT enumlabel FROM pg_enum e JOIN pg_type t ON t.oid = e.enumtypid "
                                   "WHERE t.typname = :t ORDER BY enumsortorder"), {"t": column.udt_name}).scalars().all()
        label = next((label for label in labels if label.lower() == "bot"), labels[0] if labels else None)
        return f"'{label}'" if label else "NULL"
    if kind in ("json", "jsonb"):
        return "'{}'"
    if kind == "ARRAY":
        return "'{}'"
    if kind == "uuid":
        return "gen_random_uuid()"
    if kind == "boolean":
        return "false"
    if kind.startswith("timestamp") or kind == "date":
        return "now()"
    if kind == "bytea":
        return "''"
    if kind in ("text", "character varying", "character"):
        return "'bot'" if column.column_name.endswith(("_type", "_kind")) else "'x'"
    return "1"


def _insert(conn, tables, table, given: dict[str, str]) -> None:
    values = {name: f"'{value}'" for name, value in given.items()}
    for column in tables[table]:
        name = column.column_name
        if name not in values and (name.endswith(("_type", "_kind")) or (column.required and not column.filled)):
            values[name] = _sample(conn, column)
    columns = ", ".join(f'"{name}"' for name in values)
    conn.execute(text(f'INSERT INTO "{table}" ({columns}) VALUES ({", ".join(values.values())})'))


def _fill(conn, tables, targets) -> set[str]:
    """One row in every table that can name the bot, naming it everywhere it can."""
    named: dict[str, dict[str, str]] = {}
    for table, column, _predicate, value in targets:
        named.setdefault(table, {})[column] = {
            ":new_storage": OLD_STORAGE, ":new_actor": f"bot:{OLD}"}.get(value, OLD)
    for name in ("bot_profiles", "bot_slug_aliases", "bot_renames"):
        named.pop(name, None)
    for table, bots in named.items():
        for (name,) in conn.execute(text(
                "SELECT conname FROM pg_constraint WHERE conrelid = CAST(:t AS regclass) AND "
                "(contype = 'c' OR (contype = 'f' AND confrelid <> 'bot_profiles'::regclass))"),
                {"t": table}).all():
            conn.execute(text(f'ALTER TABLE "{table}" DROP CONSTRAINT "{name}"'))
        _insert(conn, tables, table, bots | {name: value for (of, name), value in IDLE.items() if of == table})
    return set(named)


def _still_named(conn, tables, *names) -> set[tuple[str, str]]:
    found = set()
    for table, columns in tables.items():
        for column in columns:
            if column.data_type in KINDS and conn.execute(text(
                    f'SELECT EXISTS (SELECT 1 FROM "{table}" WHERE CAST("{column.column_name}" AS text) ~ :names)'),
                    {"names": r"(^|\W)(" + "|".join(names) + r")($|\W)"}).scalar_one():
                found.add((table, column.column_name))
    return found


def test_every_place_that_can_name_a_bot_follows_the_rename(full_store_db):  # noqa: F811
    from llm_bawt.memory.postgresql import ensure_bot_partitions
    from llm_bawt.renaming import bot_renames, renamed_bots
    from llm_bawt.schema_bootstrap import bootstrap_full_store

    config, engine = full_store_db
    bootstrap_full_store(config, engine)
    with engine.begin() as conn:
        ensure_bot_partitions(conn, OLD)
        tables = _columns(conn)
        _insert(conn, tables, "bot_profiles", {"slug": OLD, "name": "New Front Desk", "bot_type": "chat"})
        conn.execute(text("SET LOCAL session_replication_role = replica"))  # rows need not refer to anything
        filled = _fill(conn, tables, bot_renames.rename_targets(conn))
        conn.execute(text("UPDATE inter_bot_deliveries SET payload_json = jsonb_build_object('bot_id', CAST(:s AS text))"),
                     {"s": OLD})
        conn.execute(text("UPDATE prompt_schedules SET candidate_bot_ids = json_build_array('other', CAST(:s AS text))"),
                     {"s": OLD})
        conn.execute(text("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at) "
                          "VALUES ('global', '*', 'default_bot', :v, now())"), {"v": f'"{OLD}"'})
    assert {"messages", "forgotten_messages", "sessions", "turn_logs", "working_memory_items", "prompt_schedules",
            "runtime_settings", "entity_profile_attributes", "media_assets", "playground_versions"} <= filled
    with engine.connect() as conn:
        before = _still_named(conn, tables, OLD, OLD_STORAGE)
        counts = {table: conn.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one() for table in filled}
    assert {table for table, _ in before} >= filled

    with engine.begin() as conn:
        bot_renames.stage(conn, slug=OLD, old_name="Old Front Desk", new_name="New Front Desk", requested_by=f"bot:{OLD}")
    with engine.connect() as conn:
        rename, = bot_renames.unfinished(conn)
    bot_renames.move(engine, rename)

    with engine.connect() as conn:
        assert _still_named(conn, tables, OLD, OLD_STORAGE) == HISTORY
        assert before - _still_named(conn, tables, NEW, NEW_STORAGE) == set()
        after = {table: conn.execute(text(f'SELECT count(*) FROM "{table}"')).scalar_one() for table in filled}
        after["bot_profile_changes"] -= 1  # the note about this rename
        assert after == counts
        assert conn.execute(text("SELECT candidate_bot_ids FROM prompt_schedules")).scalar_one() == ["other", NEW]
    renamed_bots.load(engine)
    try:
        assert renamed_bots.current(OLD) == NEW
        assert renamed_bots.current("other") == "other"
    finally:
        renamed_bots._renamed = {}
