"""A newly created bot can be read empty and written to (private PostgreSQL)."""
from __future__ import annotations

import asyncio
import time
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from llm_bawt.mcp_server.client import MemoryClient
from llm_bawt.memory.postgresql import MESSAGES_PARENT, PARENT_TABLES, PostgreSQLMemoryBackend, partition_name
from llm_bawt.runtime_settings import BotProfileStore
from llm_bawt.service.routes import settings as settings_routes
from llm_bawt.service.routes.history_timeline_store import timeline_rows
from llm_bawt.utils.db import get_shared_engine
from tests.pg_isolation import require_test_db_config

pytestmark = pytest.mark.integration


@pytest.fixture
def new_bot(private_app_pg):
    config = require_test_db_config()
    PostgreSQLMemoryBackend.provision_shared_schema(get_shared_engine(config), 1024)
    engine = get_shared_engine(config)
    bot = f"newbot{uuid.uuid4().hex[:12]}"
    BotProfileStore(config).upsert({"slug": bot, "name": "Fresh bot"})
    try:
        yield SimpleNamespace(config=config, engine=engine, bot=bot,
                              table=partition_name(MESSAGES_PARENT, bot))
    finally:
        with engine.begin() as conn:
            for parent in PARENT_TABLES:
                conn.execute(text(f"DROP TABLE IF EXISTS {partition_name(parent, bot)}"))
            conn.execute(text("DELETE FROM bot_profiles WHERE slug=:bot"), {"bot": bot})


def _attachments(rig, message_ids):
    """The history page's own read: a client whose reads never create tables."""
    manager = MemoryClient(rig.config, rig.bot).get_short_term_manager()
    return manager._backend.get_attachments_for_message_ids(message_ids)


def _timeline(rig):
    now = time.time()
    return timeline_rows(rig.engine, rig.table, rig.bot, "owner", None, "UTC",
                         now - 86400, now, recent=True)


def test_profile_row_alone_leaves_history_reads_failing(new_bot):
    """The reported failure: a profile with no partition breaks direct reads.

    The timeline has its own missing-partition guard and answers empty; other
    history reads address the partition directly and still fail.
    """
    with new_bot.engine.connect() as conn:
        assert conn.execute(text("SELECT to_regclass(:p)"), {"p": new_bot.table}).scalar() is None
    with pytest.raises(ProgrammingError, match="does not exist"):
        _attachments(new_bot, ["m1"])
    assert _timeline(new_bot) is not None


def test_created_bot_reads_empty_then_accepts_first_write(new_bot):
    asyncio.run(settings_routes._provision_bot_storage(SimpleNamespace(config=new_bot.config), new_bot.bot))

    assert _timeline(new_bot) is not None
    assert _attachments(new_bot, ["m1"]) == {"m1": []}
    with new_bot.engine.connect() as conn:
        assert conn.execute(text(f"SELECT count(*) FROM {new_bot.table}")).scalar() == 0
        sessions = conn.execute(text("SELECT count(*) FROM sessions WHERE bot_id=:b"),
                                {"b": new_bot.bot}).scalar()
        assert sessions == 0

    with new_bot.engine.begin() as conn:
        conn.execute(text("INSERT INTO messages (bot_id, id, role, content, timestamp) "
                          "VALUES (:b, :id, 'user', 'hello', :ts)"),
                     {"b": new_bot.bot, "id": str(uuid.uuid4()), "ts": time.time()})
    with new_bot.engine.connect() as conn:
        assert conn.execute(text(f"SELECT content FROM {new_bot.table}")).scalar() == "hello"


def test_provisioning_is_idempotent(new_bot):
    service = SimpleNamespace(config=new_bot.config)
    asyncio.run(settings_routes._provision_bot_storage(service, new_bot.bot))
    asyncio.run(settings_routes._provision_bot_storage(service, new_bot.bot))
    with new_bot.engine.connect() as conn:
        for parent in PARENT_TABLES:
            assert conn.execute(text("SELECT to_regclass(:p)"),
                                {"p": partition_name(parent, new_bot.bot)}).scalar()


def test_new_bot_first_write_succeeds_while_a_backup_and_other_bots_hold_the_parents(new_bot):
    """TASK-3769: pg_dump holds ACCESS SHARE and live turns ROW EXCLUSIVE on the parents."""
    with new_bot.engine.connect() as dump:
        for parent in PARENT_TABLES:
            dump.execute(text(f"LOCK TABLE {parent} IN ACCESS SHARE MODE"))
            dump.execute(text(f"LOCK TABLE {parent} IN ROW EXCLUSIVE MODE"))
        PostgreSQLMemoryBackend(new_bot.config, bot_id=new_bot.bot)
        with new_bot.engine.begin() as conn:
            conn.execute(text(f"INSERT INTO {new_bot.table} (id, role, content, timestamp) "
                              "VALUES ('m1', 'user', 'hello', 1)"))
        dump.rollback()
    with new_bot.engine.connect() as conn:
        assert conn.execute(text("SELECT content FROM messages WHERE bot_id=:b"),
                            {"b": new_bot.bot}).scalar() == "hello"


def test_new_partition_matches_one_created_by_partition_of(new_bot):
    """TASK-3769: attaching a standalone table loses no index, trigger, key or default."""
    reference_bot = f"ref{uuid.uuid4().hex[:12]}"
    PostgreSQLMemoryBackend(new_bot.config, bot_id=new_bot.bot)

    def shape(conn, parent, bot):
        table = partition_name(parent, bot)

        def rows(sql):
            return sorted(str(tuple(row)).replace(bot, "BOT")
                          for row in conn.execute(text(sql), {"t": table}))

        return {
            "columns": rows("SELECT a.attnum, a.attname, format_type(a.atttypid, a.atttypmod), a.attnotnull,"
                            " a.attstorage::text, pg_get_expr(d.adbin, d.adrelid) FROM pg_attribute a"
                            " LEFT JOIN pg_attrdef d ON d.adrelid = a.attrelid AND d.adnum = a.attnum"
                            " WHERE a.attrelid = to_regclass(:t) AND a.attnum > 0 AND NOT a.attisdropped"),
            "indexes": rows("SELECT pg_get_indexdef(x.indexrelid), x.indisvalid, i.inhparent::regclass::text"
                            " FROM pg_index x LEFT JOIN pg_inherits i ON i.inhrelid = x.indexrelid"
                            " WHERE x.indrelid = to_regclass(:t)"),
            "constraints": rows("SELECT conname, pg_get_constraintdef(oid), conparentid, coninhcount, conislocal"
                                " FROM pg_constraint WHERE conrelid = to_regclass(:t)"),
            "triggers": rows("SELECT tgname, tgparentid FROM pg_trigger"
                             " WHERE tgrelid = to_regclass(:t) AND NOT tgisinternal"),
            "bound": rows("SELECT pg_get_expr(relpartbound, oid) FROM pg_class WHERE oid = to_regclass(:t)"),
        }

    with new_bot.engine.connect() as conn:  # rolled back: the reference never persists
        for parent in PARENT_TABLES:
            reference = partition_name(parent, reference_bot)
            conn.execute(text(f"CREATE TABLE {reference} PARTITION OF {parent} FOR VALUES IN ('{reference_bot}')"))
            conn.execute(text(f"ALTER TABLE {reference} ALTER COLUMN bot_id SET DEFAULT '{reference_bot}'"))
            assert shape(conn, parent, new_bot.bot) == shape(conn, parent, reference_bot)
        conn.rollback()


def test_repeat_shared_bootstrap_takes_no_table_locks(new_bot):
    """TASK-3320: a restart on a set-up DB runs no ALTER or CREATE INDEX.

    Even no-op ``ADD COLUMN IF NOT EXISTS`` / ``CREATE INDEX IF NOT EXISTS``
    lock the live table and deadlocked running turns after app restarts.
    """
    from sqlalchemy import event

    statements: list[str] = []

    # After execution: the guard rewrites a no-op DDL to SELECT 1 first.
    def capture(_conn, _cursor, statement, *_args):
        statements.append(" ".join(statement.split()).upper())

    PostgreSQLMemoryBackend._schema_guard.reset_for_tests(new_bot.engine)
    event.listen(new_bot.engine, "after_cursor_execute", capture)
    try:
        PostgreSQLMemoryBackend.provision_shared_schema(new_bot.engine, 1024)
    finally:
        event.remove(new_bot.engine, "after_cursor_execute", capture)
    locking = [s for s in statements if s.startswith(("ALTER TABLE", "CREATE INDEX"))]
    assert statements, "the bootstrap ran"
    assert locking == []


def test_existing_check_constraint_is_not_replaced(new_bot):
    """TASK-3320: an equivalent CHECK (as PostgreSQL rewrote it) gets no DDL; a changed one does."""
    from llm_bawt.utils.schema import ensure_check_constraint

    table = f"chkprobe_{uuid.uuid4().hex[:10]}"
    with new_bot.engine.begin() as conn:
        conn.execute(text(
            f"CREATE TABLE {table} (status VARCHAR(24) CONSTRAINT {table}_status_check"
            " CHECK (status IN ('QUEUED','DELIVERED')))"
        ))
    try:
        with new_bot.engine.begin() as conn:
            assert not ensure_check_constraint(conn, table, f"{table}_status_check", "status IN ('DELIVERED','QUEUED')")
            assert ensure_check_constraint(conn, table, f"{table}_status_check", "status IN ('QUEUED','DELIVERED','FAILED')")
            assert not ensure_check_constraint(conn, table, f"{table}_status_check", "status IN ('QUEUED','DELIVERED','FAILED')")
    finally:
        with new_bot.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {table}"))


def test_repeat_delivery_bootstrap_takes_no_table_locks(new_bot):
    """TASK-3320: a second delivery bootstrap (catalog already current) runs no locking DDL."""
    from sqlalchemy import event

    from llm_bawt.inter_bot_delivery_schema import bootstrap_delivery_schema

    with new_bot.engine.begin() as conn:
        bootstrap_delivery_schema(conn)
    statements: list[str] = []

    def capture(_conn, _cursor, statement, *_args):
        statements.append(" ".join(statement.split()).upper())

    from llm_bawt.utils.schema import SchemaBootstrapGuard

    event.listen(new_bot.engine, "after_cursor_execute", capture)
    try:
        SchemaBootstrapGuard().run(new_bot.engine, "delivery-repeat", bootstrap_delivery_schema)
    finally:
        event.remove(new_bot.engine, "after_cursor_execute", capture)
    locking = [
        s for s in statements
        if s.startswith(("ALTER TABLE", "DROP ", "CREATE OR REPLACE TRIGGER"))
        or (s.startswith(("CREATE INDEX", "CREATE UNIQUE INDEX")) and "IF NOT EXISTS" not in s)
    ]
    assert statements
    assert locking == []


def test_guarded_noop_ddl_takes_no_table_lock(new_bot):
    """TASK-3320: inside any guarded bootstrap, existing columns/indexes lock nothing."""
    from llm_bawt.utils.schema import SchemaBootstrapGuard

    table = f"lockprobe_{uuid.uuid4().hex[:10]}"
    with new_bot.engine.begin() as conn:
        conn.execute(text(f"CREATE TABLE {table} (id INT, extra TEXT)"))
        conn.execute(text(f"CREATE INDEX idx_{table} ON {table}(id)"))
    held: list[str] = []

    def bootstrap(conn):
        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS extra TEXT"))
        conn.execute(text(f"CREATE INDEX IF NOT EXISTS idx_{table} ON {table}(id)"))
        held.extend(conn.execute(text(
            "SELECT mode FROM pg_locks WHERE pid = pg_backend_pid() AND relation = to_regclass(:t)"  # timing-ok: reads own held locks, no waiting
        ), {"t": table}).scalars())
        # A genuinely missing column is still added.
        conn.execute(text(f"ALTER TABLE {table} ADD COLUMN IF NOT EXISTS added INT"))

    try:
        assert SchemaBootstrapGuard().run(new_bot.engine, ("lockprobe", table), bootstrap)
        assert held == []
        with new_bot.engine.connect() as conn:
            assert conn.execute(text(
                "SELECT count(*) FROM pg_attribute WHERE attrelid = to_regclass(:t) AND attname = 'added'"
            ), {"t": table}).scalar() == 1
    finally:
        with new_bot.engine.begin() as conn:
            conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
