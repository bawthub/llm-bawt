"""TASK-3977: revision 0022 owns messages and their search, on new and existing installs."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from llm_bawt.memory.postgresql import ensure_bot_partitions
from tests.full_store_fixture import load_previous_release
from tests.message_schema_fixture import messages_revision
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

INDEX = "messages_content_tsv_idx"
TRIGGER = "messages_content_tsv_fill"
BOTS = ("alpha", "beta")
LEAF_INDEX = f"(SELECT inhrelid FROM pg_inherits WHERE inhparent = '{INDEX}'::regclass LIMIT 1)"


@pytest.fixture
def revision():
    return messages_revision()


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    return owned(fresh, revision.TABLES)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    """A v0.1.222 install with two bots and a few messages, not yet updated."""
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        for bot in BOTS:
            ensure_bot_partitions(conn, bot)
            conn.execute(text("INSERT INTO messages (bot_id, id, role, content, timestamp)"
                              " SELECT :bot, 'm' || g, 'user', 'filler words number ' || g, g"
                              " FROM generate_series(1, 20) g"), {"bot": bot})
    return engine


def assert_search_works(engine) -> None:
    with engine.begin() as conn:
        conn.exec_driver_sql("INSERT INTO messages (bot_id, id, role, content, timestamp)"
                             " VALUES ('alpha', 'after', 'user', 'written afterwards', 99)")
        conn.exec_driver_sql("UPDATE messages SET content = 'edited afterwards' WHERE id = 'm2'")
        assert conn.exec_driver_sql(
            "SELECT count(*) FROM messages"
            " WHERE content_tsv IS DISTINCT FROM to_tsvector('english', content)").scalar_one() == 0
        # Exactly one search index per table, all valid and all part of the parent's.
        indexes = conn.execute(text("""
            SELECT x.indrelid::regclass::text, x.indisvalid,
                   x.indexrelid IN (SELECT relid FROM pg_partition_tree(to_regclass(:index)))
            FROM pg_partition_tree('messages') t JOIN pg_index x ON x.indrelid = t.relid
            WHERE pg_get_indexdef(x.indexrelid) LIKE '%content_tsv)%' ORDER BY 1
        """), {"index": INDEX}).all()
    assert [tuple(row) for row in indexes] == [
        ("messages", True, True), ("messages_p_alpha", True, True), ("messages_p_beta", True, True)]


def test_previous_release_ends_with_the_same_tables_and_rebuilds_nothing(existing, revision, expected):
    def storage():
        with existing.connect() as conn:
            return (conn.exec_driver_sql("SELECT relname, oid, relfilenode FROM pg_class"
                                         " WHERE relname LIKE '%%messages%%' ORDER BY relname").all(),
                    conn.exec_driver_sql("SELECT bot_id, id, xmin::text FROM messages ORDER BY 1, 2").all())

    before = storage()
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert storage() == before
    assert_same(owned(existing, revision.TABLES), expected)
    assert_search_works(existing)


def test_old_tables_get_later_columns_and_search_and_their_rows_stay(existing, revision, expected):
    with existing.begin() as conn:
        conn.exec_driver_sql("DROP TABLE memory_ownership_activations")
        conn.exec_driver_sql(f"DROP TRIGGER {TRIGGER} ON messages")
        conn.exec_driver_sql("DROP FUNCTION messages_content_tsv_fill, messages_content_tsv")
        for index in revision.INDEXES:
            conn.exec_driver_sql(f"DROP INDEX {index}")
        for table, columns in revision.ADDED_COLUMNS.items():
            conn.exec_driver_sql(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {c}" for c in columns))
        conn.exec_driver_sql("INSERT INTO forgotten_messages (bot_id, id, role, content, timestamp)"
                             " VALUES ('alpha', 'legacy', 'user', 'from before', 1)")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)
    with existing.connect() as conn:
        assert conn.exec_driver_sql("SELECT count(*) FROM messages").scalar_one() == 40
        assert tuple(conn.exec_driver_sql(
            "SELECT content, attachments, summarized, reasoning FROM forgotten_messages").one()
        ) == ("from before", [], False, None)
    assert_search_works(existing)


@pytest.mark.parametrize("damage", [
    [f"DROP TRIGGER {TRIGGER} ON messages"],
    [f"ALTER TABLE messages DISABLE TRIGGER {TRIGGER}"],
    [f"ALTER TABLE messages_p_alpha DISABLE TRIGGER {TRIGGER}"],
    ["CREATE OR REPLACE FUNCTION messages_content_tsv_fill() RETURNS trigger LANGUAGE plpgsql"
     " AS 'BEGIN RETURN NEW; END'"],
    ["CREATE OR REPLACE FUNCTION messages_content_tsv(content text) RETURNS tsvector LANGUAGE sql"
     " AS 'SELECT to_tsvector(''simple'', content)'"],
    [f"DROP TRIGGER {TRIGGER} ON messages",
     f"CREATE TRIGGER {TRIGGER} AFTER INSERT ON messages FOR EACH ROW EXECUTE FUNCTION messages_content_tsv_fill()"],
    [f"DROP INDEX {INDEX}"],
    [f"DROP INDEX {INDEX}", f"CREATE INDEX {INDEX} ON ONLY messages USING gin (content_tsv)"],
    [f"DROP INDEX {INDEX}", f"CREATE INDEX {INDEX} ON messages (role)"],
    [f"DROP INDEX {INDEX}", "CREATE INDEX leftover ON messages_p_alpha USING gin (content_tsv)",
     "UPDATE pg_index SET indisvalid = false WHERE indexrelid = 'leftover'::regclass"],
    [f"UPDATE pg_index SET indisvalid = false WHERE indexrelid = {LEAF_INDEX}"],
], ids=["no-trigger", "disabled-trigger", "disabled-on-one-partition", "wrong-fill-function",
        "wrong-vector-function", "wrong-trigger", "no-index", "parent-only-index",
        "wrong-index", "interrupted-build", "invalid-partition-index"])
def test_broken_search_is_repaired(existing, revision, expected, damage):
    with existing.begin() as conn:
        for statement in damage:
            conn.exec_driver_sql(statement)
        # Without a working trigger these keep the old words, or none.
        conn.exec_driver_sql("UPDATE messages SET content = 'edited meanwhile' WHERE id = 'm1'")
        conn.exec_driver_sql("INSERT INTO messages (bot_id, id, role, content, timestamp)"
                             " VALUES ('beta', 'meanwhile', 'user', 'written meanwhile', 50)")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)
    assert_search_works(existing)


def test_only_the_old_search_index_on_messages_is_dropped(existing, revision, expected):
    with existing.begin() as conn:
        conn.exec_driver_sql("CREATE INDEX renamed_old_search ON messages"
                             " USING gin (to_tsvector('english', content))")
        conn.exec_driver_sql("CREATE TABLE auxiliary (content text)")
        conn.exec_driver_sql("CREATE INDEX messages_content_fts_idx ON auxiliary"
                             " USING gin (to_tsvector('english', content))")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)
    with existing.connect() as conn:
        assert conn.exec_driver_sql("SELECT to_regclass('messages_content_fts_idx') IS NOT NULL").scalar_one()
    assert_search_works(existing)


def test_new_install_ties_messages_to_their_session(make_db):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    with engine.connect() as conn:
        assert conn.exec_driver_sql(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'fk_messages_session'"
            " AND conrelid = 'messages'::regclass").scalar_one() == (
                "FOREIGN KEY (session_id) REFERENCES sessions(id)")


def test_an_install_with_orphaned_messages_still_updates(existing):
    with existing.begin() as conn:
        conn.exec_driver_sql("ALTER TABLE messages DROP CONSTRAINT fk_messages_session")
        conn.exec_driver_sql("UPDATE messages SET session_id = 'gone' WHERE id = 'm1'")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_search_works(existing)
