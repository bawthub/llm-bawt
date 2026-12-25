"""TASK-3977: revision 0034 owns the small tables beside a turn, on new and existing installs."""

from __future__ import annotations

import pytest

from llm_bawt.sessions.chat_pending_questions import PendingQuestion
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0034_turn_side_tables").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    engine = make_db()
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    return owned(engine, revision.TABLES)


def test_the_previous_release_ends_with_the_same_tables(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert_same(owned(engine, revision.TABLES), expected)


def test_an_early_install_gets_everything_added_since_and_keeps_its_rows(make_db, revision, expected):  # noqa: F811
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        run = conn.exec_driver_sql
        # v0.1.222 made these three at startup and the others on first use.
        for table, ddl in revision.TABLES.items():
            if run("SELECT to_regclass(%s)", (table,)).scalar() is None:
                run(ddl)
        for index in revision.INDEXES:
            run(f"DROP INDEX IF EXISTS {index}")
        for table, columns in revision.ADDED_COLUMNS.items():
            run(f"ALTER TABLE {table} " + ", ".join(f"DROP COLUMN {name}" for name in columns))
        run("INSERT INTO chat_pending_questions (tool_use_id, created_at, bot_id, user_id, turn_id, tool_name,"
            " arguments_json, status) VALUES ('q1', now(), 'helper', 'sam', 't1', 'AskUserQuestion', '{}', 'awaiting')")
        run("INSERT INTO talk_reply_subscriptions (message_id, bot_id, user_id, source_type, source_id, backend,"
            " conversation_token) VALUES ('m1', 'helper', 'sam', 'turn', 't1', 'https://talk.example', 'room')")

    assert alembic_state.upgrade_on_startup(engine) == HEAD

    assert_same(owned(engine, revision.TABLES), expected)
    with engine.connect() as conn:
        run = conn.exec_driver_sql
        assert run("SELECT tool_use_id, origin_harness FROM chat_pending_questions").all() == [("q1", "claude")]
        assert run("SELECT message_id FROM talk_reply_subscriptions WHERE next_check_at <= now()").all() == [("m1",)]


def test_the_question_model_matches_what_is_created(make_db):  # noqa: F811
    engine = make_db()
    alembic_state.upgrade_on_startup(engine)
    table = PendingQuestion.__table__
    with engine.connect() as conn:
        created = conn.exec_driver_sql("SELECT attname FROM pg_attribute WHERE attnum > 0 AND NOT attisdropped"
                                       " AND attrelid = 'chat_pending_questions'::regclass").scalars()
        assert set(created) == set(table.columns.keys())
        indexes = conn.exec_driver_sql(
            "SELECT indexname FROM pg_indexes WHERE tablename = 'chat_pending_questions'").scalars()
        assert {index.name for index in table.indexes} <= set(indexes)
