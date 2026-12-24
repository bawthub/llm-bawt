"""TASK-3977: revision 0029 owns the delivery tables, on new and existing installs."""

from __future__ import annotations

import pytest
from sqlalchemy import text

from tests.bot_tag_fixtures import PRIVATE_MODES, insert_bot, make_private
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.bot_tags import catalog
from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

TRIGGERS = """
    SELECT t.tgname, pg_get_triggerdef(t.oid), t.tgenabled, p.prosrc
    FROM pg_trigger t JOIN pg_proc p ON p.oid = t.tgfoid
    WHERE t.tgrelid = 'inter_bot_deliveries'::regclass AND NOT t.tgisinternal ORDER BY t.tgname
"""
AUTHOR_COLUMNS = ("author_entity_type", "author_entity_id")
OLD_IDEMPOTENCY_INDEX = (
    "CREATE UNIQUE INDEX uq_inter_bot_delivery_idempotency ON inter_bot_deliveries"
    " (sender_bot_id, target_bot_id, idempotency_key) WHERE idempotency_key IS NOT NULL"
)
INSERT = """
    INSERT INTO inter_bot_deliveries (id, sender_bot_id, target_bot_id, message, user_message_id, turn_id, status)
    VALUES (:id, :sender, :target, 'fixture', 'message-' || :id, 'turn-' || :id, :status)
"""


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0029_deliveries").module


def _state(engine, revision) -> tuple[dict, list]:
    with engine.connect() as conn:
        return owned(engine, revision.TABLES), list(map(tuple, conn.execute(text(TRIGGERS))))


def _assert_state(engine, revision, expected) -> None:
    tables, triggers = _state(engine, revision)
    assert_same(tables, expected[0])
    assert triggers == expected[1]


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    state = _state(fresh, revision)
    assert len(state[1]) == len(revision.TRIGGERS)
    return state


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    engine = make_db()  # replaces the fresh database, so read that one first
    load_previous_release(engine)
    return engine


def _as_first_release(engine, revision) -> None:
    """Only the first release's columns; dropping one takes its indexes and checks along."""
    with engine.begin() as conn:
        for trigger in revision.TRIGGERS:
            conn.exec_driver_sql(f"DROP TRIGGER {trigger} ON inter_bot_deliveries")
        conn.exec_driver_sql("DROP FUNCTION inter_bot_deliveries_bump_revision(), inter_bot_deliveries_settle_batch()")
        conn.exec_driver_sql("DROP TABLE delivery_events")
        for name in revision.INDEXES:
            conn.exec_driver_sql(f"DROP INDEX IF EXISTS {name}")
        for name in (*revision.ADDED_COLUMNS, *AUTHOR_COLUMNS):
            conn.exec_driver_sql(f"ALTER TABLE inter_bot_deliveries DROP COLUMN {name}")
        conn.exec_driver_sql(OLD_IDEMPOTENCY_INDEX)


def _add(conn, delivery_id: str, status: str, sender: str = "sender", target: str = "target") -> None:
    conn.execute(text(INSERT), {"id": delivery_id, "sender": sender, "target": target, "status": status})


def _rows(engine, columns: str) -> dict:
    with engine.connect() as conn:
        return {row[0]: tuple(row[1:]) for row in conn.execute(
            text(f"SELECT id, {columns} FROM inter_bot_deliveries"))}


def test_the_previous_release_ends_like_a_new_install(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    _assert_state(existing, revision, expected)


def test_a_first_release_table_is_brought_up_and_keeps_its_rows(existing, revision, expected):
    _as_first_release(existing, revision)
    with existing.begin() as conn:
        for status in ("QUEUED", "DELIVERED", "FAILED", "CANCELLED"):
            _add(conn, status.lower(), status)
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    _assert_state(existing, revision, expected)
    # The history updates are not revisions, and only ended rows are marked as history.
    assert _rows(existing, "status, author_entity_type, author_entity_id, outcome, revision") == {
        "queued": ("QUEUED", "bot", "sender", None, 0),
        "delivered": ("DELIVERED", "bot", "sender", "legacy", 0),
        "failed": ("FAILED", "bot", "sender", "legacy", 0),
        "cancelled": ("CANCELLED", "bot", "sender", "legacy", 0),
    }


@pytest.mark.parametrize("mode", PRIVATE_MODES)
def test_old_cancellations_are_never_announced_and_private_rows_never_touched(existing, revision, mode):
    with existing.begin() as conn:
        for slug in ("sender", "target", "hidden"):
            insert_bot(conn, slug)
        catalog.seed(conn)
        make_private(conn, "hidden", mode)
    _as_first_release(existing, revision)
    with existing.begin() as conn:
        _add(conn, "old", "CANCELLED")
        _add(conn, "waiting", "QUEUED")
        _add(conn, "to-hidden", "CANCELLED", target="hidden")
        _add(conn, "from-hidden", "CANCELLED", sender="hidden")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    stamped = {name for name, (told,) in _rows(existing, "cancel_notified_at").items() if told}
    assert stamped == {"old"}


def test_running_it_again_leaves_newer_rows_alone(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.begin() as conn:
        conn.execute(text(INSERT.replace("(id,", "(author_entity_id, id,").replace("(:id,", "('sender', :id,")),
                     {"id": "new", "sender": "sender", "target": "target", "status": "CANCELLED"})
        revision.create_tables(conn)
    assert _rows(existing, "outcome, cancel_notified_at, revision") == {"new": (None, None, 0)}
    _assert_state(existing, revision, expected)


@pytest.mark.parametrize("status", ["DELIVERED", "QUEUED", "FAILED"])
def test_the_triggers_count_updates_and_settle_a_batch(existing, revision, status):
    _as_first_release(existing, revision)
    with existing.begin() as conn:
        _add(conn, "head", "DISPATCHING")
        _add(conn, "follower", "DISPATCHING")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.begin() as conn:
        conn.exec_driver_sql("UPDATE inter_bot_deliveries SET batch_head_id = 'head', delivery_mode = 'batched'"
                             " WHERE id = 'follower'")
        conn.exec_driver_sql("UPDATE inter_bot_deliveries SET metadata_json = '{\"batch_member_ids\": [\"follower\"]}'"
                             " WHERE id = 'head'")
        conn.execute(text("UPDATE inter_bot_deliveries SET status = :status WHERE id = 'head'"), {"status": status})
    assert _rows(existing, "status, revision") == {"head": (status, 2), "follower": (status, 2)}
