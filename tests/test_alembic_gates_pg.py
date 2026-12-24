"""Revision 0004_gates on installs that already hold gates. Disposable PostgreSQL.

That every install ends with the same gate tables is checked in ``test_alembic_ops_store_pg``.
"""

from __future__ import annotations

import pytest
from sqlalchemy import inspect, text

from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401  (fixtures)
from tests.test_alembic_ops_store_pg import HEAD, make_db, revision_module, stamp  # noqa: F401

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

MEMBER = ("INSERT INTO gate_members (gate_id, bot_id, turn_id, turn_status, disposition)"
          " VALUES (:g, 'helper', :t, 'running', 'running')")


@pytest.fixture
def engine(make_db):  # noqa: F811
    """The previous release, with one held turn enrolled a day ago."""
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        gate = conn.execute(text(
            "INSERT INTO system_gates (owner_kind, owner_id, mode, scope, expires_at) "
            "VALUES ('job', 'j1', 'hold', '{}'::jsonb, now() + interval '1 hour') RETURNING id")).scalar_one()
        conn.execute(text(MEMBER), {"g": gate, "t": "t1"})
        conn.execute(text("UPDATE gate_members SET created_at = now() - interval '1 day'"))
    return engine


def member_columns(engine) -> set[str]:
    return {column["name"] for column in inspect(engine).get_columns("gate_members")}


def test_an_early_install_loses_the_old_control_pump_and_keeps_its_members(engine):
    retired = revision_module("0004_gates").RETIRED_MEMBER_COLUMNS
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE gate_members DROP COLUMN control_changed_at"))
        for column in retired:
            conn.execute(text(f"ALTER TABLE gate_members ADD COLUMN {column} TEXT"))
    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert not set(retired) & member_columns(engine)
    with engine.begin() as conn:
        conn.execute(text(MEMBER), {"g": 1, "t": "t2"})
        # An older member never gets the migration's own time: it reads as its created_at.
        assert conn.execute(text("SELECT turn_id, control_changed_at IS NULL FROM gate_members ORDER BY turn_id")
                            ).all() == [("t1", True), ("t2", False)]


@pytest.mark.parametrize("holder_sql", [
    "SELECT count(*) FROM gate_members",
    "UPDATE gate_members SET ack_note = ack_note WHERE false",
])
def test_an_up_to_date_table_waits_on_no_open_transaction(engine, holder_sql):
    alembic_state.upgrade_on_startup(engine)
    stamp(engine, "0003_working_memory")
    alembic_state._reset_cache_for_tests()
    with engine.connect() as holder, holder.begin():
        holder.execute(text(holder_sql))
        assert alembic_state.upgrade_on_startup(engine) == HEAD


def test_blocked_contract_step_fails_upgrade_and_retries_next_start(engine):
    # A reader holds a retired column's table past drop_columns' lock timeout:
    # 0004 must not commit, so the next start retries.
    with engine.begin() as conn:
        conn.execute(text("ALTER TABLE gate_members ADD COLUMN control_generation INTEGER"))
    stamp(engine, "0003_working_memory")
    with engine.connect() as reader, reader.begin():
        reader.execute(text("SELECT count(*) FROM gate_members"))  # ACCESS SHARE until it ends
        with pytest.raises(Exception, match="retired gate_members columns"):
            alembic_state.upgrade_on_startup(engine)
    with engine.connect() as conn:
        assert alembic_state.read_revision(conn) == "0003_working_memory"

    assert alembic_state.upgrade_on_startup(engine) == HEAD
    assert "control_generation" not in member_columns(engine)
