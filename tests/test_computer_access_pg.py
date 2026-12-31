"""TASK-4073: the computer lock's one row on PostgreSQL."""
from __future__ import annotations

import pytest
from sqlalchemy import text

from llm_bawt import computer_access as access
from llm_bawt.utils.db import get_shared_engine
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration


@pytest.fixture
def engine(private_app_pg):  # noqa: F811
    engine = get_shared_engine(private_app_pg)
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM computer_access"))
    return engine


def test_an_older_install_has_no_row_and_stays_open(engine):
    with engine.connect() as conn:
        assert access.read(conn) == {"allowed": True, "changed_at": None, "changed_by": None, "decided": False}
    assert access.lock_state(engine) is None


def test_setup_locks_once_and_never_undoes_a_choice(engine):
    with engine.begin() as conn:
        access.lock_new_install(conn)
    assert access.lock_state(engine) == access.LOCKED
    with engine.begin() as conn:
        opened = access.set_allowed(conn, True, actor="sam")
        access.lock_new_install(conn)
    assert opened["allowed"] and opened["changed_by"] == "sam"
    assert access.lock_state(engine) is None


def test_keeping_it_off_is_an_answer_and_so_is_keeping_it_on(engine):
    with engine.begin() as conn:
        access.lock_new_install(conn)
        assert access.read(conn)["decided"] is False
        kept = access.set_allowed(conn, False, actor="sam")
    assert (kept["allowed"], kept["decided"], kept["changed_by"]) == (False, True, "sam")
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM computer_access"))
        kept = access.set_allowed(conn, True, actor="sam")
    assert (kept["allowed"], kept["decided"], kept["changed_by"]) == (True, True, "sam")


def test_repeating_a_choice_keeps_who_made_it_and_when(engine):
    with engine.begin() as conn:
        first = access.set_allowed(conn, False, actor="sam")
    with engine.begin() as conn:
        assert access.set_allowed(conn, False, actor="alex") == first
        changed = access.set_allowed(conn, True, actor="alex")
    assert changed["changed_by"] == "alex" and changed["changed_at"] > first["changed_at"]
