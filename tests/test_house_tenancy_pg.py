"""Self-move house tenancy on the real profile store (TASK-2118).

Two bots racing for one house: held behind the house assignment lock, then
exactly one moves in and the other is refused ``occupied``. A manual profile
write of ``house`` waits on the same lock, so a self-move sees it. The write
is audited as the bot itself, and only a requested pin is set. Fixture bots only, isolated PostgreSQL.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text

from llm_bawt import computer_access
from llm_bawt.houses.tenancy import HouseMoveRefused, HouseState, move_in, move_out
from llm_bawt.houses.tenancy import set_pin
from tests.pg_lock_wait import wait_blocked_by
from tests.test_bot_tags_pg import rig, upsert  # noqa: F401

pytestmark = pytest.mark.integration


@pytest.fixture(autouse=True)
def work(rig):  # noqa: F811
    """A taken house is released only when its tenant's own work says it is idle."""
    with rig.engine.begin() as conn:
        conn.execute(text("CREATE TABLE turn_logs (bot_id text, ended_at timestamptz)"))
        conn.execute(text("CREATE TABLE inter_bot_deliveries (target_bot_id text, status text)"))


def LIVE():  # noqa: N802
    return HouseState(leases={"h1": {"claude-code": "1"}, "h2": {"claude-code": "1"}},
                      pool={"h1": "claude-code", "h2": "claude-code"})


def agent(store, slug, *, computer=True, **fields):
    upsert(store, slug, bot_type="agent", agent_backend="claude-code", **fields)
    with store.engine.begin() as conn:  # the first bot starts the install with access off
        computer_access.set_allowed(conn, computer, actor="sam")


def test_a_bot_on_an_install_without_computer_access_gets_no_house(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a", computer=False)
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "fixture-a", None, LIVE)
    assert refused.value.code == "computer_access_off" and store.get("fixture-a").house is None


def outcome(future):
    try:
        return future.result(timeout=10).house
    except HouseMoveRefused as refused:
        return refused.code


def test_two_bots_racing_for_one_house_get_one_winner_and_one_refusal(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a")
    agent(store, "fixture-b")
    with rig.engine.connect() as holder:
        holder.execute(text("BEGIN"))
        holder.execute(text("SELECT pg_advisory_xact_lock(2118, 1)"))
        pid = holder.execute(text("SELECT pg_backend_pid()")).scalar_one()
        with ThreadPoolExecutor(2) as pool:
            racers = []
            for slug in ("fixture-a", "fixture-b"):
                racers.append(pool.submit(move_in, store, slug, "h1", LIVE))
                wait_blocked_by(rig.engine, pid, racers[-1])
            holder.execute(text("ROLLBACK"))
            outcomes = sorted(outcome(f) for f in racers)
    assert outcomes == ["h1", "occupied"]
    with rig.engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT slug, house_pinned FROM bot_profiles WHERE house = 'h1'")).all()
    assert len(rows) == 1 and rows[0].house_pinned is False
    winner = rows[0].slug
    with rig.engine.connect() as conn:
        audit = conn.execute(text(
            "SELECT changed_by, changes FROM bot_profile_changes "
            "WHERE bot_slug = :s ORDER BY id DESC LIMIT 1"), {"s": winner}).one()
    assert audit.changed_by == f"bot:{winner}"
    assert audit.changes["house"] == {"before": None, "after": "h1"}


def test_any_free_skips_the_occupied_house_and_move_out_frees_it(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a")
    agent(store, "fixture-b")
    assert move_in(store, "fixture-a", "h1", LIVE).house == "h1"
    with pytest.raises(HouseMoveRefused):
        move_in(store, "fixture-b", "h1", LIVE)
    assert move_in(store, "fixture-b", None, LIVE).house == "h2"
    out = move_out(store, "fixture-a")
    assert (out.vacated, out.vacated_empty) == ("h1", True)
    assert store.get("fixture-a").house is None
    assert store.get("fixture-b").house == "h2"


def test_a_manual_house_write_takes_the_same_lock_and_a_self_move_then_sees_it(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a")
    agent(store, "fixture-b")
    with rig.engine.connect() as holder:
        holder.execute(text("BEGIN"))
        holder.execute(text("SELECT pg_advisory_xact_lock(2118, 1)"))
        pid = holder.execute(text("SELECT pg_backend_pid()")).scalar_one()
        with ThreadPoolExecutor(1) as pool:
            manual = pool.submit(store.upsert, {"slug": "fixture-a", "house": "h1"},
                                 require_existing=True)
            wait_blocked_by(rig.engine, pid, manual)
            holder.execute(text("ROLLBACK"))
            manual.result(timeout=10)
    # A write that doesn't touch house never takes it.
    with rig.engine.connect() as holder:
        holder.execute(text("BEGIN"))
        holder.execute(text("SELECT pg_advisory_xact_lock(2118, 1)"))
        store.upsert({"slug": "fixture-b", "description": "unrelated"}, require_existing=True)
        holder.execute(text("ROLLBACK"))
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "fixture-b", "h1", LIVE)
    assert refused.value.code == "occupied"


def test_a_pinned_bot_leaves_and_its_pin_goes_with_it(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a", house="h1", house_pinned=True)
    out = move_out(store, "fixture-a")
    row = store.get("fixture-a")
    assert out.vacated == "h1" and row.house is None and row.house_pinned is False


def test_profile_patch_cannot_assign_a_reserved_house(rig):  # noqa: F811
    from llm_bawt.house_reconcile_runtime import operate
    from llm_bawt.houses.retirement import HouseAssignmentRetiring

    store = rig.store()
    agent(store, "fixture-a")
    operate(store, LIVE, "reserve", ["h1"], "fixture-run")
    with pytest.raises(HouseAssignmentRetiring):
        store.upsert({"slug": "fixture-a", "house": "h1", "house_pinned": True},
                     require_existing=True)
    assert store.get("fixture-a").house is None
    # Unrelated profile writes and assigning another house remain available.
    store.upsert({"slug": "fixture-a", "description": "still allowed"}, require_existing=True)
    store.upsert({"slug": "fixture-a", "house": "h2"}, require_existing=True)
    assert store.get("fixture-a").house == "h2"


def test_profile_assignment_waiting_on_lock_sees_committed_reservation(rig):  # noqa: F811
    from llm_bawt.houses.retirement import RESERVATIONS, HouseAssignmentRetiring

    store = rig.store()
    agent(store, "fixture-a")
    with rig.engine.connect() as holder:
        holder.execute(text("BEGIN"))
        holder.execute(text("SELECT pg_advisory_xact_lock(2118, 1)"))
        holder.execute(RESERVATIONS.insert().values(house="h1", reconcile_id="fixture-run"))
        pid = holder.execute(text("SELECT pg_backend_pid()")).scalar_one()
        with ThreadPoolExecutor(1) as pool:
            assignment = pool.submit(
                store.upsert, {"slug": "fixture-a", "house": "h1"}, require_existing=True,
            )
            wait_blocked_by(rig.engine, pid, assignment)
            holder.execute(text("COMMIT"))
            with pytest.raises(HouseAssignmentRetiring):
                assignment.result(timeout=10)
    assert store.get("fixture-a").house is None


def test_a_bot_pins_and_unpins_its_own_house(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a")
    assert move_in(store, "fixture-a", "h1", LIVE, True).pinned is True
    assert store.get("fixture-a").house_pinned is True
    assert set_pin(store, "fixture-a", False).pin_changed is True
    row = store.get("fixture-a")
    assert (row.house, row.house_pinned) == ("h1", False)
    with rig.engine.connect() as conn:
        audit = conn.execute(text(
            "SELECT changed_by, changes FROM bot_profile_changes "
            "WHERE bot_slug = 'fixture-a' ORDER BY id DESC LIMIT 1")).one()
    assert audit.changed_by == "bot:fixture-a"
    assert audit.changes["house_pinned"] == {"before": True, "after": False}


def test_an_idle_tenant_gives_its_house_up_to_a_bot_that_asks(rig):  # noqa: F811
    store = rig.store()
    agent(store, "fixture-a", house="h1")
    agent(store, "fixture-b")
    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs VALUES ('fixture-a', now() - interval '6 minutes')"))
    with pytest.raises(HouseMoveRefused) as refused:
        move_in(store, "fixture-b", "h1", LIVE)
    assert refused.value.code == "recycling"
    assert store.get("fixture-a").house is None and store.get("fixture-b").house is None
