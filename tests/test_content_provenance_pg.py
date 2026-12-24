"""Real PostgreSQL admission ordering."""
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.content_provenance import ContentProvenanceStore, ContentTurn
from tests.pg_lock_wait import wait_blocked_by
from tests.private_postgres import private_url
from tests.store_tables import create_store_tables

pytestmark = pytest.mark.integration


@pytest.fixture
def engine(private_pg, private_module_db):
    result = create_engine(private_url(private_pg, private_module_db))
    yield create_store_tables(result)
    result.dispose()


def admit(store, turn):
    return store.admit(
        turn, tool_name="memory_store", write_kind="memory", invocation_hash="a" * 64,
    )


def test_write_waits_for_committing_exposure_and_records_hold(engine):
    store = ContentProvenanceStore(engine)
    turn = ContentTurn("fixture-racer", "fixture-owner", "parallel", "trigger")
    assert not store.seen(turn)
    with engine.connect() as holder, ThreadPoolExecutor(1) as pool:
        holder.execute(text(
            "UPDATE agent_content_turns SET untrusted_seen=true WHERE id=:id",
        ), {"id": turn.key})
        pid = holder.execute(text("SELECT pg_backend_pid()")).scalar_one()
        worker = pool.submit(admit, ContentProvenanceStore(engine), turn)
        try:
            wait_blocked_by(engine, pid, worker)
        finally:
            holder.commit()
        assert worker.result(timeout=10).held
    restarted = ContentProvenanceStore(engine)
    assert admit(restarted, turn).held
    assert not admit(restarted, ContentTurn(
        turn.bot_id, turn.user_id, "fresh-human-turn", "fresh-trigger",
    )).held


def test_transitive_lineage_cycles_and_identity_isolation_survive_restart(engine):
    store = ContentProvenanceStore(engine)
    turns = [ContentTurn(f"fixture-{n}", "fixture-owner", "lineage", "trigger")
             for n in range(3)]
    store.inherit(turns[0], turns[1])
    store.inherit(turns[1], turns[2])
    store.inherit(turns[2], turns[0])
    store.expose(turns[0])
    restarted = ContentProvenanceStore(engine)
    assert admit(restarted, turns[2]).held
    assert not admit(restarted, ContentTurn(
        turns[2].bot_id, "other-owner", turns[2].turn_id, turns[2].trigger_message_id,
    )).held
    with pytest.raises(ValueError, match="trigger identity changed"):
        restarted.expose(ContentTurn(
            turns[0].bot_id, turns[0].user_id, turns[0].turn_id, "forged-trigger",
        ))
