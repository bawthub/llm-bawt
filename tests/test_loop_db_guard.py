"""TASK-3293: sync database checkouts on a running event loop are reported once per site."""

import asyncio
import logging

from sqlalchemy import create_engine, text

from llm_bawt.utils import loop_db_guard


def _engine():
    engine = create_engine("sqlite://")
    loop_db_guard.install(engine)
    loop_db_guard.install(engine)  # idempotent
    return engine


def _query(engine):
    with engine.connect() as conn:
        conn.execute(text("select 1"))


def test_sync_checkout_on_the_loop_is_reported_once_per_site(caplog):
    loop_db_guard.reset_for_tests()
    engine = _engine()

    async def on_loop():
        _query(engine)
        _query(engine)

    with caplog.at_level(logging.WARNING, logger=loop_db_guard.__name__):
        asyncio.run(on_loop())
    lines = [r.getMessage() for r in caplog.records if "sync_db_on_loop" in r.getMessage()]
    assert len(lines) == 1
    assert "test_loop_db_guard._query" in lines[0]
    assert "sqlalchemy" not in lines[0].split(" stack=")[0]


def test_checkouts_off_the_loop_are_not_reported(caplog):
    loop_db_guard.reset_for_tests()
    engine = _engine()

    async def via_thread():
        await asyncio.to_thread(_query, engine)

    with caplog.at_level(logging.WARNING, logger=loop_db_guard.__name__):
        _query(engine)
        asyncio.run(via_thread())
    assert not [r for r in caplog.records if "sync_db_on_loop" in r.getMessage()]
    assert loop_db_guard.reported_sites() == set()


def _run_loop_in_thread(engine, name):
    import threading

    async def on_loop():
        _query(engine)

    thread = threading.Thread(target=lambda: asyncio.run(on_loop()), name=name)
    thread.start()
    thread.join()


def test_a_private_loop_on_a_worker_thread_is_not_reported(caplog):
    """TASK-3313: a turn worker's own asyncio.run loop blocks only that turn."""
    loop_db_guard.reset_for_tests()
    engine = _engine()
    with caplog.at_level(logging.WARNING, logger=loop_db_guard.__name__):
        _run_loop_in_thread(engine, "agent-turn-worker")
    assert loop_db_guard.reported_sites() == set()


def test_the_mcp_server_loop_is_reported_with_its_thread(caplog):
    loop_db_guard.reset_for_tests()
    engine = _engine()
    with caplog.at_level(logging.WARNING, logger=loop_db_guard.__name__):
        _run_loop_in_thread(engine, "llm-bawt-mcp")
    lines = [r.getMessage() for r in caplog.records if "sync_db_on_loop" in r.getMessage()]
    assert len(lines) == 1 and "thread=llm-bawt-mcp" in lines[0]
