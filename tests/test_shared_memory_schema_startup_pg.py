"""TASK-2449: a fresh install has shared memory schema before any bot writes.

Read-only GETs never provision schema, so app startup must create
``sessions`` and the parents with no bot identity and no bot partitions.
"""
from __future__ import annotations

import uuid
from concurrent.futures import ThreadPoolExecutor

import pytest
from sqlalchemy import text

from tests.private_postgres import PORT, private_url

pytestmark = [pytest.mark.integration]


@pytest.fixture()
def fresh_config(private_pg, private_module_db, monkeypatch):
    from llm_bawt.utils import db
    from tests.pg_isolation import require_test_db_config

    url = private_url(private_pg, private_module_db)
    monkeypatch.setattr(db, "build_postgres_url", lambda config: url)
    monkeypatch.setenv("LLM_BAWT_POSTGRES_PASSWORD", uuid.uuid4().hex)
    monkeypatch.setenv("LLM_BAWT_POSTGRES_PORT", PORT)
    try:
        yield require_test_db_config()
    finally:
        db.reset_shared_engines()


def test_startup_helper_provisions_shared_schema_without_a_bot(fresh_config):
    from llm_bawt.memory.postgresql import provision_shared_memory_schema
    from llm_bawt.utils.alembic_state import upgrade_on_startup
    from llm_bawt.utils.db import get_shared_engine

    engine = get_shared_engine(fresh_config)
    with engine.connect() as conn:
        assert conn.execute(text("SELECT to_regclass('public.sessions')")).scalar() is None

    # The exact calls app startup makes; twice for restart idempotence.
    for _ in range(2):
        upgrade_on_startup(engine)
        provision_shared_memory_schema(fresh_config)

    with engine.connect() as conn:
        assert conn.execute(text("SELECT to_regclass('public.sessions')")).scalar() == "sessions"
        assert conn.execute(text("SELECT to_regclass('public.messages')")).scalar() == "messages"
        assert conn.execute(text(
            "SELECT count(*) FROM pg_inherits i JOIN pg_class p ON p.oid = i.inhparent "
            "WHERE p.relname = 'messages'"
        )).scalar() == 0
        # The first-page read for a bot that has never chatted now succeeds.
        assert conn.execute(text(
            "SELECT count(*) FROM sessions WHERE bot_id = 'newbot'"
        )).scalar() == 0


def test_concurrent_first_writes_share_one_session(fresh_config):
    from llm_bawt.memory.postgresql import PostgreSQLShortTermManager
    from llm_bawt.utils.alembic_state import upgrade_on_startup
    from llm_bawt.utils.db import get_shared_engine

    engine = get_shared_engine(fresh_config)
    upgrade_on_startup(engine)

    def first_write(_):
        return PostgreSQLShortTermManager(
            fresh_config, bot_id="race_proof", user_id="user").get_or_create_active_session()

    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = set(pool.map(first_write, range(8)))
    assert len(ids) == 1
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT id FROM sessions WHERE bot_id = 'race_proof' AND status = 'active'"))
        assert set(rows.scalars()) == ids
