"""Reads on a caller's connection, and long-held locks outside the pool (TASK-4371)."""
from __future__ import annotations

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from llm_bawt.ops.store import OpsStore
from llm_bawt.prompts.registry import get_prompt_resolver
from llm_bawt.prompts.text import prompt_text
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.service.recovery.sweep import RecoverySweep
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.utils.db import read_session
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg", "one_connection_at_a_time")]

KEY = "shared-connection-test"


def test_reads_see_the_callers_uncommitted_rows_and_leave_its_transaction_open():
    settings = RuntimeSettingsStore(require_test_db_config())
    with settings.engine.connect() as conn:
        conn.execute(text("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
                          " VALUES ('global', '*', :key, '7', now())"), {"key": KEY})
        assert settings.get_value("global", "*", KEY, connection=conn) == 7
        assert conn.in_transaction()
        conn.rollback()
    assert settings.get_value("global", "*", KEY) is None


def test_a_failed_read_leaves_the_callers_transaction_usable():
    engine = RuntimeSettingsStore(require_test_db_config()).engine
    with engine.begin() as conn:
        conn.execute(text("CREATE TEMP TABLE kept (n int) ON COMMIT DROP"))
        with pytest.raises(ProgrammingError), read_session(engine, conn) as session:
            session.execute(text("SELECT * FROM no_such_table"))
        conn.execute(text("INSERT INTO kept VALUES (1)"))
        assert conn.execute(text("SELECT count(*) FROM kept")).scalar_one() == 1


def test_a_prompt_that_cannot_be_read_falls_back_without_ending_the_transaction():
    config = require_test_db_config()
    engine = get_prompt_resolver(config).store.engine
    variables = {"count": 2}
    shipped = prompt_text("inter_bot.inbox_batch", variables=variables, config=config)
    with engine.connect() as conn:
        conn.execute(text("ALTER TABLE prompt_templates RENAME TO prompt_templates_away"))
        assert prompt_text("inter_bot.inbox_batch", variables=variables, config=config, connection=conn) == shipped
        assert conn.execute(text("SELECT 1")).scalar_one() == 1
        conn.rollback()


def test_a_held_preflight_lock_takes_no_pool_slot_and_ends_with_its_block():
    store = OpsStore(require_test_db_config())
    before = store.engine.pool.checkedout()
    with store.preflight_lock("job-one") as first:
        assert first is True and store.engine.pool.checkedout() == before
        with store.preflight_lock("job-one") as second:
            assert second is False
    with store.preflight_lock("job-one") as again:
        assert again is True


def test_a_held_sweep_lock_takes_no_pool_slot_and_ends_on_release():
    store = TurnLogStore(require_test_db_config())
    sweep = RecoverySweep.__new__(RecoverySweep)
    sweep.engine = store.engine
    before = store.engine.pool.checkedout()
    hold = sweep._try_cluster_lock()
    assert hold is not None and store.engine.pool.checkedout() == before
    assert sweep._try_cluster_lock() is None
    sweep._release_cluster_lock(hold)
    again = sweep._try_cluster_lock()
    assert again is not None
    sweep._release_cluster_lock(again)
