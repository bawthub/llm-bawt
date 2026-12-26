"""Reads on a caller's connection, and long-held locks outside the pool (TASK-4371)."""
from __future__ import annotations

import asyncio
import threading

import pytest
from sqlalchemy import text
from sqlalchemy.exc import ProgrammingError

from llm_bawt import default_user
from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.ops.store import OpsStore
from llm_bawt.prompts.registry import get_prompt_resolver
from llm_bawt.prompts.text import prompt_text
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.service.recovery.sweep import RecoverySweep, SweepLock
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.utils.db import read_session
from tests.pg_isolation import require_test_db_config
from tests.support.gates import gated  # noqa: F401  (fixture)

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
    engine = TurnLogStore(require_test_db_config()).engine
    before = engine.pool.checkedout()
    lock = SweepLock(engine)
    assert lock.acquire() and engine.pool.checkedout() == before
    assert not SweepLock(engine).acquire()
    lock.release()
    again = SweepLock(engine)
    assert again.acquire()
    again.release()


def test_a_pass_cancelled_while_taking_the_sweep_lock_leaves_it_free(monkeypatch):
    engine = TurnLogStore(require_test_db_config()).engine
    acquiring, cancelled = threading.Event(), threading.Event()
    won = []
    real = SweepLock._connect_and_lock

    def slow(self):
        acquiring.set()
        assert cancelled.wait(10)
        won.append(real(self))
        return won[-1]

    async def cancel_midway():
        run = asyncio.create_task(RecoverySweep(engine).run(dry_run=False, steps=["post_check"]))
        assert await asyncio.to_thread(acquiring.wait, 10)
        run.cancel()
        with pytest.raises(asyncio.CancelledError):
            await run
        cancelled.set()

    with monkeypatch.context() as patched:
        patched.setattr(SweepLock, "_connect_and_lock", slow)
        asyncio.run(cancel_midway())  # returns once the acquiring thread has ended
    assert won[0] is not None and won[0].closed
    after = SweepLock(engine)
    assert after.acquire()
    after.release()


def test_a_claim_reads_an_expired_owner_on_its_own_connection(gated, monkeypatch):  # noqa: F811
    config = require_test_db_config()
    bot = gated.bot()
    RuntimeSettingsStore(config).set_value("bot", bot, "inbox_batch", True)
    deliveries = InterBotDeliveryStore(config)
    sender = f"{bot}-sender"
    gated.senders.append(sender)
    for message in ("one", "two"):
        deliveries.enqueue(sender_bot_id=sender, target_bot_id=bot, message=message, payload={
            "messages": [{"role": "user", "content": message}], "bot_id": bot, "stream": True})
    monkeypatch.setattr(deliveries.config, "DEFAULT_USER", None)
    monkeypatch.setattr(default_user, "_process_config", lambda: config)
    monkeypatch.setattr(default_user, "_KNOWN_TTL_S", -1.0)  # every lookup finds the cache expired
    monkeypatch.setattr(default_user, "_UNKNOWN_TTL_S", -1.0)
    monkeypatch.setattr(default_user, "_owner", ("", 0.0))
    settings = RuntimeSettingsStore(config)
    settings.set_value("global", "*", default_user.INSTALL_OWNER_SETTING, "casey")
    try:
        assert deliveries.claim_next(bot, claim_owner="worker", steer_capable=False) is not None
        assert default_user._owner[0] == "casey"
    finally:
        settings.delete_value("global", "*", default_user.INSTALL_OWNER_SETTING)
