"""A store that could not prepare its tables recovers without a restart."""

from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from llm_bawt.approvals.policy_store import ToolApprovalPolicyStore
from llm_bawt.ops.store import OpsStore
from llm_bawt.prompts.registry import PromptTemplateStore
from llm_bawt.runtime_settings import BotProfileStore, RuntimeSettingsStore
from llm_bawt.sessions.chat_pending_questions import PendingQuestionStore
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.utils import database_store, db
from llm_bawt.utils.database_store import RETRY_SECONDS, DatabaseStore
from llm_bawt.utils.error_text import StoreUnavailable

STORES = (
    BotProfileStore, RuntimeSettingsStore, TurnLogStore, OpsStore,
    PromptTemplateStore, ToolApprovalPolicyStore, PendingQuestionStore,
)
CONFIG = SimpleNamespace(POSTGRES_PASSWORD="set")


@pytest.fixture
def world(monkeypatch):
    """A shared engine, a clock, and a switch that makes preparing fail."""
    state = SimpleNamespace(
        engine=create_engine("sqlite://", poolclass=StaticPool,
                             connect_args={"check_same_thread": False}),
        now=1000.0, broken=True, attempts=0,
    )
    monkeypatch.setattr(db, "get_shared_engine", lambda config: state.engine)
    monkeypatch.setattr(database_store.time, "monotonic", lambda: state.now)
    return state


def _flaky(world):
    def prepare(self) -> None:
        world.attempts += 1
        assert self.engine is world.engine  # usable by the preparing thread
        if world.broken:
            raise RuntimeError("lock timeout")
    return prepare


@pytest.mark.parametrize("store_type", STORES)
def test_every_store_recovers_after_a_failed_start(world, monkeypatch, store_type) -> None:
    assert issubclass(store_type, DatabaseStore)
    monkeypatch.setattr(store_type, "_prepare", _flaky(world))
    store = store_type(CONFIG)

    assert store.engine is None
    assert "lock timeout" in store.init_error
    with pytest.raises(StoreUnavailable, match="database is unavailable"):
        store.require_ready()
    assert world.attempts == 1  # one attempt per interval, however many callers

    world.broken = False
    world.now += RETRY_SECONDS
    assert store.engine is world.engine
    assert store.init_error is None
    store.require_ready()
    assert store.engine is world.engine
    assert world.attempts == 2


def test_no_configured_database_is_not_an_error(world) -> None:
    store = RuntimeSettingsStore(SimpleNamespace(POSTGRES_PASSWORD=""))
    assert store.engine is None and store.init_error is None
    store.require_ready()


def test_an_explicit_engine_reports_its_own_failure(world, monkeypatch) -> None:
    monkeypatch.setattr(OpsStore, "_prepare", _flaky(world))
    with pytest.raises(RuntimeError, match="lock timeout"):
        OpsStore(CONFIG, engine=world.engine)


def test_other_threads_do_not_see_a_half_prepared_store(world, monkeypatch) -> None:
    started, release = threading.Event(), threading.Event()
    world.broken = False

    def slow(self) -> None:
        started.set()
        assert release.wait(5)

    store = RuntimeSettingsStore.__new__(RuntimeSettingsStore)
    monkeypatch.setattr(RuntimeSettingsStore, "_prepare", slow)
    opening = threading.Thread(target=store._open, args=(CONFIG,))
    opening.start()
    try:
        assert started.wait(5)
        assert store.engine is None
    finally:
        release.set()
        opening.join(5)
    assert store.engine is world.engine
