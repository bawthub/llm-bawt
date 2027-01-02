"""One prompt build reads each stored value once, and still sees its own writes."""
from contextvars import copy_context

import pytest
from sqlalchemy import event, text
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from llm_bawt.media.bot_portraits import BotPortraitStore
from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore
from llm_bawt.utils.read_once import read_once, reads_once
from llm_bawt.working_memory.policy import WorkingMemoryPolicy


@pytest.fixture
def db():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[RuntimeSetting.__table__])
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE bot_profiles (slug TEXT, agent_backend TEXT, harness TEXT)"))
        conn.execute(text("CREATE TABLE bot_portraits (bot_id TEXT)"))
        conn.execute(text("INSERT INTO bot_portraits VALUES ('sam')"))
    queries: list[str] = []
    event.listen(engine, "before_cursor_execute", lambda _c, _cur, sql, *_: queries.append(sql))
    return engine, queries


def _settings(engine) -> RuntimeSettingsStore:
    store = RuntimeSettingsStore.__new__(RuntimeSettingsStore)
    store.engine = engine
    return store


def test_repeated_reads_in_one_build_ask_the_database_once(db):
    engine, queries = db
    settings = _settings(engine)
    settings.set_value("bot", "sam", "tone", "warm")
    policy, portraits = WorkingMemoryPolicy(engine), BotPortraitStore(engine)

    def build():
        assert settings.get_value("bot", "sam", "tone") == "warm"
        assert settings.get_value("bot", "sam", "missing") is None
        assert settings.get_scope_settings("bot", "sam") == {"tone": "warm"}
        assert portraits.exists("sam")
        policy.describe("sam")

    queries.clear()
    with reads_once():
        build()
        first = len(queries)
        build()
        assert len(queries) == first
    build()
    assert len(queries) > first


def test_a_setting_saved_during_a_build_is_seen_by_it(db):
    settings = _settings(db[0])
    with reads_once():
        assert settings.get_value("bot", "sam", "tone") is None
        assert settings.set_value_if_unset("bot", "sam", "tone", "warm") == "warm"
        assert settings.get_value("bot", "sam", "tone") == "warm"
        settings.set_value("bot", "sam", "tone", "dry")
        assert settings.get_value("bot", "sam", "tone") == "dry"
        settings.delete_value("bot", "sam", "tone")
        assert settings.get_value("bot", "sam", "tone") is None


def test_work_that_outlives_the_build_reads_afresh():
    values = iter([1, 2, 3])
    with reads_once():
        assert read_once("k", lambda: next(values)) == 1
        later = copy_context()
    assert later.run(read_once, "k", lambda: next(values)) == 2
    assert later.run(read_once, "k", lambda: next(values)) == 3
