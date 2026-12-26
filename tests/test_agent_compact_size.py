"""TASK-4471: a bot can have its own compact size; empty follows its model, then the global one."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import text

import llm_bawt.runtime_setting_resolution as resolution
import llm_bawt.runtime_settings as runtime_settings
from llm_bawt.service.routes.settings import _validate_setting_writes
from tests.support.stores import settings_store


@pytest.fixture
def store(monkeypatch):
    store = settings_store()
    monkeypatch.setattr(runtime_settings, "RuntimeSettingsStore", lambda _config: store)
    monkeypatch.setattr(resolution, "resolve_global_runtime_setting",
                        lambda _config, key: {"agent_compact_threshold": 200_000}[key])
    return store


@pytest.mark.parametrize("own, model, window, expected", [
    (None, None, 1_000_000, 200_000),
    (None, 250_000, 1_000_000, 250_000),
    (500_000, 250_000, 1_000_000, 500_000),
    (150_000, 250_000, 1_000_000, 150_000),
    (500_000, 250_000, 400_000, 400_000),  # the bot moved to a smaller model
    (500_000, None, None, 500_000),
    ("lots", 250_000, 1_000_000, 250_000),
    (None, 0, 1_000_000, 0),
    (0, 250_000, 1_000_000, 0),
    (-5, 250_000, 1_000_000, 250_000),
])
def test_the_bots_own_size_then_its_models_then_the_global_one(store, own, model, window, expected):
    if own is not None:
        store.set_value("bot", "sample", "agent_compact_size", own)
    store.set_value("bot", "other", "agent_compact_size", 333_000)
    assert resolution.resolve_compact_threshold(
        SimpleNamespace(), "sample", model_threshold=model, context_window=window) == expected


def _write(engine, value, scope="bot", conn=None):
    _validate_setting_writes(engine, [(scope, "sample", "agent_compact_size", value)], conn=conn)


def test_a_size_the_model_cannot_use_is_refused_with_the_reason(store):
    with store.engine.begin() as conn:
        for table in ("bot_profiles", "model_endpoints", "models"):
            conn.execute(text(f"DROP TABLE IF EXISTS {table}"))
        conn.execute(text("CREATE TABLE bot_profiles (slug TEXT, endpoint_id INT)"))
        conn.execute(text("CREATE TABLE model_endpoints (id INT, model_id INT, context_window_override INT)"))
        conn.execute(text("CREATE TABLE models (id INT, display_name TEXT, default_context_window INT)"))
        conn.execute(text("INSERT INTO bot_profiles VALUES ('sample', 1)"))
        conn.execute(text("INSERT INTO model_endpoints VALUES (1, 1, NULL)"))
        conn.execute(text("INSERT INTO models VALUES (1, 'Sample Model', 400000)"))
    for fine in (100_000, 400_000, 0, None):
        _write(store.engine, fine)
    for value, scope, reason in (
        (99_999, "bot", "at least 100,000 tokens"),
        (400_001, "bot", "more than 400,000 tokens: that is all Sample Model can hold"),
        ("big", "bot", "expected int"),
        (200_000, "global", "set per bot"),
    ):
        with pytest.raises(HTTPException, match=reason) as raised:
            _write(store.engine, value, scope)
        assert raised.value.status_code == 400
