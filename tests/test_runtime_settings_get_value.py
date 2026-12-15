"""RuntimeSettingsStore.get_value reads one key without scanning the scope."""

from __future__ import annotations

import json
from datetime import datetime, timezone

from sqlalchemy import create_engine, event, insert

from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore


def _store():
    engine = create_engine("sqlite://")
    RuntimeSetting.__table__.create(engine)
    rows = [
        ("global", "*", "provider.wanted", json.dumps({"status": "connected"})),
        ("global", "*", "unrelated", "not json"),
        ("bot", "*", "provider.wanted", json.dumps("other scope")),
    ]
    with engine.begin() as conn:
        for scope_type, scope_id, key, value in rows:
            conn.execute(insert(RuntimeSetting.__table__).values(
                scope_type=scope_type, scope_id=scope_id, key=key,
                value_json=value, updated_at=datetime.now(timezone.utc),
            ))
    store = object.__new__(RuntimeSettingsStore)
    store.engine = engine
    return store, engine


def test_get_value_returns_only_requested_key():
    store, engine = _store()
    statements = []
    event.listen(engine, "before_cursor_execute",
                 lambda _c, _cur, sql, params, *_: statements.append(params))

    assert store.get_value("global", "*", "provider.wanted") == {"status": "connected"}
    assert len(statements) == 1
    assert "provider.wanted" in statements[0]


def test_get_value_missing_or_invalid_is_none():
    store, _ = _store()
    assert store.get_value("global", "*", "absent") is None
    assert store.get_value("global", "*", "unrelated") is None


def test_set_value_if_unset_keeps_an_existing_choice():
    """TASK-3161: a default never overwrites a value another writer saved."""
    store, _engine = _store()
    store.set_value("global", "*", "maintenance_model", "explicit@keyed")
    assert store.set_value_if_unset("global", "*", "maintenance_model", "default@local") == "explicit@keyed"
    assert store.get_value("global", "*", "maintenance_model") == "explicit@keyed"


def test_set_value_if_unset_fills_missing_and_empty():
    store, _engine = _store()
    assert store.set_value_if_unset("global", "*", "maintenance_model", "default@local") == "default@local"
    store.set_value("global", "*", "summary_model", "")
    assert store.set_value_if_unset("global", "*", "summary_model", "default@local") == "default@local"
    assert store.get_value("global", "*", "summary_model") == "default@local"
