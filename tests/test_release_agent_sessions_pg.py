"""Transcript retention detaches only threads that no longer resume (TASK-3869)."""

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration

ROWS = {
    # id: (status, private, metadata); "back-today" was reopened and archived again today.
    "archived": ("archived", False, '{"agent_session_keys": {"claude_code": "k-archived", "codex": "c-1"},'
                                    ' "agent_session_key_models": {"claude_code": "m", "codex": "n"},'
                                    ' "agent_session_key_places": {"claude_code": "workspace"}, "title": "Kept"}'),
    "other-bot": ("archived", None, '{"agent_session_keys": {"claude_code": "k-other"}}'),
    "active": ("active", False, '{"agent_session_keys": {"claude_code": "k-active"}}'),
    "side": ("archived", False, '{"agent_session_keys": {"claude_code": "k-side"}, "side_of": "active"}'),
    "private": ("archived", True, '{"agent_session_keys": {"claude_code": "k-private"}}'),
    "unnamed": ("archived", False, '{"agent_session_keys": {"claude_code": "k-unnamed"}}'),
    "back-today": ("archived", False, '{"agent_session_keys": {"claude_code": "k-back-today"}}'),
    "keyless": ("archived", False, None),
}


def test_only_named_archived_threads_lose_their_key(private_pg, private_module_db):
    engine = create_engine(private_url(private_pg, private_module_db))
    try:
        with engine.begin() as conn:
            conn.execute(text("CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, status TEXT,"
                              " is_private BOOLEAN, session_metadata JSONB,"
                              " archived_at TIMESTAMP)"))
            for sid, (status, private, meta) in ROWS.items():
                conn.execute(text("INSERT INTO sessions VALUES (:id, :bot, :status, :private, CAST(:meta AS jsonb),"
                                  " LOCALTIMESTAMP - make_interval(days => :age))"),
                             {"id": sid, "age": 0 if sid == "back-today" else 5, "bot": f"bot-{sid}",
                              "status": status, "private": private, "meta": meta})
        manager = object.__new__(PostgreSQLShortTermManager)
        manager._backend = SimpleNamespace(engine=engine)
        keys = ["k-archived", "k-other", "k-active", "k-side", "k-private", "k-back-today", "k-gone"]
        assert manager.release_agent_sessions("claude_code", keys, 3) == 2
        assert manager.release_agent_sessions("claude_code", keys, 3) == 0
        with engine.connect() as conn:
            meta = dict(conn.execute(text("SELECT id, session_metadata FROM sessions")).all())
    finally:
        engine.dispose()
    released = meta["archived"]
    note = released.pop("agent_session_released")
    assert note["key"] == "k-archived" and note["at"]
    assert released == {"agent_session_keys": {"codex": "c-1"},
                        "agent_session_key_models": {"codex": "n"}, "agent_session_key_places": {}, "title": "Kept"}
    assert meta["other-bot"]["agent_session_keys"] == {}
    for sid in ("active", "side", "private", "unnamed", "back-today"):
        assert meta[sid]["agent_session_keys"]["claude_code"] == f"k-{sid}"
        assert "agent_session_released" not in meta[sid]
