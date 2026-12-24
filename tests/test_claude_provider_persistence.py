"""Offline regressions for the Claude login persistence boundary (TASK-2226)."""
from __future__ import annotations

import json
from types import SimpleNamespace

from llm_bawt.service.providers import claude_login
from llm_bawt.service.providers.claude import ClaudeAdapter


def test_completed_login_preserves_recovery_until_save_succeeds(monkeypatch, tmp_path, caplog):
    config_dir = tmp_path / "claude-login-offline"
    config_dir.mkdir()
    creds_path = config_dir / ".credentials.json"
    bundle = {
        "accessToken": "offline-access-token",
        "refreshToken": "offline-refresh-token",
        "scopes": ["user:inference", "user:profile"],
    }
    contents = json.dumps({"claudeAiOauth": bundle})
    creds_path.write_text(contents)
    session = claude_login.LoginSession("offline-session", ClaudeAdapter.id, -1, -1, config_dir)
    closed = []
    submitted = []
    monkeypatch.setattr(session, "pump", lambda *_: None)
    monkeypatch.setattr(session, "text", lambda: "Login successful")
    monkeypatch.setattr(claude_login.os, "kill", lambda *args: closed.append(True))
    monkeypatch.setattr(claude_login, "_SESSIONS", {session.session_id: session})
    monkeypatch.setattr(claude_login.os, "write", lambda *args: submitted.append(args))
    adapter = object.__new__(ClaudeAdapter)
    saved = []
    fail_save = True

    def save(record):
        # The durable store, not _build_record, is the commit point for cleanup.
        assert creds_path.read_text() == contents
        if fail_save:
            raise RuntimeError("DB failure containing offline-refresh-token")
        saved.append(record)

    adapter.store = SimpleNamespace(save=save)
    result = adapter.complete_cli_login(session.session_id, "offline-code")
    assert result.status == "error" and result.record is None
    assert result.detail == "Could not save Claude credential. Retry completing this login."
    assert "offline-refresh-token" not in caplog.text
    assert creds_path.read_text() == contents
    assert session.session_id in claude_login._SESSIONS
    assert not closed and not saved

    fail_save = False
    result = adapter.complete_cli_login(session.session_id, "offline-code")
    assert result.status == "connected" and result.record is saved[0]
    assert len(submitted) == 1  # no second exchange of the single-use code
    assert closed == [True]
    assert session.session_id not in claude_login._SESSIONS
    assert saved[0].secret == {"claudeAiOauth": bundle}
    assert not config_dir.exists()


def test_abandoned_login_closes_itself(monkeypatch, tmp_path):
    config_dir = tmp_path / "claude-login-abandoned"
    config_dir.mkdir()
    (config_dir / ".credentials.json").write_text("offline recovery bundle")
    session = claude_login.LoginSession("abandoned", ClaudeAdapter.id, -1, -1, config_dir)
    closed = []
    monkeypatch.setattr(claude_login.os, "kill", lambda *args: closed.append(True))
    monkeypatch.setattr(claude_login, "_SESSIONS", {})
    monkeypatch.setattr(claude_login, "_SESSION_TTL_S", 0)
    claude_login._keep(session)
    session.timer.join(5)
    assert closed == [True]
    assert not claude_login._SESSIONS
    assert not config_dir.exists()
