"""TASK-3002: private agent commands never reach Redis in plaintext."""

import pytest

from agent_bridge import private_seal as ps


@pytest.fixture
def keyfile(tmp_path, monkeypatch):
    path = tmp_path / "api-key"
    path.write_text("bridge-key\n")
    monkeypatch.setenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", str(path))
    return path


def test_seal_keeps_only_routing_fields_clear_and_round_trips(keyfile):
    fields = {"action": "chat.send", "request_id": "r1", "session_key": "dash:u",
              "private_session": "p1", "message": "my secret", "system_prompt": "sp"}
    sealed = ps.seal(fields, ps.app_key())
    assert "my secret" not in str(sealed) and "sp" not in sealed.values()
    assert set(sealed) == {"action", "request_id", "session_key", "private_session", ps.FIELD}
    ps.unseal_in_place(sealed, ps.bridge_key())
    assert sealed == fields


def test_a_tampered_or_rebound_command_does_not_open(keyfile):
    sealed = ps.seal({"request_id": "r1", "message": "x"}, ps.app_key())
    sealed["request_id"] = "r2"
    with pytest.raises(Exception):
        ps.unseal_in_place(sealed, ps.bridge_key())


def test_no_key_refuses_instead_of_sending_plaintext(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", str(tmp_path / "missing"))
    with pytest.raises(ps.SealUnavailable):
        ps.app_key()


def test_ordinary_commands_are_untouched():
    fields = {"action": "chat.send", "message": "hi"}
    ps.unseal_in_place(fields)
    assert fields == {"action": "chat.send", "message": "hi"}


def test_each_bridge_gets_a_key_it_can_open(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", raising=False)
    monkeypatch.delenv("LLM_BAWT_API_KEY_FILE", raising=False)
    agent, local = tmp_path / "agent", tmp_path / "local"
    agent.write_text("agent-key")
    local.write_text("local-key")
    monkeypatch.setattr(ps, "APP_KEY_FILE", str(agent))
    monkeypatch.setattr(ps, "APP_KEY_FILES", {"local": str(local)})
    for backend, mounted in (("claude-code", agent), ("codex", agent), ("local", local)):
        sealed = ps.seal({"request_id": "r1", "message": "x"}, ps.app_key(backend))
        monkeypatch.setattr(ps, "BRIDGE_KEY_FILE", str(mounted))
        ps.unseal_in_place(sealed)
        assert sealed["message"] == "x"
