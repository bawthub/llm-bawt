"""TASK-2836: the bridge ERROR code reaches the app as structured evidence."""

from llm_bawt.agent_backends.bridge_run_events import AgentTurnError
from llm_bawt.sessions.turn_log_schema import TurnLog


def test_agent_turn_error_keeps_code_and_provider():
    err = AgentTurnError("codex error: limit", error_code="usage_exhausted", provider="codex")
    assert isinstance(err, RuntimeError)
    assert str(err) == "codex error: limit"
    assert (err.error_code, err.provider) == ("usage_exhausted", "codex")


def test_agent_turn_error_without_code_is_plain():
    err = AgentTurnError("x", error_code="", provider=None)
    assert err.error_code is None and err.provider is None


def test_turn_log_has_error_code_column():
    assert "error_code" in TurnLog.__table__.columns
