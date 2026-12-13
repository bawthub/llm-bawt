"""TASK-3170: task API writes carry the calling bot even when bot_id is omitted."""
from types import SimpleNamespace

from llm_bawt.mcp_server import task_api, task_association


def _bind(monkeypatch, bot_id):
    monkeypatch.setattr(task_association, "open_task_turn_context",
                        lambda raw: SimpleNamespace(bot_id=bot_id))
    token = task_association.set_current_task_turn_capability("cap")
    return token


def test_omitted_bot_id_uses_signed_turn_bot(monkeypatch):
    token = _bind(monkeypatch, "example-bot")
    try:
        assert task_api.headers() == {"X-Agent-Bot-Id": "example-bot"}
        assert task_api.headers("other-bot") == {"X-Agent-Bot-Id": "other-bot"}
    finally:
        task_association.reset_current_task_turn_capability(token)


def test_no_turn_stays_anonymous():
    assert task_api.headers() == {}


def test_unreadable_turn_stays_anonymous(monkeypatch):
    def boom(raw):
        raise ValueError("bad capability")
    monkeypatch.setattr(task_association, "open_task_turn_context", boom)
    token = task_association.set_current_task_turn_capability("cap")
    try:
        assert task_api.headers() == {}
    finally:
        task_association.reset_current_task_turn_capability(token)
