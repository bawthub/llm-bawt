"""Task API writes carry the signed calling bot, and ids stay one path segment."""
import time
from types import SimpleNamespace

import pytest

from llm_bawt.mcp_server import bot_access_identity, task_api, task_association
from llm_bawt.task_turn_context import TaskTurnContextError


def _bind(monkeypatch, bot_id):
    monkeypatch.setattr(task_association, "open_task_turn_context",
                        lambda raw: SimpleNamespace(bot_id=bot_id))
    token = task_association.set_current_task_turn_capability("cap")
    return token


def test_omitted_bot_id_uses_signed_turn_bot(monkeypatch):
    token = _bind(monkeypatch, "example-bot")
    try:
        assert task_api.headers() == {"X-Agent-Bot-Id": "example-bot"}
        assert task_api.headers(" Example-Bot ") == {"X-Agent-Bot-Id": "example-bot"}
        # TASK-4114: another bot's name is ignored, not refused.
        assert task_api.headers("other-bot") == {"X-Agent-Bot-Id": "example-bot"}
    finally:
        task_association.reset_current_task_turn_capability(token)


def test_a_signed_turn_names_the_person_it_is_for(monkeypatch):
    """TASK-4689: a card handed over in the turn is answered in that person's chat."""
    turn = SimpleNamespace(bot_id="example-bot", user_id="sam", issued_at=int(time.time()))
    monkeypatch.setattr(task_association, "open_task_turn_context", lambda raw: turn)
    monkeypatch.setattr(bot_access_identity, "open_task_turn_context", lambda raw: turn)
    token = task_association.set_current_task_turn_capability("cap")
    try:
        expected = {"X-Agent-Bot-Id": "example-bot", "X-Agent-For-User": "sam"}
        assert task_api.headers() == expected
        assert task_api.headers("other-bot") == expected
    finally:
        task_association.reset_current_task_turn_capability(token)


def test_no_turn_uses_only_the_stated_name():
    assert task_api.headers() == {}
    assert task_api.headers("other-bot") == {"X-Agent-Bot-Id": "other-bot"}


def test_unreadable_turn_stays_anonymous(monkeypatch):
    def boom(raw):
        raise TaskTurnContextError("bad capability")
    monkeypatch.setattr(task_association, "open_task_turn_context", boom)
    token = task_association.set_current_task_turn_capability("cap")
    try:
        assert task_api.headers() == {}
        with pytest.raises(ValueError, match="invalid or expired"):
            task_api.headers("other-bot")
    finally:
        task_association.reset_current_task_turn_capability(token)


@pytest.mark.parametrize("value", ["", "  ", None, ".", ".."])
def test_path_id_refuses_ids_that_are_not_a_segment(value):
    with pytest.raises(ValueError):
        task_api.path_id(value)


def test_path_id_stays_one_segment():
    assert task_api.path_id("TASK-12") == "TASK-12"
    assert task_api.path_id("../../internal/x?y#z") == "..%2F..%2Finternal%2Fx%3Fy%23z"
