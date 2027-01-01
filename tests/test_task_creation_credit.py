from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_bawt.mcp_server import task_creation_credit as credit


@pytest.mark.asyncio
@pytest.mark.parametrize("author_type,author_id,session,expected", [
    ("user", "sam", "session", True),
    ("bot", "sam", "session", False),
    ("system", "sam", "session", False),
    ("user", "other", "session", False),
    ("user", "sam", "other-session", False),
])
async def test_credit_requires_trigger_author_and_session(monkeypatch, author_type, author_id, session, expected):
    lookup = AsyncMock(return_value={"session_id": session, "role": "user", "author_entity_type": author_type,
                                    "author_entity_id": author_id})
    monkeypatch.setattr(credit, "get_storage", lambda: SimpleNamespace(admin=SimpleNamespace(get_message_by_id=lookup)))
    monkeypatch.setattr(credit, "calling_turn", lambda: SimpleNamespace(
        identity_only=False, bot_id="reviewer", user_id="sam", session_id="session", trigger_message_id="message"))
    headers = await credit.credit_human_request({"X-Agent-Bot-Id": "reviewer", "X-Agent-For-User": "sam"})
    assert headers["X-Agent-Task-Creator"] == ("human-request" if expected else "bot")
    lookup.assert_awaited_once_with(bot_id="reviewer", user_id="sam", message_id="message")


@pytest.mark.asyncio
async def test_identity_only_turn_cannot_credit_a_human(monkeypatch):
    monkeypatch.setattr(credit, "calling_turn", lambda: SimpleNamespace(
        identity_only=True, bot_id="reviewer", user_id="sam"))
    headers = {"X-Agent-Bot-Id": "reviewer", "X-Agent-For-User": "sam"}
    assert await credit.credit_human_request(headers) == {**headers, "X-Agent-Task-Creator": "bot"}
