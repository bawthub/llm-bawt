from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_bawt.mcp_server import task_creation_credit as credit


@pytest.mark.asyncio
@pytest.mark.parametrize("identity_only", [False, True])
@pytest.mark.parametrize("message_id,role,author_type,author_id,session", [
    ("message", "user", "user", "sam", "session"),
    ("message", "user", "bot", "sam", "session"),
    ("message", "user", "system", "sam", "session"),
    ("message", "assistant", "user", "sam", "session"),
    ("message", "user", "user", "other", "session"),
    ("message", "user", "user", "sam", "other-session"),
    ("message-suffix", "user", "user", "sam", "session"),
])
async def test_credit_requires_exact_trigger_and_author(
    monkeypatch, identity_only, message_id, role, author_type, author_id, session,
):
    lookup = AsyncMock(return_value={"id": message_id, "session_id": session, "role": role,
                                    "author_entity_type": author_type, "author_entity_id": author_id})
    monkeypatch.setattr(credit, "get_storage", lambda: SimpleNamespace(admin=SimpleNamespace(get_message_by_id=lookup)))
    monkeypatch.setattr(credit, "calling_turn", lambda: SimpleNamespace(
        identity_only=identity_only, bot_id="reviewer", user_id="sam",
        session_id="placeholder" if identity_only else "session", trigger_message_id="message"))
    headers = await credit.credit_human_request({"X-Agent-Bot-Id": "reviewer", "X-Agent-For-User": "sam"})
    expected = (message_id, role, author_type, author_id) == ("message", "user", "user", "sam") and (
        identity_only or session == "session"
    )
    assert headers["X-Agent-Task-Creator"] == ("human-request" if expected else "bot")
    lookup.assert_awaited_once_with(bot_id="reviewer", user_id="sam", message_id="message")


@pytest.mark.asyncio
async def test_identity_only_turn_without_readable_trigger_credits_bot_only(monkeypatch):
    lookup = AsyncMock(return_value=None)
    monkeypatch.setattr(credit, "get_storage", lambda: SimpleNamespace(admin=SimpleNamespace(get_message_by_id=lookup)))
    monkeypatch.setattr(credit, "calling_turn", lambda: SimpleNamespace(
        identity_only=True, bot_id="reviewer", user_id="sam", session_id="placeholder", trigger_message_id="message"))
    headers = {"X-Agent-Bot-Id": "reviewer", "X-Agent-For-User": "sam"}
    assert await credit.credit_human_request(headers) == {**headers, "X-Agent-Task-Creator": "bot"}
    lookup.assert_awaited_once_with(bot_id="reviewer", user_id="sam", message_id="message")
