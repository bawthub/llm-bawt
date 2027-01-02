"""TASK-3893: only a chat bot's spoken reply is cut to what the user heard."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from llm_bawt import bots
from llm_bawt.memory.heard_cut import INTERRUPTION_MARK, PENDING_CUTS, apply_pending_cut
from llm_bawt.service.routes import history_pages

FULL = "Hello there, this is the whole reply."
REGISTRY = {
    "chatty": SimpleNamespace(agent_backend=None, harness="chat"),
    "worker": SimpleNamespace(agent_backend="claude-code", harness="claude-code"),
    "worker2": SimpleNamespace(agent_backend=None, harness="codex"),
}


@pytest.fixture(autouse=True)
def registry(monkeypatch):
    monkeypatch.setattr(bots, "BUILTIN_BOTS", REGISTRY)
    monkeypatch.setattr(bots, "_LOADED", True)
    monkeypatch.setattr(bots, "_FORCE_RELOAD", False)
    monkeypatch.setattr(bots, "_RETRY_AFTER", 0.0)


async def _cut(bot_id, message_id, stored, default="chatty"):
    service = MagicMock(config=None, _default_bot=default)
    service._llm_bawt_cache = {("m", bot, "sample-user"): MagicMock() for bot in REGISTRY}
    client = service.get_memory_client.return_value
    client.truncate_message_to_heard.return_value = stored
    body = history_pages.HeardCutRequest(char_offset=12, bot_id=bot_id, user_id="sample-user")
    with patch.object(history_pages, "get_service", return_value=service), \
         patch.object(history_pages, "read_body", return_value=body):
        return await history_pages.cut_to_heard(message_id, SimpleNamespace()), service, client


def _reloading(service):
    return [bot for (_, bot, _), cached in service._llm_bawt_cache.items()
            if cached.invalidate_history_cache.called]


@pytest.mark.asyncio
@pytest.mark.parametrize("bot_id,default", [
    ("worker", "chatty"), ("worker2", "chatty"), (None, "worker")])
async def test_agent_reply_is_never_cut(bot_id, default):
    result, service, client = await _cut(bot_id, "agent-1", "unused", default)
    assert result == {"ok": True, "applied": False, "content": None}
    client.truncate_message_to_heard.assert_not_called()
    assert _reloading(service) == []
    # Still generating: its final write stores the whole reply.
    assert apply_pending_cut("agent-1", FULL) == FULL


@pytest.mark.asyncio
async def test_chat_bot_reply_is_cut():
    result, service, client = await _cut("chatty", "chat-1", "cut text")
    assert result == {"ok": True, "applied": True, "content": "cut text"}
    client.truncate_message_to_heard.assert_called_once_with("chat-1", 12, user_id="sample-user")
    # Its history is read again, but the bot is not rebuilt: the next reply is starting now.
    assert _reloading(service) == ["chatty"]
    service.invalidate_bot_instances.assert_not_called()
    PENDING_CUTS.take("chat-1")


@pytest.mark.asyncio
async def test_chat_bot_reply_still_generating_is_cut_by_its_final_write():
    result, _, _ = await _cut("chatty", "chat-2", None)
    assert result["applied"] is False
    assert apply_pending_cut("chat-2", FULL) == f"Hello there,{INTERRUPTION_MARK}"
