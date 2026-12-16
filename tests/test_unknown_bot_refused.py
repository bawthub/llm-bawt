"""TASK-2156 / TASK-3317: a request naming an unknown (e.g. deleted) bot is refused.

It must never run on, or read as, the default bot.
"""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
from fastapi import HTTPException

from llm_bawt import bots
from llm_bawt.service.routes import chat as chat_routes
from llm_bawt.service.routes import history_pages

SERVICE = SimpleNamespace(config=None, _default_bot="nova")


def _request(bot_id, text):
    return SimpleNamespace(bot_id=bot_id, messages=[{"role": "user", "content": text}])


@pytest.fixture
def registry(monkeypatch):
    """A warm registry with one known bot and no pending reload."""
    monkeypatch.setattr(bots, "BUILTIN_BOTS", {"nova": object()})
    monkeypatch.setattr(bots, "_LOADED", True)
    monkeypatch.setattr(bots, "_FORCE_RELOAD", False)
    monkeypatch.setattr(bots, "_RETRY_AFTER", 0.0)
    return bots


@pytest.mark.parametrize("text", ["/new", "hello"])
def test_message_to_unknown_bot_is_404(registry, text):
    with pytest.raises(HTTPException) as exc:
        chat_routes._reject_unknown_bot(SERVICE, _request("nosuchbot", text))
    assert exc.value.status_code == 404
    assert "nosuchbot" in exc.value.detail


def test_message_to_known_bot_passes(registry):
    chat_routes._reject_unknown_bot(SERVICE, _request("Nova ", "/new"))
    chat_routes._reject_unknown_bot(SERVICE, _request("nova", "hello"))


def test_pending_registry_reload_finds_newly_committed_bot(registry, monkeypatch):
    """A failed earlier reload must be retried before declaring the bot unknown."""
    beta = object()
    monkeypatch.setattr(bots, "_FORCE_RELOAD", True)

    def recovered_load():
        bots.BUILTIN_BOTS = {"nova": object(), "beta": beta}
        bots._LOADED = True

    monkeypatch.setattr(bots, "_load_bots_config", recovered_load)
    chat_routes._reject_unknown_bot(SERVICE, _request("beta", "hello"))
    assert bots._FORCE_RELOAD is False


def test_absent_bot_means_default_and_skips_lookup():
    with patch.object(bots.BotManager, "get_bot") as get_bot:
        chat_routes._reject_unknown_bot(SERVICE, _request(None, "/new"))
        chat_routes._reject_unknown_bot(SERVICE, _request("  ", "hello"))
    get_bot.assert_not_called()


@pytest.mark.asyncio
async def test_route_refuses_before_admission(registry):
    request = chat_routes.ChatCompletionRequest(
        bot_id="nosuchbot", messages=[{"role": "user", "content": "hello"}], stream=True,
    )
    http_request = SimpleNamespace(headers=SimpleNamespace(get=lambda *_a: None, getlist=lambda *_a: []))
    with patch.object(chat_routes, "get_service", return_value=SERVICE), \
         patch.object(chat_routes, "_internal_inter_bot_sender", return_value=None), \
         patch("llm_bawt.service.chat_response_adapter.completion_stream") as stream, \
         patch("llm_bawt.service.chat_response_adapter.completion_response") as respond:
        with pytest.raises(HTTPException) as exc:
            await chat_routes.chat_completions(request, http_request)
    assert exc.value.status_code == 404
    stream.assert_not_called()
    respond.assert_not_called()


def test_history_for_unknown_bot_is_404(registry):
    with patch.object(history_pages, "get_service", return_value=SERVICE), \
         patch("llm_bawt.service.routes.history_page_query.load_history_page") as load:
        with pytest.raises(HTTPException) as exc:
            history_pages.get_history(
                bot_id="nosuchbot", limit=50, user_id=None, before=None, after=None, session_id=None,
            )
    assert exc.value.status_code == 404
    load.assert_not_called()


@pytest.mark.asyncio
async def test_heard_cut_for_unknown_bot_is_404(registry):
    from llm_bawt.memory.heard_cut import PENDING_CUTS

    body = history_pages.HeardCutRequest(char_offset=5, bot_id="nosuchbot", user_id="sample-user")
    with patch.object(history_pages, "get_service", return_value=SERVICE), \
         patch.object(history_pages, "read_body", return_value=body), \
         patch.object(PENDING_CUTS, "put") as put:
        with pytest.raises(HTTPException) as exc:
            await history_pages.cut_to_heard("msg-1", SimpleNamespace())
    assert exc.value.status_code == 404
    put.assert_not_called()


def test_instance_for_unknown_bot_raises_instead_of_default(registry):
    from llm_bawt.core.initialization import OrchestratorInitializationMixin

    holder = SimpleNamespace(bot_id="nosuchbot")
    with patch.object(bots.BotManager, "get_default_bot") as default:
        with pytest.raises(ValueError, match="nosuchbot"):
            OrchestratorInitializationMixin._init_bot(holder, None)
    default.assert_not_called()
