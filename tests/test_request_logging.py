"""TASK-4120: logging a request or looking up a capability never stalls the event loop."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from llm_bawt.agent_backends import agent_bridge
from llm_bawt.service import logging as service_logging
from llm_bawt.service.routes import chat
from llm_bawt.service.schemas import ChatCompletionRequest
from llm_bawt.steer_capabilities import IMAGES, NEXT, bot_steer_caps

IMAGE = "data:image/png;base64," + "QUJD" * 1_000_000


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="m", bot_id="b1", user="u1", session_id="s1", stream=True, user_message_id="um1",
        messages=[
            {"role": "system", "content": "private rules"},
            {"role": "user", "attachment_ids": ["ma_1", "ma_2"], "content": [
                {"type": "text", "text": "private words"},
                {"type": "image_url", "image_url": {"url": IMAGE}},
                {"type": "input_audio", "input_audio": {"data": "private audio"}},
            ]},
        ],
    )


def test_summary_has_ids_sizes_and_counts_but_no_content():
    line = service_logging.request_summary(_request())
    assert len(line) < 1000
    assert "private" not in line and "QUJD" not in line and "base64" not in line
    for field in ("bot=b1", "session=s1", "model=m", "user=u1", "user_message_id=um1", "stream=True",
                  "messages=2", "system_chars=13", "user_messages=1", "user_chars=13", "images=1",
                  f"image_chars={len(IMAGE)}", "attachments=2", "other_parts=1"):
        assert f" {field}" in line


class _Stop(Exception):
    pass


@pytest.mark.parametrize("enabled", [True, False])
def test_route_logs_the_summary_only_when_debug_is_on(monkeypatch, enabled):
    lines = []

    class Log:
        debug_enabled = enabled

        def debug(self, msg, *args, **_):
            lines.append(msg % args)

    async def stop(*_a, **_k):
        raise _Stop

    built = []
    monkeypatch.setattr(chat, "log", Log())
    monkeypatch.setattr(chat, "get_service", lambda: SimpleNamespace())
    monkeypatch.setattr(chat, "request_summary", lambda r: built.append(r) or "chat_request summary")
    monkeypatch.setattr(ChatCompletionRequest, "model_dump", lambda *_a, **_k: pytest.fail("request dumped"))
    from llm_bawt.service.routes import sessions
    monkeypatch.setattr(sessions, "_owned_session_or_404", stop)
    http = SimpleNamespace(headers=SimpleNamespace(getlist=lambda _n: [], get=lambda *_a: None),
                           state=SimpleNamespace())
    with pytest.raises(_Stop):
        asyncio.run(chat.chat_completions(_request(), http))
    assert lines == (["chat_request summary"] if enabled else [])
    assert len(built) == int(enabled)


@pytest.mark.parametrize(("verbose", "tty", "expected"), [(True, True, True), (True, False, False), (False, True, False)])
def test_prompt_preview_needs_a_verbose_terminal(monkeypatch, verbose, tty, expected):
    log = service_logging.get_service_logger("test.task4120")
    monkeypatch.setattr(service_logging, "_verbose", verbose)
    monkeypatch.setattr(log, "_console", SimpleNamespace(quiet=not tty))
    assert log.previews_prompts is expected


@pytest.mark.parametrize("backend", ["claude-code", "codex"])
def test_capability_lookup_builds_no_config(monkeypatch, backend):
    monkeypatch.setattr(agent_bridge, "Config", lambda: pytest.fail("Config built"))
    bot = SimpleNamespace(agent_backend=backend, agent_backend_config={})
    assert bot_steer_caps(bot) >= {NEXT, IMAGES}


def test_config_is_built_once_on_first_use(monkeypatch):
    built = []
    monkeypatch.setattr(agent_bridge, "Config", lambda: built.append(1) or object())
    backend = agent_bridge.AgentBridgeBackend()
    assert built == []
    assert backend._config is backend._config and built == [1]
