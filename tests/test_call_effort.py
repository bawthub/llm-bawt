"""Something said in a call is answered with a capped thinking effort (TASK-4250)."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.agent_backends.call_effort import effort_in_call
from llm_bawt.clients.agent_backend_client import AgentBackendClient
from llm_bawt.service.turn_stream_worker import TurnStreamWorker
from llm_bawt.memory.history import Message
from tests.support.turn_context import stream_request, turn_context


@pytest.mark.parametrize(("effort", "ceiling", "path", "expected"), [
    ("high", "medium", "anthropic-oauth", "medium"),
    ("max", "high", "openrouter-anthropic", "high"),
    ("low", "medium", "anthropic-oauth", "low"),
    ("medium", "medium", "anthropic-oauth", "medium"),
    # Not set is high on Claude and the ChatGPT logins, and unknown elsewhere.
    (None, "medium", "anthropic-oauth-2", "medium"),
    (None, "medium", "openai-chatgpt-app", "medium"),
    (None, "xhigh", "anthropic-oauth", None),
    (None, "medium", "openrouter-anthropic", None),
    (None, "medium", None, None),
    ("high", "off", "anthropic-oauth", "high"),
    ("high", "quick", "anthropic-oauth", "high"),
])
def test_the_ceiling_only_ever_lowers(effort, ceiling, path, expected):
    assert effort_in_call(effort, ceiling, path) == expected


@pytest.fixture
def settings(monkeypatch):
    rows = {}

    class Store:
        def __init__(self, config):
            self.engine = object()

        def get_scope_settings(self, scope_type, scope_id):
            return dict(rows) if scope_type == "global" else {}

        def get_value(self, scope_type, scope_id, key):
            return self.get_scope_settings(scope_type, scope_id).get(key)

    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsStore", Store)
    return rows


def test_a_call_turn_is_capped_and_the_next_typed_turn_is_not(settings):
    sent = []

    class Backend:
        def stream_raw(self, prompt, config, **kwargs):
            sent.append(config.get("effort"))
            yield "ok"

    client = AgentBackendClient.__new__(AgentBackendClient)
    client._backend_name = "claude-code"
    client._bot_config = {"bot_id": "byte", "effort": "high", "access_path": "anthropic-oauth"}
    client._backend = Backend()
    client.config = SimpleNamespace()
    said = [Message(role="user", content="hi")]
    list(client.stream_raw(said, spoken_in_call=True))
    list(client.stream_raw(said))
    settings["call_max_effort"] = "off"
    list(client.stream_raw(said, spoken_in_call=True))
    assert sent == ["medium", "high", "high"]
    assert client._bot_config["effort"] == "high"


@pytest.mark.parametrize("spoken", [True, False])
def test_only_a_spoken_request_is_marked(monkeypatch, spoken):
    sent = {}

    def stream_raw(_messages, **kwargs):
        sent.update(kwargs)
        raise RuntimeError("stop after the client call")

    llm_bawt = SimpleNamespace(
        client=SimpleNamespace(model_definition={"type": "agent_backend"}, stream_raw=stream_raw),
        bot=SimpleNamespace(tts_mode=False, uses_tools=False), adapter=None,
        prepare_messages_for_query=lambda *_args, **_kwargs: [Message(role="user", content="hi")],
        _get_generation_kwargs=lambda: {},
    )
    service = SimpleNamespace(
        _turn_log_store=SimpleNamespace(engine=None, get_turn=lambda *_args: None),
        _resolve_turn_token_usage=Mock(return_value=None), config=SimpleNamespace(),
    )
    monkeypatch.setattr("llm_bawt.service.tool_changed_files.ToolChangedFilesCoordinator", Mock())
    for name in ("TurnUsageCoordinator", "put_queue_item_threadsafe", "TurnStreamFinalizer.finalize"):
        monkeypatch.setattr(f"llm_bawt.service.turn_stream_worker.{name}", Mock())
    TurnStreamWorker(turn_context(
        svc=service, llm_bawt=llm_bawt, request=stream_request(voice_input=spoken),
        user_prompt="hi", terminal_follower=Mock(), terminal_history_session_id="chat",
    ))._stream_to_queue()
    assert sent.get("spoken_in_call", False) is spoken
    assert llm_bawt._in_call is spoken
    assert sent["ordered_steer_events"] is True
