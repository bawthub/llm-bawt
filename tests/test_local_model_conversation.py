"""TASK-3990: a local model remembers nothing, so every turn carries the conversation."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest

from llm_bawt.clients.agent_backend_client import AgentBackendClient
from llm_bawt.core.base import BaseLLMBawt
from llm_bawt.models.message import Message
from local_model_bridge.bridge import LocalModelBridge
from tests.bridge_command_support import command_for

HISTORY = [
    Message("user", "my dog is called Rex"),
    Message("assistant", "Nice name."),
    Message("user", "what is my dog called?"),
]


def _client(backend: str) -> AgentBackendClient:
    return AgentBackendClient(
        backend, SimpleNamespace(PLAIN_OUTPUT=True), bot_config={"model": "small", "bot_id": "b", "user_id": "u"})


def _bot(monkeypatch, backend: str):
    monkeypatch.setattr(
        "llm_bawt.prompts.registry.get_prompt_resolver",
        lambda _config: SimpleNamespace(resolve=lambda _key: None),
    )
    return SimpleNamespace(
        _assemble_system_builder=lambda _prompt: SimpleNamespace(
            build=lambda: "system", enabled_sections=[]),
        config_resolver=None, config=None, debug=False, client=_client(backend),
        model_definition={"type": "agent_backend", "backend": backend},
        _inject_user_prefix=False, _tts_mode=False, _narrated=False, _in_call=False, _history_messages=lambda: list(HISTORY),
    )


@pytest.mark.parametrize(("backend", "sent"), [
    ("local", ["system", "my dog is called Rex", "Nice name.", "what is my dog called?"]),
    ("claude-code", ["system", "what is my dog called?"]),
])
def test_only_a_backend_without_memory_gets_the_history(monkeypatch, backend, sent):
    messages = BaseLLMBawt._build_context_messages(_bot(monkeypatch, backend), HISTORY[-1].content)
    assert [m.content for m in messages] == sent


@pytest.mark.parametrize("streamed", [True, False])
def test_the_history_reaches_the_bridge_command(monkeypatch, streamed):
    client = _client("local")
    seen = {}

    def stream_raw(prompt, config, attachments=None, trigger_message_id=None):
        seen.update(command_for(config, backend="local", prompt=prompt))
        yield "ok"

    async def chat_full(prompt, config):
        seen.update(command_for(config, backend="local", prompt=prompt))
        return SimpleNamespace(text="ok")

    monkeypatch.setattr(client._backend, "stream_raw", stream_raw)
    monkeypatch.setattr(client._backend, "chat_full", chat_full)
    messages = [Message("system", "be brief"), *HISTORY]
    if streamed:
        list(client.stream_raw(messages))
    else:
        client.query(messages)
    assert seen["message"] == "what is my dog called?"
    assert seen["system_prompt"] == "be brief"
    assert [(m["role"], m["content"]) for m in seen["history"]] == [
        ("user", "my dog is called Rex"), ("assistant", "Nice name.")]


def test_a_harness_backend_sends_no_history():
    assert _client("codex")._history_config([Message("system", "s"), *HISTORY]) == {}


def test_bridge_builds_an_alternating_conversation():
    history = [{"role": r, "content": c} for r, c in (
        ("assistant", "cut-off reply"), ("user", "summary"), ("user", "hi"), ("assistant", "hello"))]
    messages = LocalModelBridge._build_messages(
        "sys", json.loads(json.dumps(history)), "now",
        images=[{"mimeType": "image/png", "content": "QUJD"},
                {"mimeType": "application/pdf", "content": "QUJD", "save_only": True}])
    assert [(m.role, m.content) for m in messages] == [
        ("system", "sys"), ("user", "summary\n\nhi"), ("assistant", "hello"), ("user", "now")]
    assert messages[-1].content_parts == [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]
