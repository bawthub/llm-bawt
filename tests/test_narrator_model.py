"""Which models can be Narrator, and how one is called (TASK-4751)."""
from types import SimpleNamespace

import pytest

from llm_bawt.service import background_clients
from llm_bawt.service.calls import narration
from llm_bawt.shared import reasoning_effort


@pytest.fixture
def published(monkeypatch):
    levels = {"switchable": ("none", "low"), "always-thinks": ("low", "high"), "no-choice": ()}
    monkeypatch.setattr(reasoning_effort, "published_efforts", lambda _vendor, model: levels.get(model))


@pytest.mark.parametrize(("model", "protocol", "engine", "can"), [
    ("switchable", "anthropic-messages", None, True),
    ("switchable", "chat-completions", None, True),
    ("no-choice", "chat-completions", None, True),
    ("unlisted", "chat-completions", "ollama", True),
    ("always-thinks", "anthropic-messages", None, False),
    ("switchable", "responses", None, False),
    ("unlisted", "chat-completions", "vllm", False),
    ("unlisted-image", "chat-completions", None, False),
])
def test_only_models_that_can_answer_at_once_are_offered(published, model, protocol, engine, can):
    route = {"upstream_model_id": model, "protocol": protocol, "engine_kind": engine, "access_vendor": "acme"}
    assert narration.can_narrate(route) is can


@pytest.mark.parametrize(("vendor", "model", "sent"), [
    ("acme", "switchable", {"reasoning_effort": "none"}),
    ("acme", "unlisted", {}),  # it would refuse the field
    ("openrouter", "unlisted", {"extra_body": {"reasoning": {"enabled": False}}}),
])
def test_thinking_is_turned_off_the_way_each_provider_takes_it(published, vendor, model, sent):
    asked = {}

    def create(**fields):
        asked.update(fields)
        return iter(())

    client = SimpleNamespace(
        model=model, model_definition={"access_vendor": vendor}, _initial_token_param_key=lambda: "max_completion_tokens",
        client=SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create))))
    assert list(narration.model_stream(client, "Be brief.")([])) == []
    assert {key: asked[key] for key in ("reasoning_effort", "extra_body") if key in asked} == sent
    assert asked["max_completion_tokens"] == narration.MAX_TOKENS


def test_a_replaced_key_is_used_at_once_and_a_removed_one_never(monkeypatch):
    key = "first"

    def connected_key(*_):
        if key is None:
            raise background_clients.UnsupportedBackgroundModel("no connected API key")
        return key

    monkeypatch.setattr(narration, "_clients", {})
    monkeypatch.setattr(background_clients, "resolve_background_model", lambda *_: {"access_path": "acme"})
    monkeypatch.setattr(background_clients, "endpoint_api_key", connected_key)
    monkeypatch.setattr(background_clients, "build_background_client", lambda *_: (SimpleNamespace(key=key), "acme"))
    first = narration._client(None, "small@acme")
    assert first.key == "first" and narration._client(None, "small@acme") is first
    key = "second"
    assert narration._client(None, "small@acme").key == "second"
    key = None
    with pytest.raises(background_clients.UnsupportedBackgroundModel):
        narration._client(None, "small@acme")
    assert not narration._clients
