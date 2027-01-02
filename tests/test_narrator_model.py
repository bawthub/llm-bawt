"""Which models can be Narrator, and how one is called (TASK-4751)."""
import asyncio
import json
from contextlib import nullcontext
from decimal import Decimal
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from llm_bawt import bots
from llm_bawt.calls import narrator_chat, pronouns
from llm_bawt.narrator.events import TextDelta, TurnEnded
from llm_bawt.prompts import text
from llm_bawt.service import background_clients
from llm_bawt.service.calls import narration
from llm_bawt.service.jobs import own_model
from llm_bawt.service.usage import background_spend, utility_usage
from llm_bawt.shared import reasoning_effort
from llm_bawt.utils.usage_call import collected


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


@pytest.mark.parametrize("path", ["live", "retell", "answer_once"])
@pytest.mark.parametrize("protocol", ["messages", "chat"])
def test_narrator_records_one_attributed_charge_and_usage_row(monkeypatch, path, protocol):
    model = "claude-haiku-test"
    access_path = "anthropic-api" if protocol == "messages" else "openrouter-chat"
    ref = f"{model}@{access_path}"
    answer = "Sam says the backup ran."
    pieces = ["Sam says ", "the backup ran."]
    if protocol == "messages":
        response = SimpleNamespace(id="message-1", usage={"input_tokens": 11, "output_tokens": 3,
                                   "cache_read_input_tokens": 20, "cache_creation_input_tokens": 7})
        stream = SimpleNamespace(text_stream=iter(pieces), get_final_message=lambda: response)
        raw = SimpleNamespace(messages=SimpleNamespace(stream=lambda **_: nullcontext(stream)))
        expected_tokens = (11, 20, 7, 3)
        expected_cost = Decimal("0.00003675")
    else:
        chunks = [SimpleNamespace(choices=[SimpleNamespace(delta=SimpleNamespace(content=piece))], usage=None)
                  for piece in pieces]
        chunks.append(SimpleNamespace(id="completion-1", choices=[], usage={"prompt_tokens": 31,
                                       "completion_tokens": 3, "prompt_tokens_details": {"cached_tokens": 20}}))
        raw = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=lambda **_: iter(chunks))))
        expected_tokens = (11, 20, 0, 3)
        expected_cost = Decimal("0.00002800")

    charges = []
    engine = SimpleNamespace(dialect=SimpleNamespace(name="postgresql"), begin=lambda: nullcontext(object()))
    definition = {"access_path": access_path, "model_key": model, "auth_mechanism": "api-key",
                  "pricing": {"input": 1, "output": 5, "cache_read": 0.1, "cache_write": 1.25}}
    observer = background_spend.BackgroundSpendRecorder(definition, engine_getter=lambda: engine)
    client = SimpleNamespace(client=raw, api_model=model, model=model, model_definition=definition,
                             _initial_token_param_key=lambda: "max_tokens", usage_observer=observer)
    monkeypatch.setattr(background_spend, "charge_ledger_entry", lambda _conn, **charge: charges.append(charge))
    monkeypatch.setattr(background_spend, "notify_in_transaction", lambda _conn: None)
    monkeypatch.setattr(utility_usage, "default_engine", lambda: None)
    bot = SimpleNamespace(name="Sam", slug="sam")
    monkeypatch.setattr(bots, "BotManager", lambda _: SimpleNamespace(get_bot=lambda _: bot, list_bots=lambda: [bot]))
    monkeypatch.setattr(narrator_chat, "chat_so_far", lambda *_a, **_kw: narrator_chat.ChatSoFar([]))
    monkeypatch.setattr(pronouns, "bot_pronouns", lambda _: {})
    monkeypatch.setattr(own_model, "known_user_name", lambda *_: "")
    monkeypatch.setattr(text, "prompt_text", lambda *_: "Be brief.")
    monkeypatch.setattr(narration, "_model_for", lambda *_: ref)
    monkeypatch.setattr(narration, "_client", lambda *_: client)
    monkeypatch.setattr(narration, "_memories", {})
    monkeypatch.setattr(narration, "request_user_id", AsyncMock(return_value="user"))
    service = SimpleNamespace(config=object())
    reply = "The backup ran. It took an hour. " * 20

    async def run():
        if path == "answer_once":
            return await narration.answer_once(service, "sam", "calls.screen", "What should I show?", seconds=5)
        if path == "retell":
            return await narration.retell(service, bot_id="sam", user_id="user", session_id=None,
                                          text=reply, pronoun="he", seconds=5)
        spoken = []
        request = SimpleNamespace(bot_id="sam", user="user", session_id=None, user_message_id=None,
                                  narrator_pronoun="he", messages=[{"role": "user", "content": "Did it run?"}])
        live = await narration.start_narration(service, request, lambda line, _told: spoken.append(line))
        live.feed(TextDelta(reply))
        live.feed(TurnEnded())
        await asyncio.wait_for(live.run(), 5)
        [line] = spoken
        return line

    with collected() as rows:
        assert asyncio.run(run()) == answer

    [charge] = charges
    assert (charge["source"], charge["path"], charge["cost"]) == ("maintenance", access_path, expected_cost)
    entry = json.loads(charge["usage_json"])
    assert (entry["job"], entry["bot_id"], entry["model"]) == ("narrator", "sam", model)
    [row] = rows
    assert (row["caller"], row["bot_id"], row["model"], row["cost_usd"], row["outcome"], row["estimated"]) == (
        "narrator", "sam", ref, expected_cost, "ok", False)
    for record in (entry, row):
        assert tuple(record[key] for key in utility_usage.TOKEN_KEYS) == expected_tokens
