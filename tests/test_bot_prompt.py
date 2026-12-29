"""Writing and changing a bot's system prompt with the maintenance model (TASK-3861)."""

from unittest.mock import MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from llm_bawt.prompts.bot_prompt import CHANGE_KEY, WRITE_KEY, BotPromptError, ModelReply, write_bot_prompt
from llm_bawt.prompts.registry import PromptResolver
from llm_bawt.service.routes import bot_prompt, llm
from llm_bawt.service.schemas import RawCompletionResponse


@pytest.fixture(autouse=True)
def shipped_prompts():
    resolver = PromptResolver.__new__(PromptResolver)
    resolver.store = MagicMock(engine=None)
    with patch("llm_bawt.prompts.registry.get_prompt_resolver", return_value=resolver):
        yield resolver


def _model(text, tokens=10):
    sent = []

    def complete(prompt, max_tokens):
        sent.append((prompt, max_tokens))
        return ModelReply(text=text, tokens=tokens, model="maint")

    return complete, sent


@pytest.mark.parametrize("key, slots", [(WRITE_KEY, {"name", "description"}), (CHANGE_KEY, {"prompt", "change"})])
def test_shipped_templates_validate(shipped_prompts, key, slots):
    body = shipped_prompts.resolve(key).body
    check = shipped_prompts.validate(key=key, body=body)
    assert check["valid"], check["errors"]
    assert set(check["placeholders"]) == slots


def test_a_description_is_written_into_a_prompt_with_the_bots_name():
    complete, sent = _model("  You are Garden Helper.\n")
    written = write_bot_prompt(" Help with {my} garden ", name="Garden Helper", complete=complete)
    assert written.text == "You are Garden Helper."
    assert "Help with {my} garden" in sent[0][0] and "Assistant's name: Garden Helper" in sent[0][0]
    write_bot_prompt("Help", complete=complete)
    assert "Assistant's name: not chosen yet" in sent[1][0]


def test_a_change_sends_the_whole_prompt_and_the_request():
    prompt = "You are Ada.\n\n- Keep {slots} as they are."
    complete, sent = _model("changed")
    assert write_bot_prompt(prompt, change="Be briefer", complete=complete).text == "changed"
    assert prompt in sent[0][0] and "Be briefer" in sent[0][0]


def test_only_a_fence_around_the_whole_reply_is_dropped():
    assert write_bot_prompt("x", complete=_model("```text\nYou are Ada.\n```")[0]).text == "You are Ada."
    inner = "Run:\n```\nmake\n```"
    assert write_bot_prompt("x", complete=_model(inner)[0]).text == inner
    two = "```\na\n```\nthen\n```\nb\n```"
    assert write_bot_prompt("x", complete=_model(two)[0]).text == two


def test_a_cut_off_or_empty_reply_is_refused():
    long_prompt = "word " * 4000
    complete, sent = _model("half a prom", tokens=10**6)
    with pytest.raises(BotPromptError, match="too long"):
        write_bot_prompt(long_prompt, change="Be briefer", complete=complete)
    assert sent[0][1] > len(long_prompt) // 4  # room for the whole prompt
    with pytest.raises(BotPromptError, match="empty"):
        write_bot_prompt("x", complete=_model("```\n\n```")[0])


def _client(module=bot_prompt):
    app = FastAPI()
    app.include_router(module.router)
    return TestClient(app)


def test_route_uses_the_maintenance_model_and_names_its_caller():
    done = RawCompletionResponse(content="You are Ada.", model="maint", tokens=5, elapsed_ms=1.0)
    with patch.object(bot_prompt, "complete_utility", return_value=done) as call, \
         patch.object(bot_prompt, "signed_bot", return_value="robin"):
        answer = _client().post("/v1/bots/prompt/write", json={"text": "Help me", "name": "Ada"})
    assert answer.json() == {"prompt": "You are Ada.", "model": "maint"}
    assert call.call_args.args[0].model is None
    assert call.call_args.kwargs == {"caller": "bot_prompt", "bot_id": "robin"}


@pytest.mark.parametrize("path, module, body", [
    ("/v1/bots/prompt/write", bot_prompt, {"text": "Help me"}),
    ("/v1/llm/complete", llm, {"prompt": "Help me"}),
])
def test_a_prompt_sent_from_the_app_names_the_bot_it_belongs_to(path, module, body):
    """A private bot's prompt goes only to a model that may see its chats (TASK-4773)."""
    done = RawCompletionResponse(content="You are Ada.", model="maint", tokens=5, elapsed_ms=1.0)
    for signed, serves in ((None, "ada"), ("robin", "robin")):
        with patch.object(module, "complete_utility", return_value=done) as call, \
             patch.object(module, "signed_bot", return_value=signed):
            assert _client(module).post(path, json={**body, "usage_bot_id": "ada"}).status_code == 200
        assert call.call_args.kwargs["bot_id"] == serves


@pytest.mark.parametrize("raised, status, words", [
    (HTTPException(500, "Raw completion failed (ref abc)"), 502, "isn't answering"),
    (HTTPException(503, "No maintenance model configured"), 503, "Choose one in Settings"),
    (HTTPException(422, "Configured model has no direct API client"), 422, "Choose another"),
])
def test_failures_say_why_in_plain_words(raised, status, words):
    with patch.object(bot_prompt, "complete_utility", side_effect=raised):
        answer = _client().post("/v1/bots/prompt/write", json={"text": "Help me"})
    assert answer.status_code == status and words in answer.json()["detail"]


@pytest.mark.parametrize("body", [{"text": "  "}, {"text": "x", "change": " "}, {"change": "x"}])
def test_blank_requests_never_reach_the_model(body):
    with patch.object(bot_prompt, "complete_utility") as call:
        assert _client().post("/v1/bots/prompt/write", json=body).status_code == 422
    call.assert_not_called()
