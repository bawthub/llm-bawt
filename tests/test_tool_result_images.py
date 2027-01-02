"""TASK-3956: pictures a tool returns reach a chat bot's model, and nothing else keeps them."""
from __future__ import annotations

import base64
import io
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image
from rich.console import Console

from agent_bridge.tool_results import payload_from_event
from llm_bawt.shared import openrouter_models
from llm_bawt.clients.anthropic_chat_client import AnthropicChatClient
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.clients.responses_client import ResponsesClient
from llm_bawt.integrations.bawthub_mcp.client import BawtHubMcpClient
from llm_bawt.delivery.images import definition_accepts_images, endpoint_accepts_images
from llm_bawt.models.message import Message
from llm_bawt.tools.formats import ToolFormat
from llm_bawt.tools.loop import ToolLoop
from llm_bawt.tools.result_images import drop_refused_images, images_message, stream_showing_images, take_images
from llm_bawt.tools.streaming import stream_with_tools
from llm_bawt.tools.tool_round import native_call, run_round

VISION = {"access_vendor": "anthropic"}
TEXT_ONLY = {"image_input": False}


def _png(size=(4, 4)):
    buffer = io.BytesIO()
    Image.new("RGB", size, "red").save(buffer, "PNG")
    return buffer.getvalue()


def _block(data=None, mime="image/png"):
    return SimpleNamespace(type="image", mime_type=mime,
                           data=base64.b64encode(_png() if data is None else data).decode())


def _call(*urls, name="playground_read"):
    rc = native_call({"id": "c1", "function": {"name": name, "arguments": "{}"}})
    rc.call.images.extend(urls)
    return rc


class Refused(Exception):
    status_code = 404

    def __str__(self):
        return "No endpoints found that support image input"


def test_mcp_result_splits_text_from_pictures():
    result = SimpleNamespace(content=[_block(), SimpleNamespace(type="text", text='{"id": "pg_1"}')])
    text, _ = BawtHubMcpClient._result_parts(result)
    images: list[str] = []
    assert BawtHubMcpClient._with_images(result, text, images) == '{"id": "pg_1"}'
    assert images[0].startswith("data:image/png;base64,")
    only = SimpleNamespace(content=[_block()])
    assert BawtHubMcpClient._with_images(only, "", []) == "[1 picture(s) returned]"


def test_large_pictures_shrink_and_damaged_ones_are_reported(monkeypatch):
    monkeypatch.setattr("llm_bawt.tools.result_images.MAX_PASS_BYTES", 10)
    images: list[str] = []
    note = take_images(SimpleNamespace(content=[_block(_png((3000, 1000))), _block(b"not a picture")]), images)
    assert "1 picture(s)" in note and len(images) == 1
    shown = Image.open(io.BytesIO(base64.b64decode(images[0].split(",", 1)[1])))
    assert shown.size[0] == 1568


def test_each_client_gets_the_picture_in_its_own_form():
    message = images_message([_call("data:image/png;base64,AAAA")], VISION)
    turn = [Message("user", "look"),
            Message("assistant", "", tool_calls=[{"id": "c1", "name": "playground_read", "arguments": "{}"}]),
            Message("tool", "text", tool_call_id="c1"), message]
    assert message.to_api_format()["content"][1]["image_url"]["url"].endswith("AAAA")
    messages_client = AnthropicChatClient.__new__(AnthropicChatClient)
    messages_client._replay = {}
    last = messages_client._chat_turns(turn)[1][-1]
    assert [block["type"] for block in last["content"]] == ["tool_result", "text", "image"]
    responses_client = ResponsesClient.__new__(ResponsesClient)
    responses_client.config = SimpleNamespace(SYSTEM_MESSAGE=None)
    items = responses_client._prepare_input(turn)[0]
    assert items[-1]["content"][1]["type"] == "input_image"


def test_text_only_model_gets_a_plain_notice():
    message = images_message([_call("data:image/png;base64,AAAA")], TEXT_ONLY)
    assert message.content_parts is None and "can't read images" in message.content
    assert images_message([_call()], VISION) is None


def test_a_refused_picture_is_asked_again_without_it():
    messages = [images_message([_call("data:image/png;base64,AAAA")], {})]
    asked = []

    def ask():
        asked.append(messages[0].content_parts)
        if messages[0].content_parts:
            raise Refused()
        yield "answer"

    assert list(stream_showing_images(ask, messages)) == ["answer"]
    assert asked[0] and asked[1] is None and "did not accept" in messages[0].content


def test_other_failures_are_not_swallowed():
    def ask():
        raise RuntimeError("image backend down")
        yield

    with pytest.raises(RuntimeError):
        list(stream_showing_images(ask, [images_message([_call("data:,")], {})]))
    with pytest.raises(Refused):  # no tool picture to drop
        list(stream_showing_images(Mock(side_effect=Refused()), [Message("user", "hi")]))


def _error(status, text):
    error = RuntimeError(text)
    error.status_code = status
    return error


@pytest.mark.parametrize("status,text,refused", [
    (400, "unknown variant `image_url`, expected `text`", True),
    (400, "Could not process image", True),
    (500, "image input is not supported - hint: you may need to provide the mmproj", True),
    (503, "vision backend temporarily unavailable", False),
    (500, "image worker crashed, contact support", False),
    (429, "image input is not supported on this tier", False),
    (404, "No endpoints found that support image input", True),
    (400, "Invalid content type. image_url is only supported by certain models.", True),
    (400, "This model does not support images", True),
    (400, "You uploaded an unsupported image. Please make sure your image is valid.", True),
    (400, "{'error': {'message': 'Could not process image'}}", True),
    (400, "maximum context length exceeded", False),
    (400, "Maximum context length exceeded (including image tokens)", False),
    (400, "Invalid max_tokens: image tokens exceed the limit", False),
    (400, "temperature is not supported for vision models", False),
    (400, "This model does not support image generation", False),
])
def test_only_a_clear_refusal_drops_the_picture(status, text, refused):
    messages = [images_message([_call("data:image/png;base64,AAAA")], {})]
    assert drop_refused_images(_error(status, text), messages) is refused
    assert bool(messages[0].content_parts) is not refused


@pytest.mark.parametrize("verbose", [True, False])
def test_request_diagnostics_never_show_the_picture(verbose, caplog, monkeypatch):
    client = OpenAIClient.__new__(OpenAIClient)
    client.config = SimpleNamespace(VERBOSE=verbose, NO_STREAM=False)
    client.console = Console(file=io.StringIO(), width=200)
    sent = []
    message = images_message([_call("data:image/png;base64,SECRETPIXELS")], VISION)
    payload = {"model": "m", "stream": False, "messages": [message.to_api_format()]}
    monkeypatch.setattr(client, "_build_query_payload", lambda *_a, **_k: payload)
    monkeypatch.setattr(client, "_print_verbose_params", lambda _p: None)
    monkeypatch.setattr(client, "_get_full_response", lambda _m, _o, p: sent.append(p) or "ok")
    with caplog.at_level("DEBUG"):
        assert client.query([message], stream=False) == "ok"
    printed = caplog.text + client.console.file.getvalue()
    assert "redacted" in printed and "SECRETPIXELS" not in printed
    assert "SECRETPIXELS" in str(sent[0])


def _fake_execute(call):
    call.images.append("data:image/png;base64,AAAA")
    return "<tool_result>details</tool_result>"


def test_non_stream_loop_shows_the_picture_and_records_only_text():
    loop = ToolLoop(user_id="test_user", tool_format=ToolFormat.NATIVE_OPENAI)
    loop.executor = Mock()
    loop.executor.execute.side_effect = _fake_execute
    loop.executor.is_read_only.return_value = True
    loop.executor.restore_loaded_tools.return_value = []
    loop.executor.mcp_tool_definitions.return_value = []
    seen = []
    replies = iter([("", [{"id": "c1", "function": {"name": "playground_read", "arguments": "{}"}}]),
                    ("a red square", [])])
    client = Mock(model_definition=VISION)
    client.query_with_tools.side_effect = lambda msgs, **_k: seen.append(list(msgs)) or next(replies)
    assert loop.run([Message("user", "look")], client) == "a red square"
    assert [m.role for m in seen[1]] == ["user", "assistant", "tool", "user"]
    assert seen[1][-1].content_parts
    assert "base64" not in loop.get_tool_context_summary() + str(loop.get_tool_call_details())
    assert "came with 1 picture(s)" in loop.get_tool_context_summary()


def test_a_text_format_turn_remembers_it_was_shown_a_picture():
    loop = ToolLoop(user_id="test_user", tool_format=ToolFormat.REACT)
    loop.executor = Mock()
    loop.executor.execute.side_effect = _fake_execute
    loop.executor.is_read_only.return_value = True
    loop.executor.restore_loaded_tools.return_value = []
    client = Mock(model_definition=VISION)
    client.query.side_effect = ["Action: playground_read\nAction Input: {}", "Final Answer: a red square"]
    assert loop.run([Message("user", "look")], client) == "a red square"
    assert "came with 1 picture(s)" in loop.get_tool_context_summary()


def test_react_stream_shows_the_picture_and_events_carry_only_text(monkeypatch):
    monkeypatch.setattr("llm_bawt.tools.streaming.ToolExecutor.execute",
                        lambda self, call: _fake_execute(call))
    seen = []

    def stream_fn(msgs, _stops):
        seen.append(list(msgs))
        yield ("Action: playground_read\nAction Input: {}" if len(seen) == 1
               else "Final Answer: a red square on white")

    items = list(stream_with_tools([Message("user", "look")], stream_fn, user_id="test_user",
                                   emit_tool_events=True, model_definition=VISION))
    assert seen[1][-1].content_parts
    assert "base64" not in str(items) and "red square" in items[-1]


def test_openrouter_list_answers_per_model(monkeypatch):
    monkeypatch.setattr(openrouter_models, "_models", {})
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    fetch = Mock(return_value={
        "a/sees": openrouter_models.PublishedModel(True),
        "openai/words": openrouter_models.PublishedModel(False)})
    monkeypatch.setattr(openrouter_models, "_fetch", fetch)

    def definition(model):
        return {"access_vendor": "openrouter", "upstream_model_id": model}

    assert definition_accepts_images(definition("a/sees:nitro")) is True
    assert definition_accepts_images(definition("openai/words")) is False
    assert definition_accepts_images(definition("a/new")) is None
    assert definition_accepts_images({**definition("a/sees"), "image_input": False}) is False
    endpoint = SimpleNamespace(serving_config={}, model=SimpleNamespace(vendor="openai"),
                               access_path=SimpleNamespace(vendor="openrouter"),
                               upstream_model_id="openai/words")
    assert endpoint_accepts_images(endpoint) is False
    fetch.assert_called_once()


def test_unreachable_openrouter_list_is_unknown(monkeypatch):
    monkeypatch.setattr(openrouter_models, "_models", {})
    monkeypatch.setattr(openrouter_models, "_refresh_at", float("-inf"))
    monkeypatch.setattr(openrouter_models, "_fetch", Mock(side_effect=OSError()))
    assert openrouter_models.openrouter_accepts_images("a/sees") is None


def test_the_saved_call_counts_its_pictures_and_keeps_its_text_clean():
    def execute(call):
        if call.name == "look":
            call.images.append("data:image/png;base64,AAAA")
        return f'<tool_result name="{call.name}">\n{{"id": 1}}\n</tool_result>'

    calls = [native_call({"id": name, "function": {"name": name, "arguments": "{}"}}) for name in ("look", "clock")]
    looked, clock = [event for event in run_round(SimpleNamespace(execute=execute), calls)
                     if event["event"] == "tool_result"]
    saved = payload_from_event(looked["tool_result_payload"], looked["result"])
    assert saved.media_blocks == 1 and saved.content.strip() == '{"id": 1}' and "base64" not in str(looked)
    assert "tool_result_payload" not in clock
