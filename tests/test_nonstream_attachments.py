"""stream=false chat keeps the user's attachments, as streaming does (TASK-3828)."""

import asyncio
import base64
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.clients.agent_backend_client import AgentBackendClient
from llm_bawt.models.message import Message
from llm_bawt.service import chat_streaming, stream_request_attachments, turn_attachments
from llm_bawt.service.schemas import ChatMessage
from tests.test_nonstream_turn_execution import _isolate, _request, _service  # noqa: F401

PNG = base64.b64encode(b"png bytes").decode()
DATA_URL = f"data:image/png;base64,{PNG}"
INLINE = [{"type": "text", "text": "what is this?"},
          {"type": "image_url", "image_url": {"url": DATA_URL}}]


class _Store:
    def __init__(self):
        self.uploads = 0

    def stat(self, _asset_id):
        return SimpleNamespace(kind="image", filename="a.png", size_bytes=9, mime_type="image/png")

    def read_preview_as_data_url(self, _asset_id):
        return DATA_URL

    def read_variant(self, _asset_id, _variant):
        return b"original", "image/png"

    def upload(self, **_kwargs):
        self.uploads += 1
        return SimpleNamespace(id="ma_new")


@pytest.fixture
def store(monkeypatch):
    fake = _Store()
    monkeypatch.setattr(stream_request_attachments, "get_media_store", lambda: fake)
    monkeypatch.setattr(turn_attachments, "bot_is_private", lambda bot: bot == "secret")
    return fake


def _run(message, *, model_type="openai", bot="caid", backend=None):
    execute = Mock(return_value=["a robot"])
    service = _service(execute, model_type=model_type)
    llm = service._get_llm_bawt.return_value
    llm.client._backend_name = backend
    asyncio.run(service.chat_completion(
        _request().model_copy(update={"messages": [message], "bot_id": bot})))
    return llm.prepare_messages_for_query.call_args, execute.call_args


@pytest.mark.parametrize("message,asset", [
    (ChatMessage(role="user", content="what is this?", attachment_ids=["ma_1"]), "ma_1"),
    (ChatMessage(role="user", content=INLINE), "ma_new"),
    (ChatMessage(role="user", content="", attachment_ids=["ma_1"]), "ma_1"),
], ids=["asset-id", "inline", "image-only"])
def test_chat_bot_sees_and_keeps_the_image(store, message, asset):
    prepared, executed = _run(message)
    assert [(i["mimeType"], i["content"]) for i in prepared.kwargs["user_attachments"]] == [("image/png", PNG)]
    assert prepared.kwargs["attachments"] == [{"asset_id": asset, "kind": "image"}]
    assert "attachments" not in executed.kwargs  # agent bridges only


def test_private_bot_image_is_never_stored(store):
    prepared, _ = _run(ChatMessage(role="user", content=INLINE), bot="secret")
    assert prepared.kwargs["user_attachments"][0]["content"] == PNG
    assert store.uploads == 0
    assert prepared.kwargs["attachments"][0]["inline"] is True


def test_an_inline_image_in_a_private_session_is_never_stored(store, monkeypatch):
    monkeypatch.setattr(turn_attachments, "is_private_session", lambda sid: sid == "private-1")

    def resolve(session_id):
        request = _request().model_copy(update={
            "messages": [ChatMessage(role="user", content=INLINE)], "session_id": session_id})
        return asyncio.run(turn_attachments.TurnAttachments.resolve(
            request, client=SimpleNamespace(), bot_id="caid", user_id="operator", log=Mock()))

    private = resolve("private-1")
    assert private.images[0]["content"] == PNG and private.refs[0]["inline"] is True
    assert store.uploads == 0
    assert resolve("ordinary").refs == [{"asset_id": "ma_new", "kind": "image"}]


def test_text_turn_touches_neither_store_nor_tags(monkeypatch):
    def fail(*_a):
        raise AssertionError("text turn read attachment state")

    monkeypatch.setattr(stream_request_attachments, "get_media_store", fail)
    monkeypatch.setattr(turn_attachments, "bot_is_private", fail)
    prepared, _ = _run(ChatMessage(role="user", content="hello"))
    assert prepared.args[0] == "hello"
    assert prepared.kwargs["attachments"] is None


def test_agent_bot_gets_the_image_and_the_original_file(store, monkeypatch):
    monkeypatch.setattr(chat_streaming, "admit_ordinary_agent_turn", lambda *_a, **_k: None)
    _, executed = _run(
        ChatMessage(role="user", content="what is this?", attachment_ids=["ma_1"]),
        model_type="claude-code", backend="claude-code")
    inline, saved = executed.kwargs["attachments"]
    assert inline["content"] == PNG
    assert saved["save_only"] and base64.b64decode(saved["content"]) == b"original"


@pytest.mark.parametrize("text", ["look", ""])
def test_agent_query_hands_attachments_to_the_bridge(text):
    from llm_bawt.agent_backends.agent_bridge import AgentBridgeBackend

    seen = {}

    class Backend(AgentBridgeBackend):
        name = "fixture"

        def __init__(self):
            pass

        def stream_raw(self, prompt, config, attachments=None, trigger_message_id=None):
            seen.update(prompt=prompt, config=config, attachments=attachments)
            yield "ok"

        def get_last_stream_result(self):
            return None

    client = AgentBackendClient.__new__(AgentBackendClient)
    client._backend, client._bot_config = Backend(), {}
    client._with_turn_settings = lambda config: config
    sent = [{"mimeType": "image/png", "content": PNG}]
    assert client.query([Message(role="user", content=text)], attachments=sent) == "ok"
    assert seen["attachments"] == sent
    assert "attachments" not in seen["config"]
    assert seen["prompt"] == (text or "[The user sent attachments without text.]")
