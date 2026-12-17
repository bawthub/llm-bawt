"""Targeted tests for OpenAI client payload behavior."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from llm_bawt.clients.base import LLMClient
from llm_bawt.clients.openai_client import OpenAIClient
from llm_bawt.models.message import Message


@dataclass
class _ConfigStub:
    PLAIN_OUTPUT: bool = True
    NO_STREAM: bool = False
    TEMPERATURE: float = 0.8
    TOP_P: float = 0.95
    VERBOSE: bool = False
    LLAMA_CPP_N_CTX: int = 8192
    SYSTEM_MESSAGE: str = ""

    # TASK-609/615: effective_context_window / effective_max_tokens delegate to
    # the single catalog-driven budget authority (no env fields, no type
    # guessing). The stub returns fixed values so the client can size requests.
    def get_model_context_window(self, alias: str | None = None) -> int:
        return 128000

    def get_model_max_tokens(self, alias: str | None = None) -> int:
        return 4096


class _DummyClient(LLMClient):
    def query(self, messages: list[Message], plaintext_output: bool = False, **kwargs: Any) -> str:
        return ""

    def get_styling(self) -> tuple[str | None, str]:
        return None, "green"


def test_effective_context_window_treats_grok_as_large_context() -> None:
    client = _DummyClient(
        "grok-4-fast-non-reasoning",
        _ConfigStub(),
        model_definition={"type": "grok"},
    )
    assert client.effective_context_window == 128000


def test_query_respects_max_tokens_and_temperature_kwargs() -> None:
    client = OpenAIClient(
        model="grok-4-fast-non-reasoning",
        config=_ConfigStub(),
        base_url="http://localhost:9999",
        api_key="dummy",
        model_definition={"type": "grok"},
    )
    captured: dict[str, Any] = {}

    def _fake_chat_create(payload: dict[str, Any]):
        captured.update(payload)

        class _Usage:
            prompt_tokens = 1
            completion_tokens = 1
            total_tokens = 2

        class _Msg:
            content = "ok"

        class _Choice:
            message = _Msg()

        class _Completion:
            choices = [_Choice()]
            usage = _Usage()

        return _Completion()

    client._chat_create_with_fallback = _fake_chat_create  # type: ignore[method-assign]
    _ = client.query(
        [Message(role="user", content="hello")],
        stream=False,
        max_tokens=123,
        temperature=0.2,
        top_p=0.7,
    )
    assert captured["max_completion_tokens"] == 123
    assert captured["temperature"] == 0.2
    assert captured["top_p"] == 0.7


def test_query_with_tools_respects_max_tokens_kwargs() -> None:
    client = OpenAIClient(
        model="grok-4-fast-non-reasoning",
        config=_ConfigStub(),
        base_url="http://localhost:9999",
        api_key="dummy",
        model_definition={"type": "grok"},
    )
    captured: dict[str, Any] = {}

    def _fake_chat_create(payload: dict[str, Any]):
        captured.update(payload)

        class _Msg:
            content = "ok"
            tool_calls = []

        class _Choice:
            message = _Msg()

        class _Completion:
            choices = [_Choice()]

        return _Completion()

    client._chat_create_with_fallback = _fake_chat_create  # type: ignore[method-assign]
    _ = client.query_with_tools(
        [Message(role="user", content="hello")],
        tools_schema=[],
        max_tokens=222,
    )
    assert captured["max_completion_tokens"] == 222


def test_provider_sampling_rejection_retries_without_temperature_top_p() -> None:
    """TASK-3448: a 400 saying top_p is controlled by reasoning_effort retries without sampling params."""
    import httpx
    from openai import BadRequestError

    client = OpenAIClient(
        model="example/reasoning-model-3448",
        config=_ConfigStub(),
        base_url="http://localhost:9999",
        api_key="dummy",
    )
    calls: list[dict[str, Any]] = []
    body = {"error": {"message": "top_p is controlled by reasoning_effort for this model; omit it or use 1.0.", "code": 3051}}

    def _fake_create(payload: dict[str, Any]):
        calls.append(payload)
        if "top_p" in payload:
            response = httpx.Response(400, json=body, request=httpx.Request("POST", "http://x/v1"))
            raise BadRequestError(body["error"]["message"], response=response, body=body)
        return "ok"

    client._create_with_optional_usage = _fake_create  # type: ignore[method-assign]
    assert client._chat_create_with_fallback({"model": client.model, "max_tokens": 10, "temperature": 0.8, "top_p": 0.95}) == "ok"
    assert len(calls) == 2 and "temperature" not in calls[1] and "top_p" not in calls[1]
    # Remembered: later payloads skip temperature/top_p up front.
    assert client._model_supports_temperature_top_p() is False
    OpenAIClient._sampling_rejected_models.discard(client.model)
