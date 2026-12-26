"""Plain-text client for Anthropic Messages endpoints (TASK-1726).

Serves app-side background calls (summaries, extraction, utility completions)
on any access path that speaks the Anthropic Messages protocol with an API key
or no auth: Anthropic API, OpenRouter, Moonshot, Z.AI, local Ollama/llama-server.
Subscription OAuth paths never reach this client (the background harness
rejects them in ``ProtocolCompatibility``).

Text only: no streaming, no tools. ``query_with_tools`` keeps the base
behavior (ignore tools, return text).
"""

from __future__ import annotations

import base64
import inspect
import logging
from typing import Any, List

from anthropic import Anthropic, BadRequestError

from .base import PROVIDER_MAX_RETRIES, LLMClient, provider_call
from .usage_hook import report_usage
from ..models.message import Message
from ..shared.openrouter_models import job_effort
from ..utils.config import Config

logger = logging.getLogger(__name__)

#: Local Messages servers ignore the key, but the SDK requires one.
_NO_AUTH_KEY = "not-needed"

#: The Messages API selects the 1M window with this beta header on the base
#: model id; the ``[1m]`` name suffix is a Claude Code CLI alias (TASK-1763).
CONTEXT_1M_BETA = "context-1m-2025-08-07"


def api_model_and_headers(model: str) -> tuple[str, dict[str, str]]:
    """Map a CLI ``<id>[1m]`` alias to the base id plus the 1M beta header."""
    from ..service.model_discovery import CLAUDE_CODE_1M_SUFFIX

    if model.endswith(CLAUDE_CODE_1M_SUFFIX):
        return model[: -len(CLAUDE_CODE_1M_SUFFIX)], {"anthropic-beta": CONTEXT_1M_BETA}
    return model, {}


class AnthropicMessagesClient(LLMClient):
    def __init__(
        self,
        model: str,
        config: Config,
        *,
        base_url: str,
        api_key: str | None,
        model_definition: dict | None = None,
    ):
        super().__init__(model, config, model_definition=model_definition)
        if not base_url:
            raise ValueError("Anthropic Messages endpoint has no base_url")
        self.base_url = base_url
        self.api_model, headers = api_model_and_headers(model)
        extra = {"default_headers": headers} if headers else {}
        self.client = Anthropic(api_key=api_key or _NO_AUTH_KEY, base_url=base_url,
                                max_retries=PROVIDER_MAX_RETRIES, **extra)
        self._rejected_fields: set[str] = set()

    # -- message conversion ------------------------------------------------
    @staticmethod
    def _image_block(part: dict) -> dict | None:
        image = part.get("image_url") or {}
        url = image.get("url") if isinstance(image, dict) else str(image)
        if not url:
            return None
        if url.startswith("data:") and ";base64," in url:
            header, data = url.split(",", 1)
            base64.b64decode(data, validate=True)  # reject a malformed payload here, not upstream
            return {"type": "image", "source": {
                "type": "base64", "media_type": header[5:].split(";", 1)[0], "data": data,
            }}
        return {"type": "image", "source": {"type": "url", "url": url}}

    @classmethod
    def _content(cls, content: Any) -> Any:
        if not isinstance(content, list):
            return content or ""
        blocks: list[dict] = []
        for part in content:
            if not isinstance(part, dict):
                continue
            if part.get("type") == "text":
                if part.get("text"):
                    blocks.append({"type": "text", "text": part["text"]})
            elif part.get("type") == "image_url":
                block = cls._image_block(part)
                if block:
                    blocks.append(block)
        return blocks

    def _prepare(self, messages: List[Message]) -> tuple[str | None, list[dict]]:
        """Split system text out (Messages takes it as a parameter) and merge
        consecutive same-role turns, which the protocol rejects."""
        system_parts: list[str] = []
        turns: list[dict] = []
        for msg in messages:
            api = msg.to_api_format()
            role = api["role"]
            if role == "system":
                if api.get("content"):
                    system_parts.append(str(api["content"]))
                continue
            role = "assistant" if role == "assistant" else "user"
            content = self._content(api.get("content"))
            if turns and turns[-1]["role"] == role:
                prev = turns[-1]["content"]
                as_blocks = lambda c: c if isinstance(c, list) else [{"type": "text", "text": c}]  # noqa: E731
                turns[-1]["content"] = as_blocks(prev) + as_blocks(content)
            else:
                turns.append({"role": role, "content": content})
        return ("\n\n".join(system_parts) or None), turns

    @staticmethod
    def _text(response: Any) -> str:
        return "".join(
            getattr(block, "text", "") for block in (response.content or [])
            if getattr(block, "type", None) == "text"
        ).strip()

    def _payload(self, messages: List[Message], *, max_tokens: int, optional: dict[str, Any]) -> dict:
        system, turns = self._prepare(messages)
        payload: dict[str, Any] = {"model": self.api_model, "max_tokens": int(max_tokens), "messages": turns}
        if system:
            payload["system"] = system
        payload.update(optional)
        return payload

    @staticmethod
    def _sdk_kwargs(create: Any, payload: dict[str, Any]) -> dict[str, Any]:
        """Keep the fields the installed SDK's ``create`` declares as typed
        kwargs and send the rest as ``extra_body``. anthropic 1.x dropped
        ``temperature`` from ``Messages.create`` while endpoints still accept it
        on the wire; a typed kwarg the SDK lacks raises ``TypeError`` before any
        request leaves (TASK-2298)."""
        params = inspect.signature(create).parameters
        if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
            return dict(payload)
        typed = {k: v for k, v in payload.items() if k in params}
        extra = {k: v for k, v in payload.items() if k not in params}
        if extra:
            typed["extra_body"] = {**(typed.get("extra_body") or {}), **extra}
        return typed

    def job_request_options(self, job: str, *, reasoning_effort: str | None = None) -> dict[str, Any]:
        """Reasoning effort ``none`` → Messages ``thinking: disabled`` (TASK-1726).

        Other efforts have no Messages shape that OpenAI-style effort maps to
        honored across access paths, so they keep the provider default.
        """
        if job_effort(self.model_definition, reasoning_effort) == "none":
            return {"thinking": {"type": "disabled"}}
        return {}

    def chat_request_options(self, conversation: str, *, reasoning_effort: str | None = None) -> dict[str, Any]:
        """``none`` turns thinking off; a level goes in ``output_config``."""
        if reasoning_effort == "none":
            return {"thinking": {"type": "disabled"}}
        return {"output_config": {"effort": reasoning_effort}} if reasoning_effort else {}

    # -- LLMClient ---------------------------------------------------------
    def query(self, messages: List[Message], plaintext_output: bool = False, **kwargs: Any) -> str:
        max_tokens = kwargs.get("max_tokens") or self.effective_max_tokens
        temperature = kwargs.get("temperature")
        if temperature is None:
            temperature = self.config.TEMPERATURE
        optional: dict[str, Any] = {"temperature": float(temperature)}
        if kwargs.get("thinking"):
            optional["thinking"] = kwargs["thinking"]
        with provider_call("Anthropic API"):
            return self._create(self.client, messages, max_tokens=max_tokens, optional=optional)

    def query_bounded(
        self, messages: List[Message], *, timeout_seconds: float,
        max_tokens: int, temperature: float = 0.0, thinking: dict | None = None,
        response_schema: dict | None = None,
    ) -> str:
        optional: dict[str, Any] = {"temperature": float(temperature)}
        if thinking:
            optional["thinking"] = thinking
        if response_schema and not self._schema_rejected:
            optional["output_config"] = {"format": {"type": "json_schema", "schema": response_schema}}
        with provider_call("Anthropic API"):
            return self._with_accepted_schema(
                lambda sent, seconds: self._create(
                    self.client.with_options(timeout=seconds, max_retries=0), messages,
                    max_tokens=max_tokens, optional=sent),
                optional, "output_config", timeout_seconds)

    @staticmethod
    def _rejected_field(error: BadRequestError, sent: dict[str, Any]) -> str | None:
        """The sent field the 400 is about: the one named first. A message can
        name others in passing ("`temperature` may only be set to 1 when
        thinking is enabled"), so the earliest mention wins, not dict order."""
        message = str(error).lower()
        # A model without effort levels names the effort, not the field it came in.
        words = {field: "effort" if field == "output_config" else field for field in sent}
        named = [(message.find(word), field) for field, word in words.items() if word in message]
        return min(named)[1] if named else None

    def _create(self, sdk: Any, messages: List[Message], *, max_tokens: int, optional: dict[str, Any]) -> str:
        """Send with the optional fields (``temperature``, ``thinking``) this
        endpoint hasn't rejected. A 400 naming one of them (current Claude
        models reject both) is retried without it and remembered for the
        client's lifetime, like ``OpenAIClient``; no model-name literals."""
        sent = {k: v for k, v in optional.items() if k not in self._rejected_fields}
        while True:
            try:
                response = sdk.messages.create(**self._sdk_kwargs(
                    sdk.messages.create, self._payload(messages, max_tokens=max_tokens, optional=sent)))
                break
            except BadRequestError as error:
                field = self._rejected_field(error, sent)
                if field is None:
                    raise
                logger.info("%s rejects %s; retrying without it", self.model, field)
                self._rejected_fields.add(field)
                sent.pop(field)
        report_usage(self, response)
        return self._text(response)
