"""Streaming chat client for Anthropic Messages routes reached with a key (TASK-3175).

Lets a plain chat bot run on the Anthropic API, Z.AI, Moonshot, OpenRouter's
Messages surface or a local Messages server. Same contract as the other native
tool clients (``ResponsesClient``/``OpenAIClient``): ``stream_with_tools``
yields answer text as ``str``, model reasoning as ``{"event": "reasoning"}``
and, when the model calls tools, one ``{"tool_calls": [...], "content": ...}``.

Within a tool loop the assistant turn is replayed with its original blocks
(thinking with signature, text, tool_use): Messages models require their
thinking blocks back unchanged next to the tool results they led to.
Claude also ties each block to the system prompt, tools and messages before
it, so a tool loaded mid-reply invalidates the earlier ones (TASK-3952); the
kept blocks are then dropped and the request is sent again without them.
"""

from __future__ import annotations

import copy
import json
import logging
from collections import OrderedDict
from typing import Any, Iterator, List

from anthropic import BadRequestError

from .anthropic_messages_client import AnthropicMessagesClient
from .base import provider_call
from .usage_hook import ran_out_of_room, report_usage
from ..models.message import Message
from ..utils.provider_errors import TOOL_CUT_OFF_ERROR, ProviderError

logger = logging.getLogger(__name__)

#: Readable reasoning on current Claude models (their default display omits it).
THINKING = {"type": "adaptive", "display": "summarized"}
#: Thinking shares ``max_tokens`` with the answer; leave it room.
MIN_MAX_TOKENS = 16000
#: Tool-loop turns whose assistant blocks are kept for replay.
_REPLAY_LIMIT = 32
#: The 400 for a thinking block whose prefix (system, tools, earlier messages)
#: changed. It has no error code; Anthropic documents this phrase to match on.
_STALE_THINKING = "bound to a different conversation"
#: Label for a system note that arrives after the conversation started.
_NOTE_PREFIX = "[System note]\n"


def _anthropic_tools(tools_schema: list[dict[str, Any]] | None) -> list[dict[str, Any]]:
    """OpenAI function schemas -> Messages tool definitions."""
    tools: list[dict[str, Any]] = []
    for tool in tools_schema or []:
        fn = tool.get("function") if tool.get("type") == "function" else tool
        if not isinstance(fn, dict) or not fn.get("name"):
            continue
        schema = fn.get("parameters") or fn.get("input_schema") or {"type": "object", "properties": {}}
        entry = {"name": fn["name"], "input_schema": schema}
        if fn.get("description"):
            entry["description"] = fn["description"]
        tools.append(entry)
    return tools


def _tool_choice(choice: Any) -> dict[str, str] | None:
    """Only ``auto``/``none``: current models reject forced tool choice."""
    if choice in ("auto", "none"):
        return {"type": choice}
    return {"type": "auto"} if choice else None


def _param_block(block: Any) -> dict[str, Any]:
    """A response content block as the request param that replays it."""
    kind = getattr(block, "type", None)
    if kind == "thinking":
        return {"type": "thinking", "thinking": block.thinking, "signature": block.signature}
    if kind == "redacted_thinking":
        return {"type": "redacted_thinking", "data": block.data}
    if kind == "text":
        return {"type": "text", "text": block.text}
    if kind == "tool_use":
        return {"type": "tool_use", "id": block.id, "name": block.name, "input": block.input}
    return block.to_dict()


def _tool_input(arguments: Any) -> dict[str, Any]:
    if isinstance(arguments, dict):
        return arguments
    try:
        parsed = json.loads(arguments or "{}")
    except (TypeError, ValueError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


class AnthropicChatClient(AnthropicMessagesClient):
    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._replay: OrderedDict[tuple[str, ...], list[dict[str, Any]]] = OrderedDict()

    def supports_native_tools(self) -> bool:
        return True

    # -- request shape -----------------------------------------------------
    def _assistant_blocks(self, api: dict) -> list[dict[str, Any]] | str:
        calls = api.get("tool_calls") or []
        if not calls:
            return self._content(api.get("content"))
        key = tuple(str(c.get("id") or "") for c in calls)
        if key in self._replay:
            return copy.deepcopy(self._replay[key])
        blocks: list[dict[str, Any]] = []
        text = api.get("content")
        if isinstance(text, str) and text.strip():
            blocks.append({"type": "text", "text": text})
        for call in calls:
            fn = call.get("function") or {}
            blocks.append({
                "type": "tool_use", "id": call.get("id") or "",
                "name": fn.get("name") or "", "input": _tool_input(fn.get("arguments")),
            })
        return blocks

    def _chat_turns(self, messages: List[Message]) -> tuple[str | None, list[dict]]:
        """System prompt plus alternating turns, with tool calls as blocks.

        Leading system messages become the system prompt; a later one (tool
        loop guidance, summaries) rides the next user turn as a labelled note,
        which every Messages provider accepts.
        """
        system_parts: list[str] = []
        turns: list[dict] = []

        def add(role: str, content: Any) -> None:
            if content in ("", [], None):
                return
            if turns and turns[-1]["role"] == role:
                as_blocks = lambda c: c if isinstance(c, list) else [{"type": "text", "text": c}]  # noqa: E731
                turns[-1]["content"] = as_blocks(turns[-1]["content"]) + as_blocks(content)
            else:
                turns.append({"role": role, "content": content})

        for msg in messages:
            api = msg.to_api_format()
            role = api["role"]
            if role == "system":
                text = str(api.get("content") or "")
                if not text:
                    continue
                if turns:
                    add("user", [{"type": "text", "text": _NOTE_PREFIX + text}])
                else:
                    system_parts.append(text)
            elif role == "tool":
                block = {
                    "type": "tool_result", "tool_use_id": api.get("tool_call_id") or "",
                    "content": str(api.get("content") or ""),
                }
                if getattr(msg, "tool_error", False):
                    block["is_error"] = True
                add("user", [block])
            elif role == "assistant":
                add("assistant", self._assistant_blocks(api))
            else:
                add("user", self._content(api.get("content")))
        if turns and turns[0]["role"] != "user":
            turns.insert(0, {"role": "user", "content": "(earlier conversation)"})
        return ("\n\n".join(system_parts) or None), turns

    def _remember(self, final: Any, calls: list[dict]) -> None:
        key = tuple(c["id"] for c in calls)
        self._replay[key] = [_param_block(b) for b in final.content or []]
        while len(self._replay) > _REPLAY_LIMIT:
            self._replay.popitem(last=False)

    # -- streaming -----------------------------------------------------------
    def stream_with_tools(
        self,
        messages: List[Message],
        tools_schema: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = "auto",
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> Iterator[str | dict]:
        system, turns = self._chat_turns(messages)
        max_tokens = int(kwargs.get("max_tokens") or self.effective_max_tokens or 0)
        # A limit the model's catalog entry sets is one the provider enforces.
        if (self.config.resolve_model(self.model_alias, default={}) or {}).get("max_tokens") is None:
            max_tokens = max(max_tokens, MIN_MAX_TOKENS)
        payload: dict[str, Any] = {
            "model": self.api_model,
            "max_tokens": max_tokens,
            "messages": turns,
        }
        if system:
            payload["system"] = system
        tools = _anthropic_tools(tools_schema)
        if tools:
            payload["tools"] = tools
            choice = _tool_choice(tool_choice)
            if choice:
                payload["tool_choice"] = choice
        optional: dict[str, Any] = {"thinking": kwargs.get("thinking") or THINKING}
        if kwargs.get("output_config"):
            optional["output_config"] = kwargs["output_config"]
        for name in ("temperature", "top_p"):
            if kwargs.get(name) is not None:
                optional[name] = float(kwargs[name])
        if stop:
            optional["stop_sequences"] = [stop] if isinstance(stop, str) else list(stop)

        sent = {k: v for k, v in optional.items() if k not in self._rejected_fields}
        dropped_thinking = False
        while True:
            produced = False
            try:
                request = self._sdk_kwargs(self.client.messages.create, {**payload, **sent})
                with self.client.messages.stream(**request) as stream:
                    for event in stream:
                        if getattr(event, "type", "") != "content_block_delta":
                            continue
                        delta = event.delta
                        if delta.type == "text_delta" and delta.text:
                            produced = True
                            yield delta.text
                        elif delta.type == "thinking_delta" and delta.thinking:
                            produced = True
                            yield {"event": "reasoning", "text": delta.thinking}
                    final = stream.get_final_message()
                break
            except BadRequestError as error:
                # Checked first: this message names `thinking` too, but the
                # field is fine and must stay on.
                if _STALE_THINKING in str(error).lower() and not (produced or dropped_thinking):
                    logger.info("%s: conversation prefix changed; resending without earlier thinking", self.model)
                    dropped_thinking = True
                    # All of them: removing one from the middle invalidates the rest.
                    self._replay.clear()
                    payload["messages"] = self._chat_turns(messages)[1]
                    continue
                field = None if produced else self._rejected_field(error, sent)
                if field is None:
                    raise
                logger.info("%s rejects %s; retrying without it", self.model, field)
                self._rejected_fields.add(field)
                sent.pop(field)

        report_usage(self, final)
        if final.stop_reason != "tool_use":
            if ran_out_of_room() and any(b.type == "tool_use" for b in final.content or []):
                # Half a call never runs, and the reply must not look finished.
                raise ProviderError(TOOL_CUT_OFF_ERROR)
            return
        calls = [
            {"id": b.id, "type": "function",
             "function": {"name": b.name, "arguments": json.dumps(b.input or {})}}
            for b in final.content or [] if getattr(b, "type", None) == "tool_use"
        ]
        if calls:
            self._remember(final, calls)
            text = "".join(getattr(b, "text", "") for b in final.content if b.type == "text")
            yield {"tool_calls": calls, "content": text}

    def stream_raw(self, messages: List[Message], stop: list[str] | str | None = None, **kwargs: Any) -> Iterator[str | dict]:
        """Text and reasoning without tools (bots with tools off)."""
        for item in self.stream_with_tools(messages, tools_schema=None, stop=stop, **kwargs):
            if isinstance(item, str) or item.get("event") == "reasoning":
                yield item

    def query(self, messages: List[Message], plaintext_output: bool = False, **kwargs: Any) -> str:
        """Whole reply, streamed underneath so large ``max_tokens`` never times out."""
        kwargs.pop("stream", None)
        with provider_call("Anthropic API"):
            return "".join(i for i in self.stream_raw(messages, **kwargs) if isinstance(i, str))

    def query_with_tools(
        self,
        messages: List[Message],
        tools_schema: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = "auto",
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
        content, calls = "", []
        for item in self.stream_with_tools(messages, tools_schema, tool_choice, stop, **kwargs):
            if isinstance(item, str):
                content += item
            elif item.get("tool_calls"):
                calls = item["tool_calls"]
        return {"content": content, "tool_calls": calls}, None
