"""OpenAI-compatible API client.

Supports OpenAI API and any OpenAI-compatible endpoint (llama.cpp server, vLLM, Ollama, etc.)
"""

from __future__ import annotations

import json
import httpx
from openai import OpenAI, OpenAIError
from typing import List, Iterator, Any
from rich.json import JSON
from rich.rule import Rule
from ..clients.base import PROVIDER_MAX_RETRIES, LLMClient, api_error_text as _api_error_text
from .usage_hook import report_usage
from .reasoning_stream import StreamedReasoning
from ..utils.config import Config
from ..utils.provider_errors import ProviderErrorText
from ..models.message import Message
from ..prompt_text import system_message
from ..tools.formats.dsml import (
    START_RE as DSML_START_RE,
    held_suffix_start as dsml_held_suffix_start,
    parse_dsml_tool_calls,
)
import logging
from llm_bawt.settings_locations import MODELS_SETTINGS

logger = logging.getLogger(__name__)


class _ConnectReportingTransport(httpx.HTTPTransport):
    """Reports a failed connect to the Ollama health tracker (TASK-2105 S3), so
    a chat that can't reach the server marks it offline without waiting for
    the next probe. The error still propagates unchanged."""

    def __init__(self, base_url: str, **kwargs):
        super().__init__(**kwargs)
        self._base_url = base_url

    def handle_request(self, request):
        try:
            return super().handle_request(request)
        except httpx.ConnectError as error:
            from ..service.providers.ollama import report_unreachable

            try:
                report_unreachable(self._base_url, error)
            except Exception:  # noqa: BLE001 — never mask the request error
                logger.debug("ollama unreachable report failed", exc_info=True)
            raise


def _reporting_http_client(base_url: str) -> httpx.Client:
    # TASK-2339: a plain httpx.Client, not openai.DefaultHttpxClient. From
    # openai 3 that class is an httpx2.Client, and an httpx transport inside it
    # fails every request with a bare AssertionError (incompatible request
    # stream). The SDK accepts a plain httpx client; mirror its defaults.
    return httpx.Client(
        transport=_ConnectReportingTransport(
            base_url, limits=httpx.Limits(max_connections=1000, max_keepalive_connections=100)),
        timeout=httpx.Timeout(600.0, connect=5.0),
        follow_redirects=True,
    )


class OpenAIClient(LLMClient):
    """Client for OpenAI API and OpenAI-compatible endpoints.
    
    Supports:
    - OpenAI API (default)
    - OpenAI-compatible endpoints (llama.cpp server, vLLM, Ollama, etc.)
      via base_url parameter
    """
    SUPPORTS_STREAMING = True

    def __init__(self, model: str, config: Config, base_url: str | None = None, api_key: str | None = None, model_definition: dict | None = None):
        """Initialize OpenAI client.
        
        Args:
            model: Model name/ID
            config: Application config
            base_url: Optional custom API endpoint for OpenAI-compatible servers
            api_key: Optional explicit API key (otherwise the stored OpenAI connection)
            model_definition: Optional model definition dict from models.yaml
        """
        super().__init__(model, config, model_definition=model_definition)
        self.base_url = base_url
        self.api_key = api_key or self._get_api_key()

        # For custom endpoints, API key is optional (many local servers don't need it)
        if not self.api_key and not base_url:
            raise ValueError(
                "OpenAI API key not found. Connect the OpenAI API provider in "
                f"the UI ({MODELS_SETTINGS})."
            )
        
        # Use dummy key for local servers if none provided
        effective_key = self.api_key or "not-needed"
        
        if base_url:
            self.client = OpenAI(api_key=effective_key, base_url=base_url,
                                 http_client=_reporting_http_client(base_url),
                                 max_retries=PROVIDER_MAX_RETRIES)
            logger.debug(f"OpenAI client using custom endpoint: {base_url}")
        else:
            self.client = OpenAI(api_key=effective_key, max_retries=PROVIDER_MAX_RETRIES)

    def _get_api_key(self) -> str | None:
        """The encrypted OpenAI connection, without deployment env fallback."""
        from ..service.providers.api_key import resolve_api_key

        return resolve_api_key(self.config, "openai-api")

    def supports_native_tools(self) -> bool:
        return True

    # Models whose provider rejected temperature/top_p this process (TASK-3448),
    # so later turns skip the failed first call.
    _sampling_rejected_models: set[str] = set()

    @staticmethod
    def _is_sampling_param_rejection(msg: str) -> bool:
        """A provider 400 saying temperature/top_p aren't allowed for this model."""
        if "temperature" not in msg and "top_p" not in msg:
            return False
        return any(phrase in msg for phrase in (
            "unsupported", "not supported", "does not support", "not allowed",
            "controlled by", "omit it", "only the default", "only supports",
        ))

    def _model_supports_temperature_top_p(self) -> bool:
        """Check if the model supports temperature and top_p parameters."""
        if self.model in self._sampling_rejected_models:
            return False
        unsupported_patterns = (
            "-chat-latest",
            "-search-preview",
            "-audio-preview",
        )
        unsupported_prefixes = ("o1", "o3", "o4")
        
        for pattern in unsupported_patterns:
            if pattern in self.model:
                return False
        if self.model.startswith(unsupported_prefixes):
            return False
        return True

    def _model_requires_max_completion_tokens(self) -> bool:
        """Check if the model requires max_completion_tokens instead of max_tokens."""
        legacy_models = (
            "gpt-3.5-turbo",
            "gpt-4-turbo",
            "gpt-4-0314",
            "gpt-4-0613",
            "gpt-4-32k",
        )
        if self.model in legacy_models or self.model == "gpt-4":
            return False
        if self.model.startswith(("gpt-3.5-", "gpt-4-turbo-", "gpt-4-32k-")):
            return False
        return True

    _TOKEN_PARAM_CANDIDATES = ("max_tokens", "max_completion_tokens", "max_output_tokens")

    def _initial_token_param_key(self) -> str:
        if self._model_requires_max_completion_tokens():
            return "max_completion_tokens"
        return "max_tokens"

    def _set_token_param(self, payload: dict, key: str, value: int) -> dict:
        for k in self._TOKEN_PARAM_CANDIDATES:
            payload.pop(k, None)
        payload[key] = value
        return payload

    def _print_verbose_params(self, payload: dict) -> None:
        token_key = next((k for k in self._TOKEN_PARAM_CANDIDATES if k in payload), None)
        token_info = f"{token_key}={payload[token_key]}" if token_key else "max_tokens=N/A"
        temp_info = f"temp={payload.get('temperature', 'N/A')}" if 'temperature' in payload else "temp=N/A"
        top_p_info = f"top_p={payload.get('top_p', 'N/A')}" if 'top_p' in payload else "top_p=N/A"
        self.console.print(f"[dim]Params:[/dim] [italic]{token_info}, {temp_info}, {top_p_info}, stream={payload['stream']}[/italic]")

    def _chat_create_with_fallback(self, payload: dict):
        """Call chat.completions.create with fallback across token param names."""
        if payload.get("stream"):
            payload = {**payload, "stream_options": {"include_usage": True}}
        current_key = next((k for k in self._TOKEN_PARAM_CANDIDATES if k in payload), self._initial_token_param_key())
        current_val = payload.get(current_key, self.effective_max_tokens)
        keys_to_try = [current_key] + [k for k in self._TOKEN_PARAM_CANDIDATES if k != current_key]

        last_err: Exception | None = None
        for key in keys_to_try:
            try_payload = dict(payload)
            self._set_token_param(try_payload, key, int(current_val))
            attempted_without_temp_top_p = False
            try:
                return self._create_with_optional_usage(try_payload)
            except httpx.HTTPStatusError as e:
                self._log_http_error(e, try_payload)
                body = ""
                if getattr(e, "response", None) is not None:
                    try:
                        body = e.response.text.lower()
                    except Exception:
                        body = ""
                if "unsupported parameter" in body and any(
                    k in body for k in ("max_tokens", "max_completion_tokens", "max_output_tokens")
                ):
                    last_err = e
                    continue
                if self._is_sampling_param_rejection(body) and ("temperature" in try_payload or "top_p" in try_payload):
                    self._sampling_rejected_models.add(self.model)
                    try:
                        return self._create_with_optional_usage(self._without_sampling(try_payload))
                    except Exception as e2:
                        last_err = e2
                        break
                last_err = e
                break
            except OpenAIError as e:
                self._log_openai_error(e, try_payload)
                msg = _api_error_text(e).lower()  # TASK-2339: openai 3 drops non-OpenAI bodies from str()
                if ("unsupported parameter" in msg and any(k in msg for k in ("max_tokens", "max_completion_tokens", "max_output_tokens"))) or (
                    "invalid_request_error" in msg and "token" in msg
                ):
                    last_err = e
                    continue
                if self._is_sampling_param_rejection(msg):
                    if not attempted_without_temp_top_p:
                        self._sampling_rejected_models.add(self.model)
                        try_payload_no_temp = self._without_sampling(try_payload)
                        attempted_without_temp_top_p = True
                        try:
                            return self._create_with_optional_usage(try_payload_no_temp)
                        except OpenAIError as e2:
                            m2 = _api_error_text(e2).lower()
                            if ("unsupported parameter" in m2 and any(k in m2 for k in ("max_tokens", "max_completion_tokens", "max_output_tokens"))):
                                last_err = e2
                                continue
                            last_err = e2
                            break
                        except Exception as e2:
                            last_err = e2
                            break
                    last_err = e
                    break
                raise
            except Exception as e:
                self._log_openai_error(e, try_payload)
                last_err = e
                break
        if last_err:
            raise last_err

    @staticmethod
    def _without_sampling(payload: dict) -> dict:
        return {k: v for k, v in payload.items() if k not in ("temperature", "top_p")}

    def _create_with_optional_usage(self, payload: dict):
        try:
            return self.client.chat.completions.create(**payload)
        except (OpenAIError, httpx.HTTPStatusError) as error:
            message = str(error).lower()
            if "stream_options" not in payload or not any(
                field in message for field in ("stream_options", "include_usage")
            ) or not any(word in message for word in ("unsupported", "not supported", "unrecognized", "unknown", "extra")):
                raise
            # Compatibility only: no usage from this endpoint remains unknown.
            return self.client.chat.completions.create(**{
                key: value for key, value in payload.items() if key != "stream_options"
            })

    def _usage_chunks(self, stream: Iterator) -> Iterator:
        """Observe one completed invocation, including usage-only empty choices."""
        measured = None
        try:
            for chunk in stream:
                if getattr(chunk, "usage", None) is not None:
                    measured = chunk
                yield chunk
        finally:
            report_usage(self, measured if measured is not None else {"usage": {}})

    @staticmethod
    def _as_int(value: Any, default: int) -> int:
        try:
            return int(value)
        except (TypeError, ValueError):
            return default

    @staticmethod
    def _as_float(value: Any, default: float) -> float:
        try:
            return float(value)
        except (TypeError, ValueError):
            return default

    def _log_http_error(self, err: httpx.HTTPStatusError, payload: dict) -> None:
        response = getattr(err, "response", None)
        status = response.status_code if response is not None else "unknown"
        body = ""
        if response is not None:
            try:
                body = response.text
            except Exception:
                body = "<unreadable response body>"
        if body and len(body) > 2000:
            body = body[:2000] + "...(truncated)"
        logger.error(
            "OpenAI HTTP %s for %s. Response body: %s",
            status,
            getattr(response, "url", "unknown"),
            body or "<empty>",
        )

    def _log_openai_error(self, err: Exception, payload: dict) -> None:
        response = getattr(err, "response", None) or getattr(err, "http_response", None)
        status = getattr(response, "status_code", "unknown") if response is not None else "unknown"
        body = ""
        if response is not None:
            try:
                body = response.text
            except Exception:
                body = "<unreadable response body>"
        if body and len(body) > 2000:
            body = body[:2000] + "...(truncated)"
        if body:
            logger.error(
                "OpenAI error (status=%s). Response body: %s",
                status,
                body,
            )

    def _is_stream_disconnect_error(self, err: Exception) -> bool:
        """Detect transport-level stream disconnects from OpenAI-compatible backends."""
        seen: set[int] = set()
        current: Exception | None = err
        while current is not None and id(current) not in seen:
            seen.add(id(current))
            msg = str(current).lower()
            if (
                "incomplete chunked read" in msg
                or "peer closed connection without sending complete message body" in msg
                or current.__class__.__name__ == "RemoteProtocolError"
            ):
                return True
            next_exc = getattr(current, "__cause__", None) or getattr(current, "__context__", None)
            current = next_exc if isinstance(next_exc, Exception) else None
        return False

    def stream_raw(self, messages: List[Message], stop: list[str] | str | None = None, **kwargs) -> Iterator[str]:
        """Stream raw text chunks from OpenAI API without console formatting."""
        api_messages = self._prepare_api_messages(messages)
        payload = {
            "model": self.model,
            "messages": api_messages,
            "stream": True,
        }
        if stop:
            payload["stop"] = stop

        max_tokens = self._as_int(kwargs.get("max_tokens"), self.effective_max_tokens)
        token_key = self._initial_token_param_key()
        self._set_token_param(payload, token_key, max_tokens)

        if self._model_supports_temperature_top_p():
            payload["temperature"] = self._as_float(kwargs.get("temperature"), self.config.TEMPERATURE)
            payload["top_p"] = self._as_float(kwargs.get("top_p"), self.config.TOP_P)

        try:
            stream = self._chat_create_with_fallback(payload)
            yield from self._iterate_openai_chunks(stream)
        except Exception as e:
            logger.error(f"Error during OpenAI streaming: {e}")
            raise

    def stream_with_tools(
        self,
        messages: List[Message],
        tools_schema: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = "auto",
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> Iterator[str | dict]:
        """Stream response with native tool support.

        Yields:
            - str: Content chunks as they arrive
            - dict: Tool calls dict {"tool_calls": [...]} when stream ends with tool calls

        If the model responds with text only, yields content chunks.
        If the model calls tools, yields nothing (tool calls returned at end as dict).
        """
        api_messages = self._prepare_api_messages(messages)
        payload = {
            "model": self.model,
            "messages": api_messages,
            "stream": True,
        }
        if stop:
            payload["stop"] = stop
        if tools_schema:
            payload["tools"] = tools_schema
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        max_tokens = self._as_int(kwargs.get("max_tokens"), self.effective_max_tokens)
        token_key = self._initial_token_param_key()
        self._set_token_param(payload, token_key, max_tokens)

        if self._model_supports_temperature_top_p():
            payload["temperature"] = self._as_float(kwargs.get("temperature"), self.config.TEMPERATURE)
            payload["top_p"] = self._as_float(kwargs.get("top_p"), self.config.TOP_P)

        yielded_any_content = False
        try:
            stream = self._chat_create_with_fallback(payload)

            # Accumulate tool calls from stream
            tool_calls_acc: dict[int, dict] = {}  # index -> {id, function: {name, arguments}}
            content_buffer = ""
            # DeepSeek DSML tool calls that the provider left in the text
            # (TASK-3471): hold a possible tag start back, and once a tag
            # opens stop streaming and parse the rest at the end.
            pending = ""
            dsml_text: str | None = None
            reasoning = StreamedReasoning()

            finish_reason = None
            for chunk in self._usage_chunks(stream):
                if chunk.choices and getattr(chunk.choices[0], "finish_reason", None):
                    finish_reason = chunk.choices[0].finish_reason
                delta = chunk.choices[0].delta if chunk.choices else None
                if not delta:
                    continue

                # TASK-3483: show reasoning and keep it for the continuation.
                thought = reasoning.add(delta)
                if thought:
                    yield {"event": "reasoning", "text": thought}

                # Handle content
                if delta.content:
                    if dsml_text is not None:
                        dsml_text += delta.content
                    else:
                        pending += delta.content
                        start = DSML_START_RE.search(pending)
                        if start:
                            dsml_text = pending[start.start():]
                            visible, pending = pending[: start.start()], ""
                        else:
                            cut = dsml_held_suffix_start(pending)
                            visible, pending = pending[:cut], pending[cut:]
                        if visible:
                            content_buffer += visible
                            yielded_any_content = True
                            yield visible

                # Handle tool calls (accumulated across chunks)
                if delta.tool_calls:
                    for tc_delta in delta.tool_calls:
                        idx = tc_delta.index
                        if idx not in tool_calls_acc:
                            tool_calls_acc[idx] = {
                                "id": tc_delta.id or "",
                                "type": "function",
                                "function": {"name": "", "arguments": ""},
                            }
                        if tc_delta.id:
                            tool_calls_acc[idx]["id"] = tc_delta.id
                        if tc_delta.function:
                            if tc_delta.function.name:
                                tool_calls_acc[idx]["function"]["name"] = tc_delta.function.name
                            if tc_delta.function.arguments:
                                tool_calls_acc[idx]["function"]["arguments"] += tc_delta.function.arguments

            tail = pending
            if dsml_text is not None:
                dsml_calls, leftover = parse_dsml_tool_calls(dsml_text)
                if dsml_calls:
                    logger.warning(
                        "Model '%s' wrote %d tool call(s) as DSML text; running them as tool calls",
                        self.model, len(dsml_calls),
                    )
                    for call in dsml_calls:
                        tool_calls_acc[len(tool_calls_acc) + 1000] = call
                    tail += leftover
                else:
                    tail += dsml_text
            if tail:
                content_buffer += tail
                yielded_any_content = True
                yield tail

            # If we accumulated tool calls, yield them as final item
            if tool_calls_acc:
                sorted_calls = [tool_calls_acc[i] for i in sorted(tool_calls_acc.keys())]
                calls_item = {"tool_calls": sorted_calls, "content": content_buffer}
                if reasoning.fields():
                    calls_item["reasoning_fields"] = reasoning.fields()
                if finish_reason == "length":
                    # Cut off at the output limit: the last call's arguments
                    # are incomplete, so none of them may run.
                    calls_item["truncated"] = True
                yield calls_item

        except Exception as e:
            if self._is_stream_disconnect_error(e):
                logger.warning("Streaming with tools disconnected for model '%s': %s", self.model, e)
                # If nothing was emitted yet, fall back to non-streaming once.
                if not yielded_any_content:
                    try:
                        result, _ = self.query_with_tools(
                            messages=messages,
                            tools_schema=tools_schema,
                            tool_choice=tool_choice,
                            stop=stop,
                        )
                        content = result.get("content", "")
                        if content:
                            yield content
                        tool_calls = result.get("tool_calls") or []
                        if tool_calls:
                            yield {"tool_calls": tool_calls, "content": content}
                        return
                    except Exception as fallback_err:
                        logger.error(
                            "Non-streaming fallback after stream disconnect failed for model '%s': %s",
                            self.model,
                            fallback_err,
                        )
                        raise
                raise
            logger.error(f"Error during OpenAI streaming with tools: {e}")
            raise

    def _build_query_payload(
        self, messages: List[Message], *, stream: bool,
        stop: list[str] | str | None = None, **kwargs,
    ) -> dict:
        payload = {
            "model": self.model,
            "messages": self._prepare_api_messages(messages),
            "stream": stream,
        }
        if stop:
            payload["stop"] = stop
        response_format = kwargs.get("response_format")
        if response_format is not None:
            payload["response_format"] = response_format
        max_tokens = self._as_int(kwargs.get("max_tokens"), self.effective_max_tokens)
        token_key = self._initial_token_param_key()
        self._set_token_param(payload, token_key, max_tokens)

        if self._model_supports_temperature_top_p():
            payload["temperature"] = self._as_float(kwargs.get("temperature"), self.config.TEMPERATURE)
            payload["top_p"] = self._as_float(kwargs.get("top_p"), self.config.TOP_P)
        reasoning = kwargs.get("reasoning")
        if isinstance(reasoning, dict) and reasoning:
            payload["extra_body"] = {"reasoning": reasoning}

        return payload

    def job_request_options(self, job: str, *, reasoning_effort: str | None = None) -> dict[str, Any]:
        """OpenRouter's ``reasoning`` object for ``maintenance_reasoning_effort`` (TASK-3470).

        Without it a reasoning model behind OpenRouter's chat route thinks by
        default and can spend a small job cap (a 64-token title) before any
        text. Other chat-completions servers have no shared knob, so they keep
        the provider default.
        """
        if reasoning_effort and self.model_definition.get("access_vendor") == "openrouter":
            return {"reasoning": {"effort": reasoning_effort}}
        return {}

    def query_bounded(
        self, messages: List[Message], *, timeout_seconds: float,
        max_tokens: int, temperature: float = 0.0, **job_options: Any,
    ) -> str:
        payload = self._build_query_payload(
            messages, stream=False, max_tokens=max_tokens, temperature=temperature,
            reasoning=job_options.get("reasoning"),
        )
        # Recall never retries token/temperature compatibility errors: each
        # request is one transport-bounded call, without mutating a pooled client.
        bounded = self.client.with_options(timeout=timeout_seconds, max_retries=0)
        completion = bounded.chat.completions.create(**payload)
        report_usage(self, completion)
        return (completion.choices[0].message.content or "").strip()

    def query(self, messages: List[Message], plaintext_output: bool = False, stream: bool = True, stop: list[str] | str | None = None, **kwargs) -> str:
        """Query OpenAI API with full message history."""
        should_stream = stream and not self.config.NO_STREAM
        payload = self._build_query_payload(messages, stream=should_stream, stop=stop, **kwargs)
        api_messages = payload["messages"]
        if self.config.VERBOSE or logger.isEnabledFor(logging.DEBUG):
            from ..service.logging import redact_image_data
            shown = redact_image_data(payload)
        if self.config.VERBOSE:
            self.console.print(Rule("Querying OpenAI API", style="green"))
            self._print_verbose_params(payload)
            self.console.print(Rule("Request Payload", style="dim blue"))
            try:
                payload_str = json.dumps(shown, indent=2)
                self.console.print(JSON(payload_str))
            except TypeError as e:
                logger.error(f"Could not serialize payload for Rich JSON printing: {e}")
                import pprint
                self.console.print(pprint.pformat(shown))
            self.console.print(Rule(style="green"))
        elif logger.isEnabledFor(logging.DEBUG):
            logger.debug(f"OpenAI Request Payload: {json.dumps(shown)}")

        if should_stream:
            response = self._stream_response(api_messages, plaintext_output, payload)
        else:
            response = self._get_full_response(api_messages, plaintext_output, payload)

        if self.config.VERBOSE:
            self.console.print(Rule(style="green"))

        return response

    def query_with_tools(
        self,
        messages: List[Message],
        tools_schema: list[dict[str, Any]] | None = None,
        tool_choice: str | dict | None = "auto",
        stop: list[str] | str | None = None,
        **kwargs: Any,
    ) -> tuple[dict[str, Any], None]:
        """Query OpenAI with native tool calling schema."""
        api_messages = self._prepare_api_messages(messages)
        payload = {
            "model": self.model,
            "messages": api_messages,
            "stream": False,
        }
        if stop:
            payload["stop"] = stop
        response_format = kwargs.get("response_format")
        if response_format is not None:
            payload["response_format"] = response_format
        if tools_schema:
            payload["tools"] = tools_schema
            if tool_choice is not None:
                payload["tool_choice"] = tool_choice

        max_tokens = self._as_int(kwargs.get("max_tokens"), self.effective_max_tokens)
        token_key = self._initial_token_param_key()
        self._set_token_param(payload, token_key, max_tokens)

        if self._model_supports_temperature_top_p():
            payload["temperature"] = self._as_float(kwargs.get("temperature"), self.config.TEMPERATURE)
            payload["top_p"] = self._as_float(kwargs.get("top_p"), self.config.TOP_P)

        completion = self._chat_create_with_fallback(payload)
        report_usage(self, completion)
        message = completion.choices[0].message
        content = message.content or ""
        tool_calls_payload: list[dict[str, Any]] = []
        tool_calls = getattr(message, "tool_calls", None) or []
        for call in tool_calls:
            func = getattr(call, "function", None)
            if func is None and isinstance(call, dict):
                func = call.get("function")
            name = getattr(func, "name", None) if func is not None else None
            arguments = getattr(func, "arguments", None) if func is not None else None
            if isinstance(func, dict):
                name = func.get("name")
                arguments = func.get("arguments")
            tool_calls_payload.append(
                {
                    "id": getattr(call, "id", None) if not isinstance(call, dict) else call.get("id"),
                    "type": getattr(call, "type", None) if not isinstance(call, dict) else call.get("type"),
                    "function": {
                        "name": name,
                        "arguments": arguments,
                    },
                }
            )

        if DSML_START_RE.search(content):
            dsml_calls, leftover = parse_dsml_tool_calls(content)
            if dsml_calls:
                logger.warning(
                    "Model '%s' wrote %d tool call(s) as DSML text; running them as tool calls",
                    self.model, len(dsml_calls),
                )
                tool_calls_payload.extend(dsml_calls)
                content = leftover

        return {"content": content, "tool_calls": tool_calls_payload}, None

    def _prepare_api_messages(self, messages: List[Message]) -> list[dict]:
        prepared = []
        system_contents = []
        
        for msg in messages:
            api_msg = msg.to_api_format()
            if api_msg['role'] == 'system':
                system_contents.append(api_msg['content'])
            else:
                prepared.append(api_msg)

        if system_contents:
            merged_system = "\n\n".join(system_contents)
            prepared.insert(0, {"role": "system", "content": merged_system})
        elif default := system_message(self.config):
            prepared.insert(0, {"role": "system", "content": default})

        return prepared

    def _stream_response(self, api_messages: List[dict], plaintext_output: bool, payload: dict) -> str:
        """Stream the response using the base class handler."""
        try:
            stream = self._chat_create_with_fallback(payload)
            return self._handle_streaming_output(
                stream_iterator=self._iterate_openai_chunks(stream),
                plaintext_output=plaintext_output,
            )
        except OpenAIError as e:
            logger.error(f"Error during OpenAI API request: {e}")
            return ProviderErrorText(f"ERROR: OpenAI API Error - {_api_error_text(e)}", e)
        except Exception as e:
            logger.error("Unexpected error during OpenAI streaming: %s: %s", type(e).__name__, e, exc_info=True)
            return ProviderErrorText(f"ERROR: Unexpected error - {type(e).__name__}: {e}", e)

    def _iterate_openai_chunks(self, stream: Iterator) -> Iterator[str]:
        """Yield the stream's text. A failure raises: it is not part of the reply."""
        try:
            for chunk in self._usage_chunks(stream):
                content = chunk.choices[0].delta.content if chunk.choices else None
                if content:
                    yield content
        except OpenAIError as e:
            logger.error("Error during OpenAI stream processing: %s", e)
            raise
        except Exception as e:
            if self._is_stream_disconnect_error(e):
                logger.warning("Streaming disconnected for model '%s': %s", self.model, e)
                raise
            logger.error("Unexpected error during OpenAI stream iteration: %s: %s", type(e).__name__, e, exc_info=True)
            raise

    def _get_full_response(self, api_messages: List[dict], plaintext_output: bool, payload: dict) -> str:
        """Gets the full response without streaming."""
        try:
            payload['stream'] = False
            completion = self._chat_create_with_fallback(payload)
            report_usage(self, completion)
            response_text = completion.choices[0].message.content or ""
            if self.config.VERBOSE:
                usage = completion.usage
                if usage:
                    self.console.print(f"[dim]OpenAI Tokens: Prompt={usage.prompt_tokens}, Completion={usage.completion_tokens}, Total={usage.total_tokens}[/dim]")
            elif logger.isEnabledFor(logging.DEBUG):
                usage = completion.usage
                if usage:
                    logger.debug(f"OpenAI Tokens: Prompt={usage.prompt_tokens}, Completion={usage.completion_tokens}, Total={usage.total_tokens}")

            if not plaintext_output:
                parts = response_text.split("\n\n", 1)
                first_part = parts[0]
                second_part = parts[1] if len(parts) > 1 else None
                self._print_assistant_message(first_part, second_part=second_part)

            return response_text.strip()

        except OpenAIError as e:
            logger.error(f"Error making OpenAI API request: {e}")
            return ProviderErrorText(f"ERROR: OpenAI API Error - {_api_error_text(e)}", e)
        except Exception as e:
            # Log the type and traceback: some failures (e.g. AssertionError)
            # have an empty message and were invisible (TASK-2339).
            logger.error("Unexpected error during OpenAI request: %s: %s", type(e).__name__, e, exc_info=True)
            return ProviderErrorText(f"ERROR: Unexpected error - {type(e).__name__}: {e}", e)

    def get_styling(self) -> tuple[str | None, str]:
        """Return OpenAI specific styling."""
        return None, "green"
