"""FastAPI routes for the Anthropic-compatible proxy.

Only one substantive endpoint right now: ``POST /v1/messages``. The
Anthropic Messages API spec also defines ``/v1/messages/count_tokens`` and
some metadata endpoints; the Claude Agent SDK doesn't currently call them
in the workflows we care about, so they're not implemented yet.
"""

from __future__ import annotations

import asyncio
import codecs
import json
import logging
import os
import re
import time
import uuid
from contextlib import suppress
from typing import Any, AsyncIterator

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from .adapters import lookup
from .client_gone import ClosingStreamingResponse, while_connected
from .errors import (
    UpstreamRequestRejected, UpstreamUsageExhausted, anthropic_error,
    final_error_frame,
)
from agent_bridge.logfmt import bind_log_context
from agent_bridge.usage_exhaustion import PROXY_MARKER
from .retry import (
    BrokerAuthorizationError, CallInFlightError, ReplayRefusedError, RetryAdmissionError,
    RetryBudgetRegistry, error_type_for_status, extract_status_code,
)
from .heartbeat import _PING_FRAME, DEFAULT_INTERVAL, with_heartbeat
from .tool_recovery import ToolArgumentGenerationError, carrier_allowed, recovery_frames
from .turn_pass import allows_provider, local_answer_only
from .observability import OBSERVABILITY
from .request_context import (
    ACCESS_PATH_HEADER,
    LOCAL_BASE_URL_HEADER,
    normalize_local_base_url,
    BOT_HEADER,
    CONVERSATION_HEADER,
    OPENROUTER_PROVIDER_HEADER,
    REQUEST_HEADER,
    RESPONSES_TRANSPORT_HEADER,
    SKILL_DISABLED_HEADER,
    SKILL_NAMES_HEADER,
    ProxyRequestContext,
    valid_conversation_identity,
    valid_skill_names,
)
from agent_bridge.openrouter_routing import parse_openrouter_provider
from .skill_catalog import SKILL_SCOPE_HEADER, callable_skill_names, parse_skill_scope
from .strict_tools import STRICT_TOOLS_HEADER, parse_strict_tools
from .apply_patch import APPLY_PATCH_HEADER, parse_mode as parse_apply_patch_mode
from agent_bridge.transport_policy import normalize_responses_transport
from .repetition_breaker import RepetitionBreaker, RepetitionLoopError
from .tool_call_ids import with_unique_id, with_upstream_ids
from .tool_guard import ToolCallGuard, UnsafeToolCallError
from .tool_preview import ToolPreview

# Seconds of upstream silence before the proxy injects a keepalive ping.
# Override with CLAUDE_CODE_BRIDGE_PROXY_PING_INTERVAL (0 disables).
try:
    _PING_INTERVAL = float(
        os.getenv("CLAUDE_CODE_BRIDGE_PROXY_PING_INTERVAL", DEFAULT_INTERVAL)
    )
except ValueError:
    _PING_INTERVAL = DEFAULT_INTERVAL

logger = logging.getLogger(__name__)

# TASK-2330: an identical SDK resend waits this long for the proxy's own
# in-flight attempt (which may be mid-retry) before it is refused.
_IN_FLIGHT_WAIT_S = 600.0
_IN_FLIGHT_POLL_S = 0.5

router = APIRouter()
_SSE_BOUNDARY = re.compile(rb"\r?\n\r?\n")
_MAX_UNFRAMED_BYTES = 16 * 1024 * 1024


def _tool_start(frame: bytes) -> bool:
    """Recognize a complete tool-use start before any part reaches the SDK."""
    if b"content_block_start" not in frame:
        return False
    data = b"\n".join(line[5:].lstrip() for line in frame.splitlines()
                      if line.startswith(b"data:"))
    try:
        payload = json.loads(data)
        if not isinstance(payload, dict):
            raise ValueError("Invalid tool start SSE payload")
    except (json.JSONDecodeError, UnicodeDecodeError, ValueError) as exc:
        raise RuntimeError("Invalid tool start SSE frame") from exc
    return (payload.get("type") == "content_block_start"
            and (payload.get("content_block") or {}).get("type") == "tool_use")


def _output_committed(frame: bytes) -> bool:
    """Conservative downstream barrier, including split frames and block-start text."""
    if b"content_block_start" not in frame and b"content_block_delta" not in frame:
        return False
    data = b"\n".join(line[5:].lstrip() for line in frame.splitlines()
                      if line.startswith(b"data:"))
    try:
        payload = json.loads(data)
        if payload.get("type") == "content_block_start":
            block = payload["content_block"]
            kind = block["type"]
            if kind == "tool_use":
                return False  # protected by its stronger tool tombstone
            if kind == "text":
                return bool(block.get("text"))
            if kind == "thinking":
                return bool(block.get("signature"))
            return True
        delta = payload["delta"]
        kind = delta["type"]
        if kind == "text_delta":
            return bool(delta.get("text"))
        return kind not in {"thinking_delta", "input_json_delta"}
    except (ValueError, TypeError, KeyError, AttributeError):
        return True  # malformed/unknown content is not proof of no output


def _split_model(model_field: str) -> tuple[str, str]:
    """Split ``"<provider>/<upstream>"`` → ``(provider, upstream)``.

    Forward-slash is the separator because LiteLLM/OpenRouter already use it
    and the Claude SDK passes the model field through unchanged.
    """
    if "/" not in model_field:
        raise anthropic_error(
            400,
            f"Proxy expects model='<provider>/<upstream>' (e.g. "
            f"'openai_chatgpt/gpt-5.4'); got {model_field!r}.",
            error_type="invalid_request_error",
        )
    provider, _, upstream = model_field.partition("/")
    if not provider or not upstream:
        raise anthropic_error(
            400,
            f"Invalid namespaced model {model_field!r}.",
            error_type="invalid_request_error",
        )
    return provider, upstream


class _ExhaustedRequests:
    """Request ids whose quota error was already sent, with a short TTL."""

    def __init__(self, ttl_s: float = 300.0, max_entries: int = 4096) -> None:
        self._ttl = ttl_s
        self._max = max_entries
        self._seen: dict[str, float] = {}

    def _prune(self, now: float) -> None:
        for key in [k for k, exp in self._seen.items() if exp <= now]:
            del self._seen[key]
        while len(self._seen) > self._max:
            self._seen.pop(next(iter(self._seen)))

    def add(self, request_id: str) -> None:
        now = time.monotonic()
        self._prune(now)
        self._seen[request_id] = now + self._ttl

    def contains(self, request_id: str) -> bool:
        exp = self._seen.get(request_id)
        return exp is not None and exp > time.monotonic()


_EXHAUSTED = _ExhaustedRequests()


def _exhausted_key(request_id: str | None, fingerprint: str | None) -> str | None:
    """Memo key: one model call (turn request id plus call fingerprint).

    Without both parts a call cannot be told apart from others on the same
    turn, so it is never memoised.
    """
    if not request_id or not fingerprint:
        return None
    return f"{request_id}:{fingerprint}"


_REPLAY_MESSAGE = "Usage limit reached (already reported for this request)"


def _usage_exhausted_response(message: str) -> JSONResponse:
    """Final quota 429: marked, and the CLI is told not to retry it."""
    if PROXY_MARKER not in message:
        message = f"{message} [{PROXY_MARKER}]"
    return JSONResponse(
        {"type": "error", "error": {"type": "rate_limit_error", "message": message,
                                    PROXY_MARKER: True}},
        status_code=429,
        headers={"x-should-retry": "false"},
    )


def _error_status(error_type: str | None) -> int:
    return {
        "invalid_request_error": 400,
        "authentication_error": 401,
        "permission_error": 403,
        "not_found_error": 404,
        "rate_limit_error": 429,
    }.get((error_type or "").strip(), 500)


async def _proxy_iter(
    adapter,
    body: dict[str, Any],
    upstream_model: str,
    *,
    provider: str,
    context: ProxyRequestContext,
    budgets: RetryBudgetRegistry | None = None,
    fingerprint: str | None = None,
    cancellations=None,
) -> AsyncIterator[bytes]:
    """Run one proxy request, surfacing adapter failures as Anthropic SSE."""
    started = time.perf_counter()
    account_scope = adapter.account_hash()
    context.account_hash = account_scope
    context.active_provider, context.active_account = OBSERVABILITY.begin(
        provider, account_scope
    )
    status_code: int | None = None
    lease = None
    guard = ToolCallGuard()
    preview = context.tool_preview = ToolPreview(context.report_status)
    breaker = RepetitionBreaker()
    adapter_stream = heartbeat_stream = None
    try:
        if budgets is not None and fingerprint is not None:
            # Acquire before authorization or sampling. The first attempt is
            # charged here for every adapter, including passthrough adapters;
            # the Responses adapter charges its own subsequent attempts.
            recover = getattr(adapter, "prepare_auth_recovery", None)
            # TASK-2330: an SDK resend can arrive while the proxy's own attempt
            # for the same body is still sampling. Wait for it, keeping this
            # connection alive, then admit normally; never sample twice.
            waited = 0.0
            memo_key = _exhausted_key(context.request_id, fingerprint)
            while lease is None:
                # TASK-2836: recheck on every pass, so a resend that waited on
                # the original attempt gets its committed quota error too.
                if memo_key is not None and _EXHAUSTED.contains(memo_key):
                    logger.info("proxy_usage_exhausted_replay request_id=%s", context.request_id)
                    yield final_error_frame("rate_limit_error", _REPLAY_MESSAGE, usage_exhausted=True)
                    return
                # Check before every acquisition: a stop can tombstone the
                # request while this resend waits, then release the original
                # lease. Nothing awaits between this check and acquire().
                if cancellations is not None and cancellations.is_cancelled(context.request_id):
                    raise asyncio.CancelledError
                try:
                    lease = budgets.acquire(
                        context.request_id, fingerprint,
                        lambda: adapter.retry_policy(upstream_model, context),
                        allow_auth_probe=callable(recover),
                    )
                except CallInFlightError:
                    if waited >= _IN_FLIGHT_WAIT_S:
                        raise CallInFlightError(
                            "This same model call is already running in the proxy (its "
                            f"own retry is in progress); this resend waited {waited:.0f}s "
                            "and was not sampled"
                        ) from None
                    if _PING_INTERVAL > 0 and waited % _PING_INTERVAL < _IN_FLIGHT_POLL_S:
                        yield _PING_FRAME
                    await asyncio.sleep(_IN_FLIGHT_POLL_S)
                    waited += _IN_FLIGHT_POLL_S
            context.retry_lease = lease
            if lease.auth_probe:
                prepared = await recover(body, upstream_model, context)
                if ((cancellations is not None and cancellations.is_cancelled(context.request_id))
                        or (asyncio.current_task() is not None and asyncio.current_task().cancelling())):
                    raise asyncio.CancelledError
                lease.grant_auth_recovery(prepared.identity, prepared.credential_scope)
                lease.prepared_call = prepared  # use exactly the admitted credential bundle
                attempt = lease.policy.start_attempt()
            else:
                attempt = lease.policy.claim_attempt()
            if attempt is None:
                raise RetryAdmissionError("Proxy retry budget exhausted")
            context.attempt = attempt
            context.report_status({"state": "waiting", "provider": provider})

        # Heartbeat-wrap every adapter so neither the OpenAI translate path
        # nor passthrough can go silent enough to read as a dead connection.
        # Buffer arbitrary transport chunks into complete SSE frames: a
        # passthrough can split tool_use across chunks, and its tombstone must
        # be committed BEFORE any bytes of that start reach the SDK.
        pending = b""
        saw_error = False
        saw_message_stop = False
        context.recover_incomplete_tools = True
        adapter_stream = adapter.call(body, upstream_model, context)
        heartbeat_stream = with_heartbeat(adapter_stream, interval=_PING_INTERVAL)
        async for chunk in heartbeat_stream:
            pending += chunk
            while match := _SSE_BOUNDARY.search(pending):
                frame, pending = pending[:match.end()], pending[match.end():]
                tool_start = _tool_start(frame)
                if lease is not None:
                    if _output_committed(frame):
                        lease.mark_output_committed()
                    if tool_start:
                        # Retain the conservative no-replay tombstone even
                        # while validation withholds the executable block.
                        lease.mark_tool_committed()
                if tool_start:
                    frame = with_unique_id(frame)
                event_lines = frame.splitlines()
                if b"event: error" in event_lines:
                    saw_error = True
                    key = _exhausted_key(context.request_id, fingerprint)
                    if key is not None and PROXY_MARKER.encode() in frame:
                        _EXHAUSTED.add(key)
                if b"event: message_stop" in event_lines:
                    saw_message_stop = True
                # Stop loops before the guard can release a held tool suffix.
                breaker.feed(frame)
                for safe_chunk in guard.feed(frame, tool_start=tool_start):
                    yield safe_chunk
                preview.observe(frame)  # only what the guard accepted
            if len(pending) > _MAX_UNFRAMED_BYTES:
                raise RuntimeError("Proxy SSE frame exceeds safe buffer")
        guard.finish()
        if lease is not None and pending.strip():
            raise RuntimeError("Incomplete proxy SSE frame")
        if lease is not None and not saw_error and not saw_message_stop:
            raise RuntimeError("Proxy SSE stream ended before message_stop")
        if lease is not None and not saw_error:
            lease.mark_success()
        if saw_error:
            status_code = 500
    except ToolArgumentGenerationError as e:
        preview.withdraw()  # first: a replacement reuses the call id
        slot = guard.replacement_slot()
        allowed = (e.incomplete and slot is not None
                   and carrier_allowed(body, scan_history=lease is None)
                   and (lease is None or budgets.claim_tool_recovery(context.request_id)))
        if allowed:
            guard.close()
            index, call_id = slot
            logger.warning("proxy_tool_argument_recovery request_id=%s cause=%s", context.request_id, e)
            for frame in recovery_frames(e, index=index, call_id=call_id,
                                         output_tokens=context.output_tokens):
                yield frame
            if lease is not None:
                lease.mark_success()
            status_code = 200
        else:
            # Pin the actual cause across SDK resends/changed continuation bodies.
            # Never let generic output-cap failures obscure an argument stall.
            cause = f"{e}; incomplete-tool recovery unavailable or already used"
            if lease is not None:
                budgets.fail_tool_request(context.request_id, cause)
            context.report_status({"state": "failed", "provider": provider,
                                   "terminal_tool_error": cause, "message": cause})
            logger.warning("proxy_tool_argument_terminal request_id=%s cause=%s", context.request_id, cause)
            status_code = 400
            yield final_error_frame("invalid_request_error", cause)
    except RetryAdmissionError as e:
        status_code = 400 if isinstance(e, ReplayRefusedError) else 500
        context.report_status({"state": "failed", "provider": provider})
        logger.warning("proxy_retry_rejected request_id=%s reason=%s", context.request_id, e)
        # A replay refusal is final for this body: 400 stops the CLI's resends;
        # a busy/exhausted/auth admission stays a retryable api_error (500).
        yield final_error_frame(
            "invalid_request_error" if isinstance(e, ReplayRefusedError) else "api_error",
            str(e),
        )
    except (asyncio.CancelledError, GeneratorExit):
        # Cancellation is not a successful model response. No error frame can
        # be sent to a departed consumer, but telemetry must retain the outcome.
        status_code = 499
        raise
    except BrokerAuthorizationError as e:
        status_code = 503
        if lease is not None and not lease.auth_probe:
            # No bearer was sampled if initial authorization failed. If a
            # prior upstream attempt did fail, the lease keeps that exact scope.
            lease.mark_auth_failure(e.identity)
        context.report_status({"state": "failed", "provider": provider})
        OBSERVABILITY.record_error(provider, status_code)
        yield final_error_frame("authentication_error", str(e))
    except UnsafeToolCallError as e:
        status_code = 500
        if lease is not None:
            lease.clear_auth_failure()
        OBSERVABILITY.record_error(provider, status_code)
        context.report_status({"state": "failed", "provider": provider})
        logger.warning(
            "%s request_id=%s provider=%s model=%s reason=%s",
            "proxy_repetition_break" if isinstance(e, RepetitionLoopError) else "proxy_tool_rejected",
            context.request_id, provider, upstream_model, e,
        )
        yield final_error_frame("api_error", str(e))
    except UpstreamUsageExhausted as e:
        # TASK-2836: a passthrough upstream reported spent quota. Final, marked.
        if lease is not None:
            lease.clear_auth_failure()
        status_code = 429
        OBSERVABILITY.record_error(provider, status_code)
        key = _exhausted_key(context.request_id, fingerprint)
        if key is not None:
            _EXHAUSTED.add(key)
        logger.warning("proxy_usage_exhausted request_id=%s provider=%s", context.request_id, provider)
        context.report_status({"state": "failed", "provider": provider})
        yield final_error_frame("rate_limit_error", str(e), usage_exhausted=True)
    except UpstreamRequestRejected as e:
        # Final for this body: 400 stops the CLI's resends, and the lease
        # repeats the same reason if one arrives anyway.
        if lease is not None:
            lease.clear_auth_failure()
            lease.mark_rejected(str(e))
        status_code = 400
        OBSERVABILITY.record_error(provider, status_code)
        logger.warning("proxy_upstream_rejected request_id=%s reason=%s", context.request_id, e)
        context.report_status({"state": "failed", "provider": provider})
        yield final_error_frame("invalid_request_error", str(e))
    except Exception as e:  # noqa: BLE001
        if lease is not None:
            lease.clear_auth_failure()
        status_code = extract_status_code(e) or 500
        OBSERVABILITY.record_error(provider, status_code)
        etype = error_type_for_status(status_code)
        # A RuntimeError is an adapter reporting its provider; the rest are ours.
        reported = isinstance(e, RuntimeError)
        logger.warning("Adapter error (type=%s): %s", etype, e, exc_info=not reported)
        context.report_status({"state": "failed", "provider": provider})
        yield final_error_frame(etype, str(e) if reported else f"Proxy error: {e}")
    finally:
        guard.close()
        preview.withdraw()  # no-op once the calls were released
        # A rejected terminal may leave an adapter pull in flight. Close both
        # wrappers explicitly, including when heartbeat injection is disabled.
        for source in (heartbeat_stream, adapter_stream):
            close = getattr(source, "aclose", None)
            if close is not None:
                with suppress(Exception):
                    await close()
        if lease is not None:
            lease.release()
        OBSERVABILITY.end(provider, account_scope)
        errors_429, errors_5xx = OBSERVABILITY.error_totals(provider)
        logger.info(
            "proxy_stream_complete request_id=%s provider=%s account=%s bot=%s "
            "session_hash=%s active_provider=%d active_account=%d queue_ms=%.1f "
            "setup_ms=%s upstream_ttfb_ms=%s first_output_ms=%s stream_ms=%.1f input=%d cached=%d "
            "output=%d cache_hit=%.1f%% status=%s errors_429_total=%d "
            "errors_5xx_total=%d upstream_model=%s cache_create=%d serving_provider=%s",
            context.request_id,
            provider,
            context.account_hash,
            context.bot_id or "unknown",
            context.session_hash,
            context.active_provider,
            context.active_account,
            context.queue_wait_ms,
            f"{context.local_setup_ms:.1f}" if context.local_setup_ms is not None else "na",
            f"{context.upstream_ttfb_ms:.1f}" if context.upstream_ttfb_ms is not None else "na",
            f"{context.first_output_ms:.1f}" if context.first_output_ms is not None else "na",
            (time.perf_counter() - started) * 1000,
            context.input_tokens,
            context.cached_tokens,
            context.output_tokens,
            context.cache_hit_pct,
            status_code or 200,
            errors_429,
            errors_5xx,
            upstream_model,
            context.cache_creation_tokens,
            json.dumps(context.serving_provider) if context.serving_provider is not None else "na",
        )


async def _anthropic_sse_to_message(
    source: AsyncIterator[bytes],
    *,
    fallback_model: str,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    """Buffer an Anthropic SSE stream into one Messages API response object.

    Claude Code occasionally issues ``stream=false`` requests (confirmed on the
    z.ai / GLM path during the first user turn). Our adapters are stream-native,
    so for the non-streaming route we coerce the upstream call to streaming,
    then rebuild the final ``Message`` JSON body from the emitted SSE frames.

    Returns ``(message_payload, error_payload)`` where ``error_payload`` is the
    Anthropic ``{"type": "error", ...}`` object if the stream surfaced an
    error frame.
    """
    buf = ""
    decoder = codecs.getincrementaldecoder("utf-8")()
    message: dict[str, Any] | None = None
    blocks: dict[int, dict[str, Any]] = {}
    stop_reason: str | None = None
    stop_sequence: str | None = None
    usage: dict[str, Any] | None = None
    error_payload: dict[str, Any] | None = None

    def _finalize_tool_inputs() -> None:
        for block in blocks.values():
            raw = block.pop("__input_json_buffer", None)
            if raw is None:
                continue
            if raw == "":
                block["input"] = {}
                continue
            try:
                block["input"] = json.loads(raw)
            except json.JSONDecodeError:
                block["input"] = raw

    async for chunk in source:
        if not chunk:
            continue
        # The guarded suffix can be replayed in byte chunks. Preserve UTF-8
        # codepoints and CRLF boundaries split across those chunks.
        buf += decoder.decode(chunk)
        buf = buf.replace("\r\n", "\n")
        while "\n\n" in buf:
            block_text, buf = buf.split("\n\n", 1)
            if not block_text.strip():
                continue

            data_lines: list[str] = []
            event_name = ""
            for line in block_text.splitlines():
                if line.startswith("event:"):
                    event_name = line[6:].strip()
                elif line.startswith("data:"):
                    data_lines.append(line[5:].lstrip())
            if not data_lines:
                continue

            try:
                payload = json.loads("\n".join(data_lines))
            except json.JSONDecodeError:
                logger.debug("Proxy non-stream buffer skipped malformed SSE block")
                continue

            ptype = payload.get("type") or event_name
            if ptype == "ping":
                continue
            if ptype == "error":
                error_payload = payload
                break
            if ptype == "message_start":
                started = payload.get("message") or {}
                message = dict(started)
                if isinstance(started.get("usage"), dict):
                    usage = dict(started["usage"])
                continue
            if ptype == "content_block_start":
                idx = int(payload.get("index", 0) or 0)
                content_block = payload.get("content_block") or {}
                blocks[idx] = dict(content_block)
                if blocks[idx].get("type") == "tool_use":
                    blocks[idx]["__input_json_buffer"] = ""
                continue
            if ptype == "content_block_delta":
                idx = int(payload.get("index", 0) or 0)
                block = blocks.setdefault(idx, {"type": "text", "text": ""})
                delta = payload.get("delta") or {}
                dtype = delta.get("type")
                if dtype == "text_delta":
                    block["text"] = f"{block.get('text', '')}{delta.get('text', '')}"
                elif dtype == "thinking_delta":
                    block["thinking"] = f"{block.get('thinking', '')}{delta.get('thinking', '')}"
                elif dtype == "signature_delta":
                    block["signature"] = f"{block.get('signature', '')}{delta.get('signature', '')}"
                elif dtype == "input_json_delta":
                    block["__input_json_buffer"] = (
                        f"{block.get('__input_json_buffer', '')}{delta.get('partial_json', '')}"
                    )
                continue
            if ptype == "message_delta":
                delta = payload.get("delta") or {}
                stop_reason = delta.get("stop_reason")
                stop_sequence = delta.get("stop_sequence")
                if isinstance(payload.get("usage"), dict):
                    # Delta usage is a partial cumulative snapshot: retain
                    # initial input/cache counts unless explicitly updated.
                    usage = {**(usage or {}), **payload["usage"]}
                continue
            if ptype == "message_stop":
                _finalize_tool_inputs()
                continue

        if error_payload is not None:
            break

    _finalize_tool_inputs()
    if message is None:
        message = {
            "id": f"msg_proxy_{uuid.uuid4().hex}",
            "type": "message",
            "role": "assistant",
            "content": [],
            "model": fallback_model,
            "stop_reason": stop_reason,
            "stop_sequence": stop_sequence,
            "usage": usage
            or {
                "input_tokens": 0,
                "output_tokens": 0,
                "cache_creation_input_tokens": 0,
                "cache_read_input_tokens": 0,
            },
        }
    message["content"] = [blocks[i] for i in sorted(blocks)]
    message["model"] = message.get("model") or fallback_model
    message["stop_reason"] = (
        stop_reason if stop_reason is not None else message.get("stop_reason")
    )
    message["stop_sequence"] = (
        stop_sequence if stop_sequence is not None else message.get("stop_sequence")
    )
    if usage is not None:
        message["usage"] = usage
    return message, error_payload


@router.post("/v1/messages", response_model=None)
async def messages(request: Request) -> JSONResponse | StreamingResponse:
    try:
        body = await request.json()
    except json.JSONDecodeError as e:
        raise anthropic_error(400, f"Body is not valid JSON: {e}",
                              error_type="invalid_request_error")

    if not isinstance(body, dict):
        raise anthropic_error(400, "Body must be a JSON object.",
                              error_type="invalid_request_error")

    model_field = (body.get("model") or "").strip()
    if not model_field:
        raise anthropic_error(400, "Missing required field 'model'.",
                              error_type="invalid_request_error")

    provider, upstream_model = _split_model(model_field)
    if not allows_provider(request, provider):
        raise anthropic_error(403, "This turn may not use that model account.",
                              error_type="permission_error")
    adapter = lookup(provider)
    if adapter is None:
        raise anthropic_error(
            400,
            f"Unknown proxy provider {provider!r}. Registered: "
            f"{sorted((lookup.__globals__.get('REGISTRY') or {}).keys())}",
            error_type="invalid_request_error",
        )

    if provider == "local" and local_answer_only(request):
        # Withhold the schema before local inference. Denying a tool after the
        # model picked it still spends a round and teaches it the wrong task.
        if body.pop("tools", None):
            logger.info("Local: withheld tool schemas for an answer-only turn")
        body.pop("tool_choice", None)

    # The SDK CLI sends stream=true on the first init call but can omit the
    # field (stream=None) or set stream=false on internal calls (title gen,
    # non-streaming tool-loop iterations).  In both cases the CLI expects a
    # JSON Messages response, not SSE.  Our adapters are stream-native, so
    # the non-streaming path buffers upstream SSE via _anthropic_sse_to_message
    # and returns the assembled JSON body.
    stream_requested = bool(body.get("stream"))

    request_headers = getattr(request, "headers", {})
    bridge_request_id = (request_headers.get(REQUEST_HEADER) or "").strip()
    context = ProxyRequestContext(
        request_id=bridge_request_id or uuid.uuid4().hex,
        provider=provider,
        bot_id=(request_headers.get(BOT_HEADER) or "").strip() or None,
        conversation_id=valid_conversation_identity(
            request_headers.get(CONVERSATION_HEADER)
        ),
        responses_transport=normalize_responses_transport(
            request_headers.get(RESPONSES_TRANSPORT_HEADER)
        ),
        # Untrusted header: re-validated through the shared normalizer.
        openrouter_provider=parse_openrouter_provider(
            request_headers.get(OPENROUTER_PROVIDER_HEADER)
        ),
        strict_tools=parse_strict_tools(request_headers.get(STRICT_TOOLS_HEADER)),
        apply_patch=parse_apply_patch_mode(request_headers.get(APPLY_PATCH_HEADER)),
        local_base_url=normalize_local_base_url(
            request_headers.get(LOCAL_BASE_URL_HEADER)
        ),
        access_path=(request_headers.get(ACCESS_PATH_HEADER) or "").strip() or None,
        # TASK-1550: an ambient run adds the skills the request advertises
        # (bundled/plugin); a managed catalog stays exactly as sent.
        skill_names=callable_skill_names(
            body,
            valid_skill_names(request_headers.get(SKILL_NAMES_HEADER)),
            ambient=parse_skill_scope(request_headers.get(SKILL_SCOPE_HEADER)),
            disabled=valid_skill_names(request_headers.get(SKILL_DISABLED_HEADER)),
        ),
        status_callback=getattr(
            getattr(getattr(request, "app", None), "state", None),
            "proxy_status_callback",
            None,
        ),
        egress_callback=getattr(
            getattr(getattr(request, "app", None), "state", None),
            "proxy_egress_callback",
            None,
        ),
    )
    # Kept until the response ends: it is sent in this request's own task.
    bind_log_context(req=context.request_id, bot=context.bot_id)

    cancellations = getattr(
        getattr(getattr(request, "app", None), "state", None),
        "proxy_cancellations",
        None,
    )
    if cancellations is not None and cancellations.is_cancelled(context.request_id):
        logger.info("proxy_request_rejected_cancelled request_id=%s", context.request_id)
        raise anthropic_error(499, "Request cancelled", error_type="api_error")

    logger.debug(
        "proxy_stream_start request_id=%s provider=%s bot=%s session_hash=%s "
        "upstream_model=%s messages=%d tools=%d",
        context.request_id,
        provider,
        context.bot_id or "unknown",
        context.session_hash,
        upstream_model,
        len(body.get("messages") or []),
        len(body.get("tools") or []),
    )

    # Some Claude Agent SDK flows issue a non-streaming Anthropic Messages call
    # on the first turn. Our adapters are stream-native, so emulate
    # non-streaming by forcing the upstream to stream and buffering the SSE back
    # into one Messages API JSON response.
    body_for_adapter = dict(with_upstream_ids(body))
    body_for_adapter["stream"] = True
    budgets = getattr(
        getattr(getattr(request, "app", None), "state", None),
        "proxy_retry_budgets", None,
    )
    fingerprint = (
        budgets.fingerprint(body_for_adapter, provider, upstream_model)
        if bridge_request_id and budgets is not None else None
    )

    # TASK-2836: the CLI's resend of this exact call, after its quota error
    # already went out, gets the same final 429 without another upstream call.
    # _proxy_iter rechecks after any in-flight wait.
    memo_key = _exhausted_key(context.request_id, fingerprint)
    if memo_key is not None and _EXHAUSTED.contains(memo_key):
        logger.info("proxy_usage_exhausted_replay request_id=%s", context.request_id)
        return _usage_exhausted_response(_REPLAY_MESSAGE)

    if not stream_requested:
        source = _proxy_iter(
            adapter, body_for_adapter, upstream_model, provider=provider,
            context=context, budgets=budgets, fingerprint=fingerprint,
            cancellations=cancellations,
        )
        try:
            message, error_payload = await while_connected(request, _anthropic_sse_to_message(
                source, fallback_model=body.get("model") or upstream_model,
            ))
        finally:
            await source.aclose()  # parser stops early on an error frame
        if error_payload is not None:
            err = error_payload.get("error") if isinstance(error_payload, dict) else {}
            if isinstance(err, dict) and err.get(PROXY_MARKER):
                return _usage_exhausted_response(err.get("message") or "Usage limit reached")
            return JSONResponse(error_payload, status_code=_error_status(err.get("type")))
        return JSONResponse(message)

    return ClosingStreamingResponse(
        _proxy_iter(
            adapter,
            body_for_adapter,
            upstream_model,
            provider=provider,
            context=context,
            budgets=budgets,
            fingerprint=fingerprint,
            cancellations=cancellations,
        ),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # disable any proxy buffering en route
        },
    )
