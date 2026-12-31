"""Responses API stream events → Anthropic Messages API SSE events.

This translator is **feature-complete** against the OpenAI Responses streaming
event set (`openai.types.responses.ResponseStreamEvent`, 53 event types as of
openai-python 2.x) and emits a fully spec-compliant Anthropic Messages SSE
stream so the Claude Agent SDK consumes a non-Anthropic provider exactly as if
it were talking to api.anthropic.com.

Anthropic event sequence we produce:

    message_start
      content_block_start (index, thinking)      ← reasoning summary / CoT
        content_block_delta (thinking_delta)*
        content_block_delta (signature_delta)     ← reasoning encrypted_content
      content_block_stop  (index)
      content_block_start (index, text)
        content_block_delta (text_delta)*
      content_block_stop  (index)
      content_block_start (index, tool_use)
        content_block_delta (input_json_delta)*
      content_block_stop  (index)
    message_delta (stop_reason, usage)
    message_stop

plus periodic ``ping`` frames (Anthropic emits these too) so a slow upstream
never reads as a dead connection.

Why reasoning matters: high-effort reasoning models (gpt-5.x via the codex
backend, GLM, …) stream a long burst of ``response.reasoning*`` events BEFORE
any visible text. The previous translator dropped them, so the whole reasoning
window was silent SSE — the Claude SDK and the UI saw a frozen turn until the
first text token. Surfacing reasoning as Anthropic ``thinking`` blocks (a) keeps
the stream alive and (b) shows the model's thinking, matching native Anthropic.

Responses events consumed (grouped):

    lifecycle:   response.created / .in_progress / .queued
                 response.completed / .incomplete / .failed / .error / error
    reasoning:   response.output_item.added(type=reasoning)
                 response.reasoning_text.delta / .done
                 response.reasoning_summary_text.delta / .done
                 response.reasoning_summary_part.added / .done
                 response.output_item.done(type=reasoning)   → encrypted_content
    text:        response.content_part.added / .done
                 response.output_text.delta / .done
                 response.output_text.annotation.added
                 response.refusal.delta / .done
    tools:       response.output_item.added(type=function_call|custom_tool_call)
                 response.function_call_arguments.delta / .done
                 response.custom_tool_call_input.delta / .done
                 response.output_item.done(type=function_call|custom_tool_call)
    server-side: web_search_call / code_interpreter_call / mcp_call /
                 image_generation_call / file_search_call (kept alive, see note)
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Iterator

from . import apply_patch as ap, sse_frames as frames
from .tool_sanitizers import ToolArgumentCleaner
from .reasoning import ReasoningCodec
from .continuation import CommittedOutput
from .repetition_breaker import RepetitionBreaker
from .request_context import ProxyRequestContext

logger = logging.getLogger(__name__)


# ── TASK-714: TranslatorState — live view of what's been yielded ────────────
#
# The retry loop in adapters/base.py consults this on failure to pick a policy:
#   - TOOL_COMMITTED (state.tool_committed=True) → hard no-retry
#   - TEXT (state.text_delta_yielded=True) → default fail-upward with api_error
#   - THINKING (state.thinking_yielded=True) → retry OK; block-index hygiene
#     across the splice is the loop's responsibility (review #1)
#   - PRE_OUTPUT (state.message_start_yielded=True, no content) → retry OK
#   - CONNECTING (state.message_start_yielded=False) → retry OK
#
# The retry loop owns the wire response. Exceptions from the upstream iterator
# propagate to it, and in-band ``response.failed`` / ``response.error`` /
# ``error`` payloads populate ``state.inband_error`` and end the stream WITHOUT
# an SSE error frame: the loop either retries (bucket B) or emits its own final
# error frame with a bucket-appropriate Anthropic error type.

class IncompleteResponseStreamError(ConnectionError):
    """Upstream stream ended without a Responses terminal event."""


@dataclass
class TranslatorState:
    """Observation of what the translator has yielded so far, for retry decisions."""

    # ── Yield markers (drive RetryPhase classification in retry.py) ─────────
    message_start_yielded: bool = False
    thinking_yielded: bool = False       # any thinking_delta emitted
    reasoning_committed: bool = False    # replayable state forwarded; checkpoint required
    text_delta_yielded: bool = False     # ANY text_delta emitted (partial visible output)
    tool_committed: bool = False         # content_block_start(tool_use) emitted — hard no-retry
    terminal_event_seen: bool = False    # response.completed / response.incomplete
    committed_output: CommittedOutput = field(default_factory=CommittedOutput)

    # ── Block index bookkeeping (review #1: monotone indexes across a retry splice) ─
    # ``next_block_index`` is the index that WILL be assigned to the next block
    # opened by the translator. When the retry loop closes the current open
    # block and re-invokes the translator with ``resumed_from_index=state.next_block_index``,
    # new blocks pick up from there — no restart at 0, no duplicate indexes.
    next_block_index: int = 0
    open_block: dict | None = None       # {"index", "kind", "item_id", "call_id"?, "name"?}

    # ── In-band terminal events (review #2) ─────────────────────────────────────
    # Populated by response.failed / response.error / error SSE events from the
    # upstream. When present after a "clean" return from the translator, the
    # retry loop treats the run as failed and consults classify_inband_error.
    inband_error: dict | None = field(default=None)

    # ── Usage snapshot (review #4) ──────────────────────────────────────────────
    # Only the final SUCCESSFUL attempt's usage should count toward turn
    # accounting. The retry loop resets this per attempt; on_usage on the
    # translator populates it. See adapters/base.py::call for the reset dance.
    usage_snapshot: tuple[int, int, int, int] | None = None    # (input, output, cache_read, cache_create)


# Responses ``status`` / ``incomplete reason`` → Anthropic stop_reason.
_STOP_REASON_MAP = {
    "stop": "end_turn",
    "completed": "end_turn",
    "length": "max_tokens",
    "max_output_tokens": "max_tokens",
    "max_tokens": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
    "refusal": "refusal",
}


def _anthropic_message_id() -> str:
    return f"msg_{uuid.uuid4().hex[:24]}"


def _usage_get(obj: Any, key: str, default: Any = None) -> Any:
    """Read ``key`` from an object or dict (Responses usage is either)."""
    if obj is None:
        return default
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _extract_usage(resp: Any) -> tuple[int, int, int, int]:
    """Pull (input, output, cache_read, cache_create) from a Response object.

    Responses API reports cached prompt tokens under
    ``usage.input_tokens_details.cached_tokens``; ``input_tokens`` is the FULL
    prompt (cached + uncached), unlike Anthropic where ``input_tokens`` is the
    uncached remainder. The caller normalises to Anthropic's split.

    Also accepts dict-shaped usage (some SDKs / xAI edge paths) and the
    chat-completions alias ``prompt_tokens_details.cached_tokens``.
    """
    usage = _usage_get(resp, "usage", None)
    if usage is None and isinstance(resp, dict):
        usage = resp.get("usage")
    if usage is None:
        return 0, 0, 0, 0
    input_tokens = int(
        _usage_get(usage, "input_tokens", None)
        or _usage_get(usage, "prompt_tokens", 0)
        or 0
    )
    output_tokens = int(
        _usage_get(usage, "output_tokens", None)
        or _usage_get(usage, "completion_tokens", 0)
        or 0
    )
    cache_read = 0
    details = (
        _usage_get(usage, "input_tokens_details", None)
        or _usage_get(usage, "prompt_tokens_details", None)
    )
    if details is not None:
        cache_read = int(_usage_get(details, "cached_tokens", 0) or 0)
    return input_tokens, output_tokens, cache_read, 0


def _token_count(obj: Any, key: str) -> int | None:
    value = _usage_get(obj, key)
    return value if type(value) is int and value >= 0 else None


def _extract_oauth_usage(resp: Any) -> tuple[int, int, int, int, bool]:
    """Normalize OAuth usage, separately checking default-30m price coverage."""
    usage = _usage_get(resp, "usage")
    details = _usage_get(usage, "input_tokens_details")
    total = _token_count(usage, "input_tokens")
    output = _token_count(usage, "output_tokens")
    read = _token_count(details, "cached_tokens")
    write = _token_count(details, "cache_write_tokens")
    # Only split out counts that can fit within the reported input total.
    # Missing write telemetry must not erase the reported input or output.
    valid_read = read is not None and total is not None and read <= total
    known_read = read if valid_read else 0
    valid_write = write is not None and total is not None and write <= total - known_read
    known_write = write if valid_write else 0
    no_breakdown = object()
    ttl = _usage_get(details, "cache_write_tokens_details", no_breakdown)
    # No retention override is sent on this route. If present, the provider's
    # breakdown must confirm that every write belongs to the default tier.
    default_ttl = ttl is no_breakdown or (
        _token_count(ttl, "ttl_12h_tokens") == 0
        and _token_count(ttl, "ttl_30m_tokens") == write
    )
    return (
        total or 0, output or 0, known_read, known_write,
        valid_read and valid_write and output is not None and default_ttl,
    )


def _extract_reasoning(resp: Any) -> int | None:
    """``usage.output_tokens_details.reasoning_tokens``; None when unreported."""
    usage = _usage_get(resp, "usage", None)
    details = _usage_get(usage, "output_tokens_details", None) if usage is not None else None
    value = _usage_get(details, "reasoning_tokens", None) if details is not None else None
    try:
        return max(int(value), 0) if value is not None else None
    except (TypeError, ValueError):
        return None


async def responses_to_anthropic_sse(
    upstream_stream: AsyncIterator[Any],
    anthropic_model: str,
    tool_schemas: list[dict] | None = None,
    on_usage: Callable[[int, int, int, int], None] | None = None,
    *,
    state: TranslatorState,
    resumed_from_index: int | None = None,
    reasoning_codec: ReasoningCodec | None = None,
    allowed_skill_names: tuple[str, ...] = (),
    request_context: ProxyRequestContext | None = None,
    reports_cache_write_usage: bool = False,
) -> AsyncIterator[bytes]:
    """Translate a Responses API event stream into Anthropic SSE bytes.

    - ``state`` — the :class:`TranslatorState` updated as frames are yielded.
      Failures are the caller's to report: upstream exceptions propagate and
      in-band errors land in ``state.inband_error`` (see above).
    - ``resumed_from_index`` — if not None, skip ``message_start`` (previous
      attempt already emitted it), start block indexes at this integer, and
      assume the caller has already emitted a ``content_block_stop`` for any
      block open at retry time. review #1: keeps indexes monotone across the
      splice; the SDK's Anthropic-SSE parser is strict about this.
    """
    message_id = _anthropic_message_id()
    cleaner = ToolArgumentCleaner(
        tool_schemas,
        allowed_skill_names=allowed_skill_names,
        strict=request_context is not None and request_context.strict_tools,
    )

    # TASK-714: skip message_start on resumed attempts — the previous attempt
    # already emitted it and the SDK's parser rejects a second one. Marking
    # message_start_yielded on the initial emission is how the retry loop's
    # phase classifier sees PRE_OUTPUT immediately.
    if resumed_from_index is None:
        # Emit message_start up front so the SDK has the envelope before any
        # content arrives. Our Responses-backed providers only know real usage at
        # response.completed, so we start with zeroes and refine at message_delta.
        yield frames.message_start(message_id, anthropic_model)
        state.message_start_yielded = True

    # Anthropic permits at most one *open* content block at a time and requires
    # strict open→delta→stop ordering. Responses emits output items
    # sequentially (reasoning, then message text, then function calls), so we
    # model a single ``open_block`` and a per-item index map for routing arg
    # deltas to the right tool block.
    # TASK-714 (review #1): on a resumed attempt, block indexes start from where
    # the previous attempt left off — NOT at 0 — so the spliced stream stays
    # monotone. The caller is responsible for emitting content_block_stop on
    # any block that was open at the failure point BEFORE calling us again.
    next_index = resumed_from_index if resumed_from_index is not None else 0
    open_block: dict | None = None          # {"index", "kind", "item_id", "call_id"?}
    blocks_by_item: dict[str, dict] = {}    # item_id → block dict (tools)
    # Buffer tool argument deltas so we can sanitize before the SDK sees them.
    # GPT models sometimes fill optional params with empty strings (e.g.
    # pages: "") which the SDK tools reject. We buffer, strip empties, then
    # emit on the .done event.
    tool_arg_buffers: dict[str, str] = {}   # item_id → accumulated JSON string
    loop_breaker = RepetitionBreaker()

    terminal_event_seen = False
    saw_tool_use = False
    saw_refusal = False
    explicit_stop: str | None = None
    input_tokens = output_tokens = cache_read = cache_create = 0
    cache_write_pricing_complete = False
    reasoning_tokens: int | None = None

    def _alloc_index() -> int:
        """Allocate the next monotone block index, syncing to state (TASK-714)."""
        nonlocal next_index
        idx = next_index
        next_index += 1
        state.next_block_index = next_index
        return idx

    def _set_open(block: dict | None) -> None:
        """Set the open block, mirroring to state (TASK-714) so the retry loop
        knows what content_block_stop to emit before a splice."""
        nonlocal open_block
        open_block = block
        state.open_block = block

    patch_mode = request_context.apply_patch if request_context is not None else None
    patch_cwd = request_context.patch_cwd if request_context is not None else None
    # TASK-5024: an apply_patch call is not shown while it is written: it becomes
    # other tools, with other ids, only once the whole patch is known.
    preview = request_context.tool_preview if request_context is not None else None

    def _emit_patch(block: dict, raw: str) -> Iterator[bytes]:
        """TASK-1976: a complete apply_patch call → native tool_use blocks.

        Nothing reached the SDK while the patch streamed, so a stall inside it
        is still pre-commit. The blocks commit here, all at once.
        """
        nonlocal saw_tool_use
        block["emitted"] = True
        text = (
            ap.patch_from_function_arguments(raw)
            if block.get("patch_kind") == "function" else raw
        )
        for tool_id, name, tool_input in ap.patch_to_tool_uses(
            block["call_id"], text, patch_cwd,
        ):
            if open_block is not None:
                yield frames.block_stop(open_block["index"])
                _set_open(None)
            idx = _alloc_index()
            native = {"index": idx, "kind": "tool", "item_id": block["item_id"],
                      "call_id": tool_id, "name": name, "args_flushed": True}
            _set_open(native)
            saw_tool_use = True
            state.tool_committed = True
            yield frames.tool_start(idx, tool_id, name)
            yield frames.tool_input_delta(idx, json.dumps(tool_input, separators=(",", ":")))
            yield frames.block_stop(idx)
            _set_open(None)

    async for event in upstream_stream:
        etype = getattr(event, "type", "") or ""

        # ── lifecycle: pre-content keepalive ────────────────────────────
        if etype in ("response.created", "response.in_progress", "response.queued"):
            yield frames.ping()
            continue

        # ── output item opened ──────────────────────────────────────────
        if etype == "response.output_item.added":
            item = getattr(event, "item", None)
            itype = getattr(item, "type", "") if item else ""
            if itype == "reasoning":
                if open_block is not None:
                    yield frames.block_stop(open_block["index"])
                    _set_open(None)
                idx = _alloc_index()
                _set_open({"index": idx, "kind": "thinking",
                           "item_id": getattr(item, "id", "") or ""})
                yield frames.thinking_start(idx)
            elif (patch_mode and itype in ("function_call", "custom_tool_call")
                  and (getattr(item, "name", "") or "") == ap.APPLY_PATCH_TOOL):
                # TASK-1976: hold the patch; no tool_use opens until .done.
                item_id = getattr(item, "id", "") or ""
                blocks_by_item[item_id] = {
                    "index": None, "kind": "patch", "item_id": item_id,
                    "call_id": (getattr(item, "call_id", "") or item_id
                                or f"call_{uuid.uuid4().hex[:16]}"),
                    "name": ap.APPLY_PATCH_TOOL,
                    "patch_kind": "custom" if itype == "custom_tool_call" else "function",
                }
            elif itype in ("function_call", "custom_tool_call"):
                if open_block is not None:
                    yield frames.block_stop(open_block["index"])
                    _set_open(None)
                item_id = getattr(item, "id", "") or ""
                call_id = (
                    getattr(item, "call_id", "")
                    or item_id
                    or f"call_{uuid.uuid4().hex[:16]}"
                )
                name = getattr(item, "name", "") or ""
                idx = _alloc_index()
                block = {
                    "index": idx,
                    "kind": "tool",
                    "item_id": item_id,
                    "call_id": call_id,
                    "name": name,
                }
                _set_open(block)
                blocks_by_item[item_id] = block
                saw_tool_use = True
                # TASK-714 HARD BARRIER: a tool call has been forwarded to
                # the SDK. Retry policy will refuse to replay from this
                # point regardless of failure bucket — replaying could
                # duplicate tool execution.
                state.tool_committed = True
                yield frames.tool_start(idx, call_id, name)
            elif itype == "message":
                # Text container — the actual text block opens lazily on the
                # first content_part.added / output_text.delta.
                pass
            else:
                # Server-side tool calls (web_search, code_interpreter, mcp,
                # image_generation, file_search). The SDK sends function
                # tools only, but adapters can inject provider-native tools
                # (xAI adds web_search by default), so these do arrive.
                # Keep the stream alive and log them.
                state.committed_output.blocked = True
                logger.debug("Unhandled output item type=%r — keepalive", itype)
                yield frames.ping()
            continue

        # ── reasoning deltas ────────────────────────────────────────────
        if etype in ("response.reasoning_text.delta",
                     "response.reasoning_summary_text.delta"):
            delta = getattr(event, "delta", "") or ""
            if not delta:
                continue
            if open_block is None or open_block["kind"] != "thinking":
                if open_block is not None:
                    yield frames.block_stop(open_block["index"])
                idx = _alloc_index()
                _set_open({"index": idx, "kind": "thinking", "item_id": ""})
                yield frames.thinking_start(idx)
            # TASK-714: mark THINKING phase — retry loop may still replay
            # this whole call (thinking is display-only per coordinator decision).
            state.thinking_yielded = True
            yield frames.thinking_delta(open_block["index"], delta)
            continue

        if etype == "response.reasoning_summary_part.added":
            # A new summary section. Separate sections with a blank line so
            # multi-part reasoning summaries stay readable.
            summary_index = getattr(event, "summary_index", 0) or 0
            if (summary_index > 0 and open_block is not None
                    and open_block["kind"] == "thinking"):
                yield frames.thinking_delta(open_block["index"], "\n\n")
            continue

        # ── text / refusal deltas ───────────────────────────────────────
        if etype in ("response.output_text.delta", "response.refusal.delta"):
            delta = getattr(event, "delta", "") or ""
            if not delta:
                continue
            if open_block is None or open_block["kind"] != "text":
                if open_block is not None:
                    yield frames.block_stop(open_block["index"])
                idx = _alloc_index()
                _set_open({"index": idx, "kind": "text", "item_id": ""})
                yield frames.text_start(idx)
            if etype == "response.refusal.delta":
                saw_refusal = True
            # Preserve exactly the output forwarded to the SDK, not the
            # upstream's completed message (which may contain unseen text).
            state.text_delta_yielded = True
            if saw_refusal:
                state.committed_output.blocked = True
            state.committed_output.add_text(delta)
            yield frames.text_delta(open_block["index"], delta)
            continue

        if etype == "response.content_part.added":
            # Open the text block eagerly when a text/refusal part starts so
            # an empty part still produces a well-formed block pair.
            part = getattr(event, "part", None)
            ptype = getattr(part, "type", "") if part else ""
            if ptype in ("output_text", "text", "refusal"):
                if open_block is None or open_block["kind"] != "text":
                    if open_block is not None:
                        yield frames.block_stop(open_block["index"])
                    idx = _alloc_index()
                    _set_open({"index": idx, "kind": "text", "item_id": ""})
                    yield frames.text_start(idx)
            continue

        # ── function / custom tool argument deltas ──────────────────────
        if etype in ("response.function_call_arguments.delta",
                     "response.custom_tool_call_input.delta"):
            item_id = getattr(event, "item_id", "") or ""
            partial = getattr(event, "delta", "") or ""
            block = blocks_by_item.get(item_id)
            if block is None or not partial:
                continue
            # Buffer instead of emitting — we sanitize on .done. Buffered
            # arguments are invisible to the route-level breaker until
            # then, so watch them here to stop a loop mid-stream.
            loop_breaker.observe(item_id, partial, kind="tool_use")
            tool_arg_buffers[item_id] = tool_arg_buffers.get(item_id, "") + partial
            # TASK-1966: stall attribution reads the held arguments here.
            block["held_args"] = tool_arg_buffers[item_id]
            if preview is not None and block["kind"] == "tool":
                preview.write(block["index"], partial)
            continue

        # ── output item closed ──────────────────────────────────────────
        if etype == "response.output_item.done":
            item = getattr(event, "item", None)
            itype = getattr(item, "type", "") if item else ""
            if itype == "reasoning":
                # Persist a native, origin-tagged replay item in the SDK
                # signature, independently of whether a summary was shown.
                signature = reasoning_codec.encode(item) if reasoning_codec else None
                if signature and (open_block is None or open_block["kind"] != "thinking"):
                    if open_block is not None:
                        yield frames.block_stop(open_block["index"])
                    idx = _alloc_index()
                    _set_open({"index": idx, "kind": "thinking",
                               "item_id": getattr(item, "id", "")})
                    yield frames.thinking_start(idx)
                if open_block is not None and open_block["kind"] == "thinking":
                    sig = signature or (
                        getattr(item, "encrypted_content", None)
                        if reasoning_codec is None else None
                    ) or f"reasoning:{getattr(item, 'id', '') or message_id}"
                    if signature:
                        # Recovery must carry this exact native state in
                        # order; a text-only synthetic checkpoint loses it.
                        state.reasoning_committed = True
                        state.committed_output.add_reasoning(reasoning_codec.decode(signature))
                    yield frames.signature_delta(open_block["index"], sig)
                    yield frames.block_stop(open_block["index"])
                    _set_open(None)
            elif itype in ("function_call", "custom_tool_call"):
                item_id = getattr(item, "id", "") or ""
                block = blocks_by_item.get(item_id) or open_block
                if block is not None and block.get("kind") == "patch":
                    if not block.get("emitted"):
                        # No .done event: the completed item is authoritative.
                        raw = (getattr(item, "input", None)
                               if itype == "custom_tool_call"
                               else getattr(item, "arguments", None))
                        raw = raw if isinstance(raw, str) and raw else tool_arg_buffers.pop(item_id, "")
                        for frame in _emit_patch(block, raw):
                            yield frame
                    continue
                if block is not None:
                    yield frames.block_stop(block["index"])
                    if open_block is block:
                        _set_open(None)
                saw_tool_use = True
            elif itype == "message":
                if open_block is not None and open_block["kind"] == "text":
                    yield frames.block_stop(open_block["index"])
                    _set_open(None)
            continue

        # ── terminal: completed or incomplete ──────────────────────────
        if etype in ("response.completed", "response.incomplete"):
            terminal_event_seen = True
            state.terminal_event_seen = True
            resp = getattr(event, "response", None)
            incomplete = etype == "response.incomplete"
            if incomplete:
                explicit_stop = "max_tokens"
            if resp is not None:
                if reports_cache_write_usage:
                    (input_tokens, output_tokens, cache_read, cache_create,
                     cache_write_pricing_complete) = _extract_oauth_usage(resp)
                else:
                    input_tokens, output_tokens, cache_read, cache_create = _extract_usage(resp)
                reasoning_tokens = _extract_reasoning(resp)
                # Use the final attempt's usage; the retry loop gates which
                # attempt's callback actually credits the turn (TASK-714).
                state.usage_snapshot = (input_tokens, output_tokens, cache_read, cache_create)
                if on_usage is not None:
                    on_usage(input_tokens, output_tokens, cache_read, cache_create)
                if incomplete:
                    details = getattr(resp, "incomplete_details", None)
                    reason = getattr(details, "reason", "") if details else ""
                    explicit_stop = _STOP_REASON_MAP.get(reason, "max_tokens")
                else:
                    logger.debug(
                        "Responses usage: input=%d cached=%d uncached=%d output=%d cache_hit=%.1f%%",
                        input_tokens, cache_read,
                        max(input_tokens - cache_read - cache_create, 0), output_tokens,
                        (100.0 * cache_read / input_tokens) if input_tokens else 0.0,
                    )
                    raw_stop = getattr(resp, "status", "") or getattr(resp, "stop_reason", "")
                    if raw_stop in _STOP_REASON_MAP:
                        explicit_stop = _STOP_REASON_MAP[raw_stop]
            # Match Codex CLI: don't wait for EOF after a terminal event.
            break

        # ── terminal: failure / error ───────────────────────────────────
        # The retry loop owns the wire response: it reads state.inband_error
        # (classify_inband_error) and retries or writes the final error frame.
        if etype in ("response.failed", "response.error", "error"):
            err = getattr(event, "error", None)
            if err is None:
                resp = getattr(event, "response", None)
                err = getattr(resp, "error", None) if resp is not None else None
            msg = getattr(err, "message", "") or "upstream error"
            code = getattr(err, "code", "") or "upstream_error"
            # TASK-2836: keep the provider's structured type (e.g.
            # usage_limit_reached) for the quota classifier.
            state.inband_error = {"code": code, "message": msg}
            if getattr(err, "type", None):
                state.inband_error["type"] = err.type
            return

        # ── tool argument .done: emit sanitized buffered JSON ────────────
        if etype in ("response.function_call_arguments.done",
                     "response.custom_tool_call_input.done"):
            item_id = getattr(event, "item_id", "") or ""
            block = blocks_by_item.get(item_id) or open_block
            # The .done event carries the complete payload and is
            # authoritative. Some ChatGPT backend paths (hex32 call ids,
            # typically parallel batches) emit NO argument deltas at all,
            # so the delta buffer alone yields "{}" and every call reaches
            # the SDK with empty input. Buffer is the fallback only.
            buffered = tool_arg_buffers.pop(item_id, "")
            loop_breaker.discard(item_id)
            complete = (
                getattr(event, "arguments", None)
                if etype == "response.function_call_arguments.done"
                else getattr(event, "input", None)
            )
            if block is not None and block.get("kind") == "patch":
                if not block.get("emitted"):
                    for frame in _emit_patch(
                        block,
                        complete if isinstance(complete, str) and complete else buffered,
                    ):
                        yield frame
                continue
            raw = (
                complete if isinstance(complete, str) and complete
                else buffered or "{}"
            )
            tool_name = block.get("name", "") if block else ""
            cleaned = cleaner.clean(raw, tool_name)
            if block is not None and cleaned:
                # TASK-1079: the retry loop must not close a tool block
                # whose arguments never reached the SDK — a closed empty
                # block is a complete ``{}`` call that the CLI executes.
                block["args_flushed"] = True
                yield frames.tool_input_delta(block["index"], cleaned)
            continue

        # ── events with no Anthropic analog: close-out / annotations /
        #    *.done markers / server-tool progress / audio. Safe to skip,
        #    but emit a keepalive so a quiet provider never stalls. ───────
        if etype in (
            "response.output_text.done",
            "response.refusal.done",
            "response.content_part.done",
            "response.output_text.annotation.added",
            "response.reasoning_text.done",
            "response.reasoning_summary_text.done",
            "response.reasoning_summary_part.done",
        ):
            continue

        # Anything else (server-tool progress, audio, image partials, …):
        # keep the connection warm and move on.
        logger.debug("Passthrough keepalive for event type=%r", etype)
        yield frames.ping()

    # ── finalize ────────────────────────────────────────────────────────
    # Codex CLI treats EOF before response.completed/response.incomplete as
    # a stream error. Without this guard, a zero-event HTTP 200 becomes a
    # successful empty Anthropic message and the agent silently stops.
    if not terminal_event_seen:
        raise IncompleteResponseStreamError(
            "stream closed before response.completed"
        )

    # Flush any remaining buffered tool args (e.g. stream cut off before
    # .done event). Emit as-is since we can't guarantee well-formed JSON.
    for item_id, leftover in tool_arg_buffers.items():
        block = blocks_by_item.get(item_id) or open_block
        if block is not None and block.get("kind") == "patch":
            if leftover and not block.get("emitted"):
                for frame in _emit_patch(block, leftover):
                    yield frame
            continue
        if block is not None and leftover:
            yield frames.tool_input_delta(block["index"], leftover)
    tool_arg_buffers.clear()

    if open_block is not None:
        yield frames.block_stop(open_block["index"])
        _set_open(None)

    # Precedence: a tool call ends the turn for the agent loop; an explicit
    # non-default terminal (max_tokens, content-filter refusal) outranks a
    # generic completion; a refusal content block outranks a plain
    # end_turn (the upstream still reports status=completed on refusals).
    if explicit_stop == "max_tokens":
        # Do not hide truncation behind a tool-use terminal. The shared
        # route guard must see it before releasing executable tool blocks.
        stop_reason = explicit_stop
    elif saw_tool_use:
        stop_reason = "tool_use"
    elif explicit_stop is not None and explicit_stop != "end_turn":
        stop_reason = explicit_stop
    elif saw_refusal:
        stop_reason = "refusal"
    elif explicit_stop is not None:
        stop_reason = explicit_stop
    else:
        stop_reason = "end_turn"

    uncached_input_tokens = max(input_tokens - cache_read - cache_create, 0)
    yield frames.message_delta(stop_reason, {
        "input_tokens": uncached_input_tokens,
        "output_tokens": output_tokens or 0,
        "cache_creation_input_tokens": cache_create or 0,
        "cache_read_input_tokens": cache_read or 0,
        **({"cache_write_pricing_complete": cache_write_pricing_complete}
           if reports_cache_write_usage else {}),
        # TASK-1586: OpenAI's exact reasoning share of output.
        **({"reasoning_output_tokens": reasoning_tokens}
           if reasoning_tokens is not None else {}),
    })
    yield frames.message_stop()
