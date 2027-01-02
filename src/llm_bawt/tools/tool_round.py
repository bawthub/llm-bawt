"""The one tool round every chat-bot loop runs (TASK-3488).

Native streaming, ReAct streaming and the non-stream ``ToolLoop`` each own
only their model call and how a round goes back to the provider. Everything
between "the model asked for these calls" and "here are their results" lives
here: the round limit and limit reply, argument checks, refusal results,
parallel reads, Stop between calls, and the ``tool_call``/``tool_result``
events the service's interceptor records.
"""
from __future__ import annotations

import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Callable, Generator, Iterator, Sequence

from agent_bridge.tool_results import ToolResultPayload

from .call_batch import can_run_in_parallel, run_parallel, timed_call
from .parser import (
    ToolCall, format_tool_result, missing_required_arguments, parse_tool_arguments,
    strip_tool_result_tags, tool_result_is_error,
)

logger = logging.getLogger(__name__)

DEFAULT_MAX_ITERATIONS = 20
UNLIMITED_ITERATIONS_CAP = 100
HA_MAX_ITERATIONS = 3
#: The reply when a loop runs out of rounds before the model answers
#: (TASK-3483): never an empty reply.
TOOL_LIMIT_REPLY = "I reached the tool limit before completing the request."

#: The stored picture named in a ``generate_image`` result. A prompt echoed in
#: the same JSON has its quotes escaped, so it can't match.
_MADE_PICTURE = re.compile(r'(?<!\\)"asset_id":\s*"(ma_[0-9A-Z]{26})"')


def pictures_made(name: str, raw: str) -> list[dict]:
    """Attachment refs of the pictures a call made for the user (TASK-4121)."""
    if name != "generate_image" or tool_result_is_error(raw):
        return []
    return [{"asset_id": asset_id, "kind": "image"}
            for asset_id in dict.fromkeys(_MADE_PICTURE.findall(raw))]


def tool_round_limit(config, ha_mode: bool = False) -> int:
    """The one tool-round limit every loop uses: MAX_TOOL_CALLS_PER_TURN.

    0 means unlimited, capped at a sane maximum. Home Assistant voice turns
    stay at a few rounds: a device command never needs more.
    """
    configured = getattr(config, "MAX_TOOL_CALLS_PER_TURN", DEFAULT_MAX_ITERATIONS) if config else DEFAULT_MAX_ITERATIONS
    limit = configured if configured and configured > 0 else UNLIMITED_ITERATIONS_CAP
    return min(limit, HA_MAX_ITERATIONS) if ha_mode else limit


def restore_loaded_tools(executor, messages) -> list[str]:
    """Start-of-turn step every loop runs: tools an earlier turn's tool_search
    loaded stay loaded (TASK-3482), whichever path the turn takes."""
    restore = getattr(executor, "restore_loaded_tools", None)
    restored = restore(messages) if restore else []
    if restored:
        logger.info("Restored %d loaded tools from history: %s", len(restored), ", ".join(restored))
    return restored


@dataclass
class RoundCall:
    """One call of a round, ready to run or already refused."""

    name: str
    #: Parsed arguments, as shown on the call's events.
    arguments: Any
    #: Id on the call's events and, for native paths, its continuation.
    call_id: str
    #: What the executor runs. Its ``tool_use_id`` is the only id the MCP
    #: signer sees: the provider's, or a text call's turn-unique id.
    call: ToolCall
    #: Why the call must not run; it then gets this as an error result.
    error: str | None = None


def native_call(tc: dict, *, tools_schema=None, truncated: bool = False) -> RoundCall:
    """A provider ``tool_calls`` entry as a round call.

    Unusable arguments (bad JSON, cut off at the output limit, a missing
    required parameter) refuse the call. A provider that omits the id gets
    one for display and continuation; the signer still sees none.
    """
    func = tc.get("function", {}) or {}
    name = func.get("name", "")
    args, error = parse_tool_arguments(func.get("arguments", "{}"), truncated=truncated)
    if error is None:
        error = missing_required_arguments(name, args, tools_schema)
    provider_id = str(tc.get("id") or "")
    return RoundCall(
        name=name, arguments=args, call_id=provider_id or f"call_{uuid.uuid4().hex[:8]}",
        call=ToolCall(name=name, arguments=args, raw_text="", tool_use_id=provider_id),
        error=error,
    )


def text_call(tc, call_id: str) -> RoundCall:
    """A parsed text-format call (ReAct, XML) as a round call.

    Text has no provider id, so ``call_id`` (unique within the turn) is both
    the display id and what its MCP call is signed with.
    """
    arguments = tc.arguments if isinstance(tc.arguments, dict) else {"raw": tc.arguments}
    return RoundCall(
        name=tc.name, arguments=arguments, call_id=call_id,
        call=ToolCall(name=tc.name, arguments=tc.arguments, raw_text=tc.raw_text or "",
                      tool_use_id=call_id),
        error=getattr(tc, "args_error", None),
    )


def run_round(
    executor,
    calls: Sequence[RoundCall],
    *,
    response_id: str | None = None,
    trigger_message_id: str | None = None,
    cancelled: Callable[[], bool] = lambda: False,
    gate: Callable[[RoundCall], str | None] | None = None,
) -> Generator[dict, None, list[str] | None]:
    """Run one response's calls, yielding their events in call order.

    Returns each call's raw result (a ``<tool_result>`` envelope), or None
    when Stop ended the turn before every call started. Refused calls never
    run. Reads from one response run side by side; anything else runs in the
    model's order with a Stop check before each call. ``gate`` may refuse a
    call at the moment it would start (an expired time budget).
    """

    def call_event(rc: RoundCall) -> dict:
        # Same item contract as agent bridges: the ToolEventInterceptor
        # flushes preceding text, persists and publishes tool_start.
        return {"event": "tool_call", "name": rc.name, "arguments": rc.arguments,
                "tool_use_id": rc.call_id, "trigger_message_id": trigger_message_id,
                "response_id": response_id}

    def result_events(rc: RoundCall, raw: str) -> Iterator[dict]:
        pictures = pictures_made(rc.name, raw)
        # Read the status before stripping its wrapper tag.
        text = strip_tool_result_tags(raw) or ""
        payload = None
        if rc.call.images:  # the saved call says how many pictures the text leaves out
            payload = {**ToolResultPayload.from_producer(text).to_dict(), "media_blocks": len(rc.call.images)}
        yield {"event": "tool_result", "name": rc.name, "arguments": rc.arguments,
                "result": text, **({"tool_result_payload": payload} if payload else {}),
                "is_error": tool_result_is_error(raw),
                "tool_use_id": rc.call_id, "trigger_message_id": trigger_message_id,
                "response_id": response_id, **({"attachments": pictures} if pictures else {})}
        if pictures:  # shown on the reply too, as agent bridges do
            yield {"event": "attachments", "attachments": pictures}

    def execute(rc: RoundCall) -> str:
        refusal = gate(rc) if gate else None
        if refusal:
            return format_tool_result(rc.name, None, error=refusal)
        return executor.execute(rc.call)

    def refuse(rc: RoundCall) -> str:
        logger.warning("Tool %s not executed: %s", rc.name, rc.error)
        return format_tool_result(rc.name, None, error=rc.error)

    if not any(rc.error for rc in calls) and can_run_in_parallel(executor, [rc.name for rc in calls]):
        # Reads only: start them all, report in order.
        for rc in calls:
            yield call_event(rc)
        if cancelled():
            return None
        results = run_parallel([(rc.name, lambda rc=rc: execute(rc)) for rc in calls])
        for rc, raw in zip(calls, results):
            yield from result_events(rc, raw)
        return results

    results = []
    for rc in calls:
        if cancelled():
            return None
        yield call_event(rc)
        raw = refuse(rc) if rc.error else timed_call(rc.name, lambda rc=rc: execute(rc))
        results.append(raw)
        yield from result_events(rc, raw)
    return results


def drain(round_events: Iterator[dict]):
    """Run a round without passing its events on; returns its results."""
    while True:
        try:
            next(round_events)
        except StopIteration as done:
            return done.value


def call_details(calls: Sequence[RoundCall], results: Sequence[str], iteration: int) -> list[dict]:
    """Per-call detail rows for paths that record calls without events."""
    return [
        {"tool": rc.name, "parameters": rc.arguments, "result": raw,
         "is_error": tool_result_is_error(raw), "iteration": iteration}
        for rc, raw in zip(calls, results)
    ]
