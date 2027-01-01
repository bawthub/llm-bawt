"""Pure content fold for an already-proven retained run; no replay effects.

Does not choose a terminal status or persist anything. The recovery coordinator
must reconcile interaction/reset receipts and durable tools before committing.
Usage is snapshot data, never ledger ingestion. Missing/trimmed replay is not
accepted here: its caller must use durable partials, not append a replay suffix.
"""
from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass

from agent_bridge.abort_contract import END_REASON_ABORTED, abort_cause_of
from agent_bridge.events import AgentEvent, AgentEventKind as Kind
from agent_bridge.terminal_replay import ReplayDisposition, RetainedRun

from ..clients.usage_hook import is_length_stop
from ..tools.cut_off_note import cut_off_ending


@dataclass(frozen=True)
class ReplayContent:
    response_text: str
    reasoning: str
    tools: tuple[dict, ...]
    token_usage: dict | None
    attachments: tuple[dict, ...]
    assistant_done: bool
    cancelled: bool
    abort_cause: str | None
    error_text: str | None
    interactions: tuple[AgentEvent, ...]
    reset_ack: AgentEvent | None
    #: The text is the app's own confirmation of a reset, not the bot's reply.
    app_wrote: bool = False


class IncompleteReplay(ValueError):
    """Use the durable-partial error path, never promote deltas to success."""


def _live_text(events, aggregate: str) -> str:
    """The aggregate with the paragraph breaks the live stream puts after tools.

    The live path stores a blank line between a top-level tool call and the text
    that follows it, and every recorded tool offset counts those breaks. The
    deltas only place the breaks; when they do not match the start of the
    aggregate, the aggregate is used as is. Same rule as ``ToolEventInterceptor``.
    """
    parts: list[str] = []
    raw = 0
    saw_tool = saw_text = False
    pending: set[str] = set()

    def add(chunk: str) -> None:
        nonlocal saw_tool, saw_text
        if chunk.strip():
            if saw_tool and saw_text:
                parts.append("\n\n")
            saw_tool, saw_text = False, True
        parts.append(chunk)

    for event in events:
        if event.kind is Kind.ASSISTANT_DELTA and event.text:
            if not aggregate.startswith(event.text, raw):
                return aggregate
            raw += len(event.text)
            add(event.text)
        elif event.kind is Kind.TOOL_PENDING:
            if event.tool_use_id not in pending:
                saw_tool = True
                pending.add(event.tool_use_id)
        elif event.kind in (Kind.TOOL_START, Kind.TOOL_END):
            pending.discard(event.tool_use_id)
            if not event.parent_tool_use_id:
                saw_tool = True
    if raw < len(aggregate):
        add(aggregate[raw:])
    return "".join(parts)


def stopped_mid_reply(events) -> bool:
    """Whether an ended run's events prove its reply was never finished (TASK-4646).

    A missing or failed ending proves nothing: a run held open by a background
    command can fail minutes after its whole answer. So the bridge's record of
    each main model response decides. The reply is unfinished when the last one
    never reached its end, or ended on a tool call no later response followed.
    A backend that records no responses is unknown, which is False.
    """
    response = None
    unfinished = used_tool = False
    for event in events:
        raw = event.raw or {}
        if event.kind is Kind.ASSISTANT_DONE and raw.get("end_reason") != END_REASON_ABORTED:
            return False
        if event.parent_tool_use_id:
            continue
        if event.kind is Kind.LLM_RESPONSE:
            if raw.get("usage_state") == "final":
                if raw.get("response_id") == response:
                    unfinished = used_tool
            elif raw.get("response_id") != response:
                response, unfinished, used_tool = raw.get("response_id"), True, False
        elif event.kind in (Kind.TOOL_PENDING, Kind.TOOL_START, Kind.TOOL_END) and response is not None:
            unfinished = used_tool = True
    return unfinished


def reply_finished(events) -> bool:
    """Whether an ended run's events prove its whole reply was out before it ended."""
    responded = any(event.kind is Kind.LLM_RESPONSE and not event.parent_tool_use_id for event in events)
    done = any(event.kind is Kind.ASSISTANT_DONE for event in events)
    return done or (responded and not stopped_mid_reply(events))


def fold_retained_run(replay: RetainedRun, ending: str | None = None) -> ReplayContent:
    """Rebuild from the aggregate, without model, tool, DB or UI calls.

    Retention proof cannot detect a producer's failed XADD. Exactly one full
    ASSISTANT_DONE is the text/usage/attachments authority, not the delta sum.
    ERROR-only, absent or ambiguous aggregates use the durable-partial error
    path instead. Tool completeness still requires durable-record reconciliation.
    ``ending`` is the paragraph BawtHub puts at the end of this reply.
    """
    if replay.disposition is not ReplayDisposition.COMPLETE or replay.terminal is None:
        raise IncompleteReplay("content fold requires proven complete retained replay")
    aggregates = [event for event in replay.events if event.kind is Kind.ASSISTANT_DONE]
    if len(aggregates) != 1 or not isinstance(aggregates[0].text, str):
        raise IncompleteReplay("recovery requires one full assistant aggregate")
    aggregate = aggregates[0]
    reasoning: list[str] = []
    tools: dict[str, dict] = {}
    attachments: dict[str, dict] = {}
    interactions: list[AgentEvent] = []
    token_usage = None
    assistant_done = cancelled = False
    error_text = None

    for event in replay.events:
        kind = event.kind
        if kind is Kind.REASONING_DELTA:
            reasoning.append(event.text or "")
        elif kind is Kind.ASSISTANT_DONE:
            assistant_done = True
            cancelled = cancelled or (event.raw or {}).get("end_reason") == "aborted"
        elif kind in (Kind.TOOL_START, Kind.TOOL_END):
            # Anonymous observations are kept separately rather than guessing
            # a name/LIFO pairing across concurrent calls. Durable reconciliation
            # can match the SDK id; a replay event id is a stable fallback.
            key = event.tool_use_id or event.event_id
            call = tools.setdefault(key, {"tool_use_id": event.tool_use_id, "event_id": event.event_id})
            if event.tool_name:
                call["name"] = event.tool_name
            if event.tool_arguments is not None:
                call["arguments"] = deepcopy(event.tool_arguments)
            if kind is Kind.TOOL_END:
                call.update(result=deepcopy(event.tool_result),
                            tool_result_payload=deepcopy(event.tool_result_payload),
                            is_error=event.tool_error, result_observed=True,
                            attachments=deepcopy(event.attachments))
        elif kind is Kind.ERROR:
            error_text = event.text or "Bridge run failed."
        elif kind in (Kind.APPROVAL_REQUIRED, Kind.AWAIT_TOOL_RESULT):
            # Evidence only: the caller reads existing receipts, never invokes
            # the live interception/persistence handlers a second time.
            interactions.append(deepcopy(event))
        if kind in (Kind.ASSISTANT_DONE, Kind.USAGE_UPDATE, Kind.ERROR) and event.token_usage:
            token_usage = deepcopy(event.token_usage)
        if kind is Kind.ASSISTANT_DONE:
            for ref in event.attachments or ():
                if isinstance(ref, dict) and ref.get("asset_id"):
                    attachments[str(ref["asset_id"])] = deepcopy(ref)
    text = _live_text(replay.events, aggregate.text)
    if ending and not cancelled and error_text is None:
        text += cut_off_ending(text, ending)
    if is_length_stop((aggregate.raw or {}).get("finish_reason")):
        text += cut_off_ending(text)  # as the live stream ends it
    return ReplayContent(
        response_text=text, reasoning="".join(reasoning),
        tools=tuple(tools.values()), token_usage=token_usage,
        attachments=tuple(attachments.values()), assistant_done=assistant_done,
        cancelled=cancelled, abort_cause=abort_cause_of(aggregate.raw) if cancelled else None,
        error_text=error_text,
        interactions=tuple(interactions),
        reset_ack=deepcopy(aggregate) if (aggregate.raw or {}).get("new_session_ack") else None,
    )
