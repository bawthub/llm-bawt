"""Bounded, read-only proof of a complete retained run for headless recovery.

This is not subscribe_run: it cannot launch inference or replay live effects.
Redis transport failures propagate; they are never evidence of an absent run.
A caller may fold events only when disposition is COMPLETE. All other outcomes
require another observation or the durable-partial incomplete-recovery path.
"""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
import json

from redis.exceptions import ResponseError

from .events import AgentEvent, AgentEventKind
from .publisher import RUN_STREAM_MAXLEN, RUN_STREAM_PREFIX
from .run_contract import DONE_FIELD, RunAccepted, RunTerminal


PAGE_ENTRIES = 32
REPLAY_BYTES = 16 * 1024 * 1024


async def _snapshot(redis, key, info):
    start = "-"
    while True:
        page = await redis.xrange(key, min=start, max=info["last-generated-id"], count=PAGE_ENTRIES)
        for row in page:
            yield _decode(row)
        if len(page) < PAGE_ENTRIES:
            return
        start = f"({_decode(page[-1][0])}"
        del page


def _compact(event: AgentEvent) -> int:
    """Keep recovery evidence, not a second copy of provider traffic.

    Only used for oversized runs. The evidence merger prefers durable tool
    results. Where those are absent, keep an explicitly marked excerpt for
    tool_context. Never turn a missing result into an observed one.
    """
    kind = event.kind
    event.tool_arguments = None
    event.tool_result_payload = None
    if kind != AgentEventKind.TOOL_END:
        event.tool_result = None
    elif event.tool_result is not None:
        text = event.tool_result
        if not isinstance(text, str):
            text = json.dumps(text, ensure_ascii=False)
        if len(text) > 4096:
            event.tool_result = text[:4096] + "\n[Tool output shortened during recovery.]"
    if kind not in (AgentEventKind.ASSISTANT_DONE, AgentEventKind.ASSISTANT_DELTA,
                    AgentEventKind.REASONING_DELTA, AgentEventKind.ERROR, AgentEventKind.UPSTREAM_STATUS):
        event.text = None
    if kind == AgentEventKind.LLM_RESPONSE:
        event.raw = {k: event.raw.get(k) for k in ("usage_state", "response_id")}
    elif kind not in (AgentEventKind.RUN_ACCEPTED, AgentEventKind.ASSISTANT_DONE,
                      AgentEventKind.ERROR, AgentEventKind.UPSTREAM_STATUS):
        event.raw = {}
    return len(json.dumps(event.to_dict(), ensure_ascii=False).encode())


class ReplayDisposition(str, Enum):
    COMPLETE = "complete"
    PENDING = "pending"
    MISSING = "missing"
    TRIMMED = "trimmed"
    INVALID = "invalid"
    LIMIT = "limit"


@dataclass(frozen=True)
class RetainedRun:
    disposition: ReplayDisposition
    reason: str
    events: tuple[AgentEvent, ...] = ()
    terminal: RunTerminal | None = None
    pending_snapshot: tuple | None = None


def _decode(value):
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, dict):
        return {_decode(key): _decode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_decode(item) for item in value]
    return value


async def _stream_info(redis, key: str) -> dict | None:
    try:
        return _decode(await redis.xinfo_stream(key))
    except ResponseError as exc:
        if str(exc).lower() == "no such key":
            return None
        raise


def _trimmed(info: dict) -> bool:
    length, added = info["length"], info["entries-added"]
    if type(length) is not int or type(added) is not int or length < 0 or added < length:
        raise ValueError("invalid stream counters")
    return added != length or info.get("max-deleted-entry-id", "0-0") != "0-0"


async def read_retained_run(
    redis, *, request_id: str, session_key: str, backend: str,
    boot_id: str | None = None, max_entries: int = RUN_STREAM_MAXLEN,
    max_payload_bytes: int = REPLAY_BYTES, previous: RetainedRun | None = None,
) -> RetainedRun:
    """Read one consistent snapshot; never wait on or mutate the bridge run stream.

    Entries are immutable, so reading pages up to the last ID seen first, with
    XINFO's trim proof still holding afterwards, equals one atomic read. Pages
    keep an oversized run from being loaded before its bounds are checked. Count and payload bounds are explicit LIMIT results, not truncated success.
    A live stream without its terminal remains PENDING for a bounded caller retry.
    """
    if not all(isinstance(value, str) and value.strip() for value in (request_id, session_key, backend)):
        raise ValueError("replay requires pinned request, session and backend")
    if type(max_entries) is not int or not 1 <= max_entries <= RUN_STREAM_MAXLEN:
        raise ValueError(f"replay max_entries must be between 1 and {RUN_STREAM_MAXLEN}")
    if type(max_payload_bytes) is not int or not 1 <= max_payload_bytes <= 16 * 1024 * 1024:
        raise ValueError("replay max_payload_bytes must be between 1 and 16 MiB")
    key = f"{RUN_STREAM_PREFIX}{request_id}"
    try:
        info = await _stream_info(redis, key)
        if info is None:
            return RetainedRun(ReplayDisposition.MISSING, "run_stream_missing")
        if _trimmed(info):
            return RetainedRun(ReplayDisposition.TRIMMED, "run_stream_trimmed_or_deleted")
        length = info["length"]
        if length > max_entries:
            return RetainedRun(ReplayDisposition.LIMIT, "run_stream_entry_limit")
        if not length:
            return RetainedRun(ReplayDisposition.PENDING, "run_stream_empty")
        snapshot = (key, session_key, backend, boot_id, max_payload_bytes, length,
                    info["first-entry"][0], info["last-generated-id"])
        if previous and previous.disposition is ReplayDisposition.PENDING and previous.pending_snapshot == snapshot:
            return previous
        events = []
        terminal = None
        seen_ids = set()
        count = size = 0
        first = last = None
        compact = False
        async for last, fields in _snapshot(redis, key, info):
            count += 1
            if count == 1:
                first = last
            if count > length:
                raise ValueError("more entries than snapshot")
            if DONE_FIELD in fields:
                if fields[DONE_FIELD] != "1" or count != length:
                    raise ValueError("terminal sentinel is not the final entry")
                terminal = RunTerminal.from_fields(fields)
                if terminal is None or terminal.request_id != request_id or terminal.backend != backend:
                    raise ValueError("missing or mismatched terminal identity")
                if boot_id is not None and terminal.boot_id != boot_id:
                    raise ValueError("terminal boot differs from durable acceptance")
                continue
            data = json.loads(fields["payload"])
            # Live readers tolerate unknown kinds. Recovery cannot silently
            # ignore a newer content-affecting kind and call the answer complete.
            AgentEventKind(data["kind"])
            event = AgentEvent.from_dict(data)
            if event.kind == AgentEventKind.RUN_TERMINAL:
                raise ValueError("terminal must come from the sentinel")
            if event.session_key != session_key or not event.event_id or event.event_id in seen_ids:
                raise ValueError("wrong session or duplicate event identity")
            seen_ids.add(event.event_id)
            if event.provider is not None and event.provider != backend:
                raise ValueError("event backend differs from pinned backend")
            if event.kind == AgentEventKind.RUN_ACCEPTED:
                accepted = RunAccepted.from_dict(event.raw)
                if accepted.request_id != request_id or accepted.backend != backend:
                    raise ValueError("acceptance identity mismatch")
                if boot_id is not None and accepted.boot_id != boot_id:
                    raise ValueError("acceptance boot mismatch")
            events.append(event)
            size += _compact(event) if compact else len(fields["payload"].encode())
            if not compact and size > max_payload_bytes and max_payload_bytes == REPLAY_BYTES:
                compact = True
                size = sum(_compact(item) for item in events)
            if size > max_payload_bytes:
                return RetainedRun(ReplayDisposition.LIMIT, "run_stream_payload_limit")
        after = await _stream_info(redis, key)
        if after is None:
            return RetainedRun(ReplayDisposition.MISSING, "run_stream_missing")
        if _trimmed(after):
            return RetainedRun(ReplayDisposition.TRIMMED, "run_stream_trimmed_or_deleted")
        if after["first-entry"][0] != info["first-entry"][0]:
            raise ValueError("stream was replaced while it was read")
        if count != length or first != info["first-entry"][0] or last != info["last-generated-id"]:
            raise ValueError("stream snapshot does not match counters")
        if terminal is None:
            return RetainedRun(ReplayDisposition.PENDING, "run_stream_not_terminal", tuple(events),
                               pending_snapshot=snapshot)
        for event in events:
            if event.kind == AgentEventKind.RUN_ACCEPTED and event.raw["boot_id"] != terminal.boot_id:
                raise ValueError("acceptance and terminal boots differ")
        return RetainedRun(ReplayDisposition.COMPLETE, "retained_terminal_run", tuple(events), terminal)
    except (ValueError, TypeError, KeyError, IndexError, AttributeError):
        return RetainedRun(ReplayDisposition.INVALID, "run_stream_invalid_or_unprovable")
