"""Upstream-status relay contract + live turn phase (TASK-1074).

Single owner of the ``upstream_status`` field list: the bridge-event relay
(``agent_backends/bridge_run_events.py``) and the unified-SSE publisher
(``service/tool_event_interceptor.py``) both go through here instead of each
enumerating fields by hand.

Turn phase is transient display state. It is never persisted or replayed;
:class:`LiveTurnPhases` keeps only the latest phase per in-flight turn in
memory so ``/v1/turn-logs?active_only=true`` can hand a mid-turn joiner the
current phase. Turns die with the app process, so memory is the right lifetime.
"""

from __future__ import annotations

import threading
import time
from typing import Any

# Fields copied from the bridge's ``upstream_status`` raw payload, in order.
# ``phase``/``since``/``model``/``context_tokens`` are the TASK-1074 phase
# contract; ``state`` mirrors ``phase`` for pre-phase clients; the rest is
# proxy/retry attempt detail.
UPSTREAM_STATUS_FIELDS: tuple[str, ...] = (
    "phase",
    "state",
    "since",
    "model",
    "context_tokens",
    "attempt",
    "next_attempt",
    "max_attempts",
    "error_status",
    "transport",
    "fallback_transport",
    "stall_phase",
    "productive_idle_seconds",
    "elapsed_seconds",
    "provider",
    # "success"/"failed" on the transition that ends a compaction.
    "compaction_outcome",
)

# What a mid-turn joiner gets as ``live_phase``.
LIVE_PHASE_FIELDS: tuple[str, ...] = ("phase", "since", "text", "model", "context_tokens", "self_hosted")

# Safety net for a turn whose ``turn_complete`` never reached the drain.
LIVE_PHASE_TTL_SECONDS = 6 * 60 * 60


def upstream_status_queue_item(event: Any) -> dict[str, Any]:
    """Bridge ``AgentEvent`` → the worker's result-queue item."""
    raw = event.raw if isinstance(event.raw, dict) else {}
    meta = raw.get("upstream_status")
    meta = meta if isinstance(meta, dict) else {}
    item: dict[str, Any] = {"event": "upstream_status", "text": event.text or ""}
    item.update({field: meta.get(field) for field in UPSTREAM_STATUS_FIELDS})
    item["provider"] = item["provider"] or event.provider
    item["trigger_message_id"] = event.trigger_message_id
    return item


def upstream_status_sse_payload(
    item: dict[str, Any],
    *,
    turn_id: str | None,
    trigger_message_id: str | None,
    bot_id: str,
    user_id: str,
    self_hosted: bool = False,
) -> dict[str, Any]:
    """Result-queue item → unified SSE ``upstream_status`` event.

    ``self_hosted``: the model runs on the user's own server, where a long wait
    usually means it is slow rather than stuck (TASK-3843).
    """
    payload: dict[str, Any] = {
        "_type": "upstream_status",
        "turn_id": turn_id,
        "trigger_message_id": item.get("trigger_message_id") or trigger_message_id,
        "bot_id": bot_id,
        "user_id": user_id,
        "text": item.get("text") or "",
        "self_hosted": self_hosted,
    }
    payload.update({field: item.get(field) for field in UPSTREAM_STATUS_FIELDS})
    payload["ts"] = time.time()
    return payload


# Phases that interrupt a compaction without ending it.
_COMPACTION_CONTINUES = frozenset({"compacting", "stalled", "retrying", "reconnecting"})


class TurnCompactions:
    """Where and when one turn compacted, so chat can mark each in the reply.

    Entries travel on every later ``upstream_status`` event (a mid-turn joiner
    gets them with ``live_phase``) and are stamped on the turn's usage, which
    is what history serves after the turn.
    """

    def __init__(self, entries: Any = None) -> None:
        self.entries: list[dict[str, Any]] = [
            dict(e) for e in entries or [] if isinstance(e, dict) and e.get("started_at") is not None
        ]

    def observe(self, item: dict[str, Any], text_offset: int) -> bool:
        """Apply one ``upstream_status`` queue item; True when an entry changed."""
        phase = item.get("phase")
        if not phase:
            return False
        last = self.entries[-1] if self.entries else None
        is_open = last is not None and last["ended_at"] is None
        now = item.get("since") or time.time()
        if phase == "compacting":
            # A retry inside a compaction re-enters the phase; a resumed run can
            # replay one that is already recorded.
            if is_open or (last is not None and now <= last["started_at"]):
                return False
            self.entries.append({
                "started_at": now, "ended_at": None, "outcome": None, "text_offset": text_offset,
            })
            return True
        if not is_open or phase in _COMPACTION_CONTINUES:
            return False
        last["ended_at"] = now
        last["outcome"] = item.get("compaction_outcome")
        return True

    @property
    def running(self) -> bool:
        return bool(self.entries) and self.entries[-1]["ended_at"] is None

    def snapshot(self) -> list[dict[str, Any]]:
        return [dict(e) for e in self.entries]

    def stamp(self, usage: Any) -> Any:
        """The usage with this turn's compactions recorded on it."""
        if not self.entries or not isinstance(usage, dict):
            return usage
        return {**usage, "compactions": self.snapshot()}


class LiveTurnPhases:
    """Latest transient phase per in-flight turn, fed by the unified drain.

    Also keeps the author ``turn_start`` announced: a turn list can be read
    before the message row that names its sender is saved. And the user's own
    messages the run hasn't read yet, so a page opened meanwhile can still
    offer their controls (TASK-5042).
    """

    def __init__(self, *, ttl: float = LIVE_PHASE_TTL_SECONDS, clock=time.time) -> None:
        self._ttl = ttl
        self._clock = clock
        self._lock = threading.Lock()  # drain on the loop, reads in threadpool
        self._phases: dict[str, tuple[float, dict[str, Any]]] = {}
        self._authors: dict[str, tuple[float, dict[str, Any]]] = {}
        self._steers: dict[str, tuple[float, dict[str, Any]]] = {}  # by message id

    def observe(self, event: dict[str, Any]) -> None:
        turn_id = event.get("turn_id")
        if not turn_id:
            return
        kind = event.get("_type")
        if kind == "upstream_status" and event.get("phase"):
            phase = {field: event.get(field) for field in LIVE_PHASE_FIELDS}
            if event.get("compactions"):
                phase["compactions"] = event["compactions"]
            with self._lock:
                self._phases[turn_id] = (self._clock() + self._ttl, phase)
                self._prune_locked()
        elif kind == "turn_start" and event.get("author"):
            with self._lock:
                self._authors[turn_id] = (self._clock() + self._ttl, event["author"])
                self._prune_locked()
        elif kind == "steer_lifecycle" and event.get("message_id"):
            self._observe_steer(turn_id, event)
        elif kind == "turn_complete":
            with self._lock:
                self._steers.pop(turn_id, None)
                self._phases.pop(turn_id, None)
                self._authors.pop(turn_id, None)

    def _observe_steer(self, turn_id: str, event: dict[str, Any]) -> None:
        """Keep a user's message from "queued" until any other state."""
        message_id = event["message_id"]
        with self._lock:
            waiting = dict(self._steers.get(turn_id, (0, {}))[1])
            if event.get("state") != "queued":
                waiting.pop(message_id, None)
            elif event.get("user_authored"):
                waiting[message_id] = {
                    "message_id": message_id, "origin": event.get("origin"),
                    "can_escalate": bool(event.get("can_escalate")), "can_cancel": bool(event.get("can_cancel")),
                }
            if waiting:
                self._steers[turn_id] = (self._clock() + self._ttl, waiting)
            else:
                self._steers.pop(turn_id, None)
            self._prune_locked()

    def waiting_steers(self, turn_id: str) -> list[dict[str, Any]]:
        """The user's messages this run holds unread, in send order."""
        return [dict(steer) for steer in (self._read(self._steers, turn_id) or {}).values()]

    def get(self, turn_id: str) -> dict[str, Any] | None:
        return self._read(self._phases, turn_id)

    def author(self, turn_id: str) -> dict[str, Any] | None:
        """The trigger's author envelope, as ``turn_start`` carried it."""
        return self._read(self._authors, turn_id)

    def _read(self, entries: dict[str, tuple[float, dict[str, Any]]], turn_id: str) -> dict[str, Any] | None:
        with self._lock:
            entry = entries.get(turn_id)
            if entry is None:
                return None
            expires_at, value = entry
            if expires_at <= self._clock():
                del entries[turn_id]
                return None
            return dict(value)

    def _prune_locked(self) -> None:
        now = self._clock()
        for entries in (self._phases, self._authors, self._steers):
            for turn_id in [t for t, (exp, _v) in entries.items() if exp <= now]:
                del entries[turn_id]
