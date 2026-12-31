"""Transient per-turn phase for live UI status (TASK-1074).

One :class:`TurnPhaseTracker` per send request owns "what is the turn doing
right now?" — waiting on the model, reasoning, compacting, retrying, etc. It
publishes ``UPSTREAM_STATUS`` events only on transitions. Phase is display
state: it is never appended to the response text, persisted to history, or
replayed. The app keeps only the last phase per active turn (with a TTL) so a
client joining mid-turn can render it.

The tracker never tracks tools itself: the :class:`TurnWatchdog` already owns
the open-tool set, and callers pass that in.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from enum import StrEnum
from typing import Any

# No SDK message for this long while the model (not a tool) owns the turn
# reads as a stall. Detection resolution is the watchdog health interval.
STALL_AFTER_SECONDS = 90.0

PhasePublisher = Callable[[str, dict[str, Any]], None]


class TurnPhase(StrEnum):
    WAITING_MODEL = "waiting_model"
    REASONING = "reasoning"
    COMPACTING = "compacting"
    STALLED = "stalled"
    RETRYING = "retrying"
    RECONNECTING = "reconnecting"
    STREAMING = "streaming"
    WAITING_BACKGROUND = "waiting_background"


PHASE_TEXT: dict[TurnPhase, str] = {
    TurnPhase.WAITING_MODEL: "Waiting on model",
    TurnPhase.REASONING: "Thinking",
    TurnPhase.COMPACTING: "Compacting conversation",
    TurnPhase.STALLED: "Model stalled",
    TurnPhase.RETRYING: "Retrying model request",
    TurnPhase.RECONNECTING: "Upstream stalled; reconnecting",
    TurnPhase.STREAMING: "Streaming",
    TurnPhase.WAITING_BACKGROUND: "Waiting on a background command",
}

# Phases that already explain a silent SDK; a quiet stretch is not a stall.
_SILENCE_EXPLAINED = frozenset(
    {TurnPhase.COMPACTING, TurnPhase.RETRYING, TurnPhase.RECONNECTING, TurnPhase.STALLED}
)

# Phases that interrupt another phase; leaving one resumes what it interrupted.
_TROUBLE = frozenset({TurnPhase.RETRYING, TurnPhase.RECONNECTING, TurnPhase.STALLED})

# Proxy trouble ``state`` values (adapters/base.py, chatgpt_transport.py) →
# phase. ``waiting`` (a fresh proxy request) and ``recovered`` (output flows
# again) are exits, handled in :meth:`TurnPhaseTracker.on_proxy_status`.
_PROXY_STATES: dict[str, TurnPhase] = {
    "stalled": TurnPhase.STALLED,
    "retrying": TurnPhase.RETRYING,
    "reconnecting": TurnPhase.RECONNECTING,
}
_PROXY_DETAIL = (
    "attempt", "next_attempt", "max_attempts", "transport",
    "fallback_transport", "stall_phase", "productive_idle_seconds",
    "elapsed_seconds", "provider",
)

# SDK stream content blocks → phase.
_BLOCK_PHASES: dict[str, TurnPhase] = {
    "thinking": TurnPhase.REASONING,
    "redacted_thinking": TurnPhase.REASONING,
    "text": TurnPhase.STREAMING,
    "tool_use": TurnPhase.STREAMING,
}


def _short_name(description: str, limit: int = 100) -> str:
    """One short line: an unnamed command's description is its whole script."""
    line = next((part.strip() for part in description.splitlines() if part.strip()), "")
    return line if len(line) <= limit else f"{line[:limit - 1].rstrip()}…"


def stopped_commands_note(tasks: list[str]) -> str:
    """What the reply says about commands the end of the turn cuts off."""
    names = ", ".join(filter(None, map(_short_name, tasks)))
    if len(tasks) == 1:
        text = "A background command was still running when this turn ended, so it was stopped"
    else:
        text = f"{len(tasks)} background commands were still running when this turn ended, so they were stopped"
    return f"{text}: {names}" if names else f"{text}."


class TurnPhaseTracker:
    """Single owner of one request's transient phase."""

    def __init__(
        self,
        publish: PhasePublisher,
        *,
        model: str | None = None,
        context_tokens: Callable[[], int | None] | None = None,
        stall_after: float = STALL_AFTER_SECONDS,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self._publish = publish
        self.model = model
        self._context_tokens = context_tokens
        self._stall_after = stall_after
        self._clock = clock
        self.phase: TurnPhase | None = None
        self.since: float | None = None
        self._detail: dict[str, Any] = {}
        self._resume_phase: TurnPhase | None = None
        # The proxy entered the current trouble phase, so only a proxy signal
        # ends it: heartbeat pings reach the SDK while the upstream is silent.
        self._proxy_owned = False
        self._background_text: str | None = None

    # ── core ────────────────────────────────────────────────────────────

    def transition(
        self,
        phase: TurnPhase,
        *,
        text: str | None = None,
        since: float | None = None,
        **detail: Any,
    ) -> bool:
        """Enter ``phase`` (or refresh its detail); publish only on change.

        ``since`` backdates entry when the condition began before it was
        reported (a proxy stall notice fires partway into the silence).
        """
        detail = {k: v for k, v in detail.items() if v is not None}
        if phase == self.phase and detail == self._detail:
            return False
        if phase != self.phase:
            if phase in _TROUBLE and self.phase not in _TROUBLE:
                self._resume_phase = self.phase
            self._proxy_owned = False
            self.phase = phase
            self.since = since if since is not None else self._clock()
        self._detail = detail
        self._publish(text or PHASE_TEXT[phase], self.snapshot())
        return True

    def snapshot(self) -> dict[str, Any]:
        """The ``upstream_status`` payload for the current phase."""
        assert self.phase is not None
        context_tokens = self._context_tokens() if self._context_tokens else None
        return {
            **self._detail,
            "phase": self.phase.value,
            # Back-compat: pre-phase clients switch on ``state``.
            "state": self.phase.value,
            "since": self.since,
            "model": self.model,
            "context_tokens": context_tokens,
        }

    # ── SDK observations ────────────────────────────────────────────────

    def on_turn_start(self) -> None:
        self.transition(TurnPhase.WAITING_MODEL)

    def on_stream_event(self, event: dict, *, worker: str | None = None) -> None:
        """``worker`` marks a subagent's stream, which says nothing about the host."""
        if worker or event.get("type") != "content_block_start":
            return
        # Compaction runs its own model call; its stream blocks (a thinking
        # block first) must not relabel the turn "Thinking" until the SDK
        # reports compact_result.
        if self.phase == TurnPhase.COMPACTING:
            return
        block_type = (event.get("content_block") or {}).get("type")
        phase = _BLOCK_PHASES.get(block_type or "")
        if phase is not None:
            self.transition(phase)

    def on_tool_results(self, open_tools: int, *, worker: str | None = None) -> None:
        """All tool results are in: the next model call is pending."""
        if open_tools == 0 and not worker:
            self.transition(TurnPhase.WAITING_MODEL)

    def on_background_wait(self, tasks: list[str] | None) -> None:
        """The host's text is done and only background tasks hold the turn open
        (TASK-3760); ``None`` once the model runs again."""
        if tasks is None:
            if self.phase == TurnPhase.WAITING_BACKGROUND:
                self.transition(TurnPhase.WAITING_MODEL)
            elif self._resume_phase == TurnPhase.WAITING_BACKGROUND:
                self._resume_phase = TurnPhase.WAITING_MODEL
            return
        if len(tasks) > 1:
            text = f"Waiting on {len(tasks)} background tasks"
        else:
            text = PHASE_TEXT[TurnPhase.WAITING_BACKGROUND]
            if tasks and (name := _short_name(tasks[0])):
                text = f"{text}: {name}"
        self._background_text = text
        self._enter_background_wait()

    def _enter_background_wait(self) -> None:
        # ``waiting_on`` makes a changed task set a change worth publishing.
        self.transition(TurnPhase.WAITING_BACKGROUND, text=self._background_text,
                        waiting_on=self._background_text)

    def on_system_status(self, data: dict) -> None:
        """SDK ``SystemMessage`` compaction lifecycle."""
        if data.get("status") == "compacting":
            self.transition(TurnPhase.COMPACTING)
        elif data.get("compact_result") and self.phase == TurnPhase.COMPACTING:
            # Auto-compact resumes the model call; /compact ends right after.
            # The outcome rides this transition so the UI can settle the
            # compaction now instead of at turn_complete, which for an
            # auto-compact inside a long agent turn can be many minutes away.
            outcome = data.get("compact_result")
            self.transition(
                TurnPhase.WAITING_MODEL,
                compaction_outcome=outcome if outcome in ("success", "failed") else None,
            )

    def on_api_retry(self, *, attempt: Any, max_attempts: Any, error_status: Any) -> None:
        """A user-visible SDK API retry (the caller filters silent auth retries)."""
        self.transition(
            TurnPhase.RETRYING,
            attempt=attempt,
            max_attempts=max_attempts,
            error_status=error_status,
        )

    def set_context_source(self, source: Callable[[], int | None] | None) -> None:
        """Bind the per-attempt live usage publisher's resident tokens."""
        self._context_tokens = source

    def on_proxy_status(self, status: dict) -> None:
        """In-process proxy stall / retry / waiting / recovered signals.

        Trouble states enter their phase. A new ``waiting`` request, final
        ``failed`` outcome, or ``recovered`` output leaves the trouble phase;
        an exhausted retry cannot strand an amber status.
        """
        state = str(status.get("state") or "")
        phase = _PROXY_STATES.get(state)
        if phase is not None:
            since = status.get("since")
            self.transition(
                phase,
                text=status.get("message") or None,
                since=since if isinstance(since, (int, float)) else None,
                **{k: status.get(k) for k in _PROXY_DETAIL},
            )
            self._proxy_owned = True
        elif self.phase in _TROUBLE and state in {"waiting", "recovered", "failed"}:
            fallback = TurnPhase.STREAMING if state == "recovered" else TurnPhase.WAITING_MODEL
            self._resume(fallback)

    def _resume(self, fallback: TurnPhase) -> None:
        """Leave a trouble phase; compaction and a background wait outlive it."""
        resume = self._resume_phase
        if resume == TurnPhase.WAITING_BACKGROUND:
            self._enter_background_wait()
            return
        self.transition(TurnPhase.COMPACTING if resume == TurnPhase.COMPACTING else fallback)

    def on_health(self, health: dict) -> None:
        """Watchdog tick while waiting on the SDK: detect a model stall."""
        if health.get("phase") != "sdk_idle":
            return  # a tool owns the turn; silence is expected
        if self.phase is None or self.phase in _SILENCE_EXPLAINED:
            return
        waited = health.get("wait_elapsed_seconds")
        if isinstance(waited, (int, float)) and waited >= self._stall_after:
            self.transition(TurnPhase.STALLED)

    def on_sdk_message(self) -> None:
        """Any SDK message ends a stall; resume the phase it interrupted.

        Call before the type-specific observers so a fresh block start can
        still move on from the resumed phase.
        """
        if self.phase == TurnPhase.STALLED and not self._proxy_owned:
            self._resume(self._resume_phase or TurnPhase.WAITING_MODEL)
