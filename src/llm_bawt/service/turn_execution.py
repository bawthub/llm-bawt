"""Request-local execution handles, shared by stream workers and Stop.

A handle is registered before turn_start and retired only after finalization.
Cancellation is cooperative for native synchronous providers: acceptance does
not claim a blocked provider/tool has stopped. Bridge dispatch has a handshake
so Stop during setup cannot race ahead of chat.send and get lost.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from threading import Event, Lock, Thread
from typing import Any

from agent_bridge.logfmt import carry_log_context
from agent_bridge.run_contract import RunTerminal

from ..delivery.turn_gates import execution_exit_record, stamp_turn_exit

log = logging.getLogger(__name__)

# A turn holds its thread until it ends, so turns never share the event loop's
# default pool, which every short database call and Stop itself need. Threads
# start on demand; the limit is only a ceiling on simultaneous turns.
TURN_WORKERS = ThreadPoolExecutor(max_workers=256, thread_name_prefix="turn")


def exit_record_from_terminal(raw: Mapping[str, Any] | None) -> dict[str, Any] | None:
    """B1 source (a): the ``execution_exit`` record a ``RUN_TERMINAL`` proves.

    ``raw`` is ``RunTerminal.to_dict()``, or ``{}`` for a pre-contract bridge
    (never evidence). The record keeps the terminal's ``teardown.exited`` as
    is: only ``True`` drains, and ``False``/``None`` are named blockers.
    """
    if not raw:
        return None
    terminal = RunTerminal.from_dict(raw)
    return execution_exit_record(source="a", request_id=terminal.request_id, backend=terminal.backend,
                                 boot_id=terminal.boot_id, exited=terminal.teardown.exited)


class TurnExecutionCancelled(Exception):
    """The owning worker observed its request's cancellation."""


class TurnExecutionDetached(Exception):
    """The worker let go of a still-running bridge run for process shutdown."""


class TurnExecution:
    def __init__(self, turn_id: str, cancel_event: Event, *, is_agent: bool, store):
        self.turn_id = turn_id
        self.cancel_event = cancel_event
        self.is_agent = is_agent
        self.store = store
        self.terminal_follower = None
        self.backend: str | None = None
        self.session_key: str | None = None
        self.request_id: str | None = None
        self._dispatched = False
        self._lock = Lock()
        # TASK-1286: detach is a shutdown signal, separate from cancel_event
        # (which agent streams ignore by design). A detached worker stops
        # reading its bridge run and exits without any terminal write, so the
        # next process can reattach to the same run.
        self._detach = Event()
        self._detached_exit = False
        self._worker_exited = Event()
        self._stream_thread: Thread | None = None

    def check_cancelled(self) -> None:
        if self.cancel_event.is_set():
            raise TurnExecutionCancelled()

    # ── Shutdown detach (TASK-1286) ──────────────────────────────────────

    def launch_worker(self, loop, worker: Callable[[], Any]):
        """Run ``worker`` on :data:`TURN_WORKERS`; record when it has returned.

        ``_worker_exited`` is set only after ``worker`` itself returns or
        raises, so no asyncio-side cancel or timeout can fake an exit.
        """
        def run():
            try:
                return worker()
            finally:
                self._worker_exited.set()

        return loop.run_in_executor(TURN_WORKERS, carry_log_context(run))

    def attach_stream_thread(self, thread: Thread) -> None:
        """The bridge stream thread reading this run's Redis stream."""
        with self._lock:
            self._stream_thread = thread

    def detach(self) -> None:
        self._detach.set()

    def detach_requested(self) -> bool:
        return self._detach.is_set()

    def check_detached(self) -> None:
        if self._detach.is_set():
            raise TurnExecutionDetached()

    def mark_detached_exit(self) -> None:
        """The worker abandoned its stream because of detach; skip terminal writes."""
        self._detached_exit = True

    @property
    def detached_exit(self) -> bool:
        return self._detached_exit

    def worker_exited(self) -> bool:
        return self._worker_exited.is_set()

    def confirmed_stopped(self) -> bool:
        """The worker has returned and the stream thread is dead, both checked directly."""
        with self._lock:
            thread = self._stream_thread
        return self._worker_exited.is_set() and (thread is None or not thread.is_alive())

    def bind_bridge(
        self, *, backend: str, session_key: str, request_id: str, steer_caps: str | None = None,
    ) -> None:
        # Persist the actual request-local identity before command publication,
        # never from the bot's shared _active_request_id or first model output.
        # ``steer_caps`` (TASK-1243) is the run's encoded steer capabilities.
        self.terminal_follower.check()
        self.store.bind_agent_bridge(
            turn_id=self.turn_id, backend=backend, request_id=request_id, session_key=session_key,
            steer_caps=steer_caps, follower_lease=self.terminal_follower.lease,
        )
        with self._lock:
            self.backend, self.session_key, self.request_id = backend, session_key, request_id
        self.check_cancelled()

    def begin_publication(self) -> None:
        """Last step before chat.send: a detached worker stops here, unsent (TASK-3736).

        Publish right after this returns. Detach is not checked again, so a
        command recorded as sending is always sent unless the process dies.
        """
        self.check_detached()
        from .turn_terminal_protocol import FollowerFenceLost

        try:
            self.store.record_command_sending(
                turn_id=self.turn_id, request_id=self.request_id,
                follower_lease=self.terminal_follower.lease,
            )
        except FollowerFenceLost as exc:
            self.detach()
            raise TurnExecutionDetached() from exc

    def resume_bridge(self, *, backend: str, session_key: str, request_id: str) -> None:
        """Adopt a run an earlier process dispatched (TASK-3745), so Stop reaches it.

        The turn row already holds this binding; nothing is written or sent.
        """
        with self._lock:
            self.backend, self.session_key, self.request_id = backend, session_key, request_id
            self._dispatched = True

    def record_exit(self, terminal: Mapping[str, Any] | None) -> bool:
        """Stamp this run's terminal on the turn row (B1 source (a), at settle).

        Never raises: a missing stamp only leaves a quiesce waiting, and the
        (b)/(c) sweep can still prove the exit. Returns whether it stamped.
        """
        engine = getattr(self.store, "engine", None)
        try:
            record = exit_record_from_terminal(terminal)
            if record is None or engine is None:
                return False
            with engine.begin() as conn:
                return stamp_turn_exit(conn, self.turn_id, record)
        except ValueError:  # RunContractError included: a malformed terminal or record
            log.error("Unusable run terminal for turn %s: %r", self.turn_id, terminal)
        except Exception:
            log.exception("Could not stamp the run terminal for turn %s", self.turn_id)
        return False

    def record_accept(self, accepted: Mapping[str, Any] | None) -> bool:
        """Durably record which bridge boot accepted this run (``RUN_ACCEPTED``, TASK-1233 B1 (b)).

        Never raises into the stream worker: a missing record only means the
        sweep's restart proof falls back to its own sighting, or the quiesce
        times out. Returns whether it wrote the record.
        """
        from .run_accepts import record_accept

        try:
            return record_accept(getattr(self.store, "engine", None), accepted, request_id=self.request_id)
        except ValueError:  # RunContractError included: a malformed or foreign payload
            log.error("Unusable RUN_ACCEPTED for turn %s: %r", self.turn_id, accepted)
        except Exception:
            log.exception("Could not record RUN_ACCEPTED for turn %s", self.turn_id)
        return False

    def dispatched(self) -> bool:
        with self._lock:
            self._dispatched = True
            return self.cancel_event.is_set()

    def request_cancel(self) -> bool:
        """Signal the owner; return whether an already-sent bridge needs RPC."""
        with self._lock:
            self.cancel_event.set()
            return self.is_agent and self._dispatched


class TurnCancel(Event):
    """Asks a turn to stop, and remembers when a newer message was the reason."""

    replaced = False

    def replace(self) -> None:
        if not self.is_set():  # a Stop that came first stays a Stop
            self.replaced = True
        self.set()


class TurnExecutions:
    def __init__(self):
        self._lock = Lock()
        self._turns: dict[str, TurnExecution] = {}

    def register(self, execution: TurnExecution) -> None:
        with self._lock:
            if execution.turn_id in self._turns:
                raise ValueError("Turn execution already registered")
            self._turns[execution.turn_id] = execution

    def get(self, turn_id: str) -> TurnExecution | None:
        with self._lock:
            return self._turns.get(turn_id)

    def remove(self, turn_id: str) -> None:
        with self._lock:
            self._turns.pop(turn_id, None)

    def active_ids(self) -> list[str]:
        with self._lock:
            return list(self._turns)

    def detach_agents(self) -> list[TurnExecution]:
        """Detach every registered agent turn so the process can exit (TASK-1286).

        A turn is registered before its worker launches (the turn_start work
        in between awaits), so an agent turn in that window is detached too:
        its worker then sees the detach before publishing anything. Returns
        every detached execution; only those whose exit is later confirmed
        may have their claim released.
        """
        with self._lock:
            executions = [e for e in self._turns.values() if e.is_agent]
        for execution in executions:
            execution.detach()
        return executions


turn_executions = TurnExecutions()
