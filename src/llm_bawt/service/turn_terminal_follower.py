"""Request-local lease heartbeat, including blocking session-setup windows."""
from __future__ import annotations

import logging
from threading import Event, Lock, Thread, current_thread

from sqlalchemy.exc import OperationalError

from .turn_execution import TurnExecution, TurnExecutionDetached, turn_executions
from .turn_terminal_protocol import FollowerFenceLost, FollowerLease, RENEW_SECONDS, TurnTerminalProtocol

log = logging.getLogger(__name__)


class TerminalFollower:
    """Carry the admission token; never claim a healthy turn a second time.

    A dedicated heartbeat is intentional: setup can block the asyncio loop on
    session locks, history or reset work. Losing observation detaches a bridge
    reader without cancelling/rerunning its SDK run. Native providers also get
    the existing cooperative cancellation signal.
    """

    def __init__(self, protocol, lease: FollowerLease, execution):
        if lease.turn_id != execution.turn_id:
            raise ValueError("follower lease does not belong to this execution")
        self.protocol = protocol
        self.execution = execution
        self._lease = lease
        self._lock = Lock()
        self._stop = Event()
        self._lost = Event()
        self._thread: Thread | None = None
        self._started = False
        execution.terminal_follower = self

    @property
    def lease(self) -> FollowerLease:
        with self._lock:
            return self._lease

    def start(self) -> TerminalFollower:
        """Confirm the INSERT token now, then renew through every setup wait."""
        if self._started or self._stop.is_set():
            raise RuntimeError("follower cannot be started twice or after close")
        self._started = True
        try:
            self.execution.check_detached()
            self._renew()
            self.execution.check_detached()
        except Exception:
            self._detach()
            raise
        self._thread = Thread(
            target=self._run, name=f"turn-follower-{self.lease.turn_id}", daemon=True,
        )
        self._thread.start()
        return self

    def _renew(self) -> None:
        renewed = self.protocol.renew(self.lease)
        with self._lock:
            self._lease = renewed

    def _detach(self) -> None:
        self._lost.set()
        self._stop.set()
        self.execution.detach()
        if not self.execution.is_agent:
            self.execution.request_cancel()

    def _run(self) -> None:
        while not self._stop.wait(RENEW_SECONDS):
            if self.execution.detach_requested():
                self._stop.set()
                return
            try:
                self._renew()
            except Exception:
                # A transport failure is not proof of a new owner, but is also
                # not authority to keep observing/writing with an unrenewed lease.
                # The protocol's fenced recovery path decides what happens next.
                log.warning(
                    "Follower renewal failed; detaching turn %s",
                    self.lease.turn_id, exc_info=True,
                )
                self._detach()
                return

    def check(self) -> None:
        """Setup/worker must stop before further side effects after fence loss."""
        if self._lost.is_set() or self._stop.is_set():
            raise TurnExecutionDetached()
        self.execution.check_detached()

    def write_partial(self, *, text_value: str, reasoning: str | None = None) -> None:
        """Checkpoint observed content under this exact admission lease."""
        self._checkpoint(self.protocol.write_partial, text_value=text_value, reasoning=reasoning)

    def record_progress(self, *, request_payload: dict | None = None, token_usage: dict | None = None) -> None:
        """Record the sent prompt or the usage so far under this lease."""
        self._checkpoint(
            self.protocol.record_progress, request_payload=request_payload, token_usage=token_usage)

    def _checkpoint(self, write, **fields) -> None:
        self.check()
        try:
            write(self.lease, **fields)
        except FollowerFenceLost as exc:
            # A synchronous write can discover lease loss before the heartbeat.
            # No more text, tools or events may leave this observation worker.
            self._detach()
            raise TurnExecutionDetached() from exc
        except OperationalError:
            # TASK-2402: a transient row lock timeout must not kill a healthy
            # turn. Each checkpoint carries the full state so far, so the next
            # one (or the terminal commit) catches up; the heartbeat still
            # owns fence-loss detection.
            log.warning("Skipped checkpoint for turn %s", self.lease.turn_id, exc_info=True)

    def close(self, *, timeout: float = 5.0) -> bool:
        """Stop heartbeats without pretending the provider itself has exited.

        No claim is released here: existing worker-exit safety stays independent.
        False truthfully reports an in-flight DB call still finishing. Once it
        returns, the stop event prevents another renewal.
        """
        self._stop.set()
        thread = self._thread
        if thread is None:
            return True
        if thread is not current_thread():
            thread.join(timeout=timeout)
        return not thread.is_alive()

    def release(self) -> None:
        """Hand the lease back once nothing here observes or writes any more."""
        try:
            self.protocol.release(self.lease)
        except FollowerFenceLost:
            pass  # expired, committed or already another owner's
        except Exception:
            # Lease expiry still lets recovery take the turn, just later.
            log.warning("Could not release follower lease for turn %s", self.lease.turn_id, exc_info=True)


class TerminalFollowerScope:
    """Transfer lease cleanup from request setup to the actual worker.

    Setup can fail or an SSE client can leave before worker launch. After
    launch, only the real worker's finally closes the heartbeat; cancellation
    of the HTTP task must not pretend a blocked worker has exited.
    Legacy admissions return None and leave their execution lifecycle alone.
    """

    def __init__(self, store):
        self.store = store
        self.follower: TerminalFollower | None = None
        self._launched = False
        self._inference_started = False
        self._closed = False
        self._on_close = None
        self._turn_id: str | None = None

    def admitted(self, lease, *, turn_id: str, cancel_event: Event, is_agent: bool, on_close=None):
        self._turn_id = turn_id
        if lease is None:
            return
        if not isinstance(lease, FollowerLease):
            raise TypeError("terminal admission returned an invalid follower lease")
        execution = TurnExecution(turn_id, cancel_event, is_agent=is_agent, store=self.store)
        follower = TerminalFollower(TurnTerminalProtocol(self.store), lease, execution)
        turn_executions.register(execution)
        self.follower = follower
        self._on_close = on_close
        try:
            follower.start()
        except BaseException:
            self.close_if_unlaunched()
            raise

    def close_if_unlaunched(self):
        if not self._launched:
            self._close()

    def record_in_process_start(self):
        """Write-ahead for a turn no bridge runs; a failed write stops the turn. Blocking."""
        follower = self.follower
        if follower is not None and not follower.execution.is_agent:
            self.store.record_in_process_start(
                turn_id=follower.execution.turn_id, follower_lease=follower.lease,
            )

    def begin_inference(self):
        if self.follower is not None:
            self.follower.check()
        self.record_in_process_start()
        self._inference_started = True

    def fail_setup(self, error_text: str, *, from_worker: bool = False):
        """Fence an actual pre-launch failure; a prior Stop/owner still wins."""
        if self.follower is None or (
            self._launched and (not from_worker or self._inference_started)
        ):
            return
        try:
            self.follower.protocol.commit(
                self.follower.lease, status="error", end_reason="setup_error",
                error_text=error_text,
            )
        except FollowerFenceLost:
            # Neither claim a new token nor interrupt a newer owner's work.
            return
        except Exception:
            # Preserve the original setup error. Durable lease expiry allows
            # recovery to finish a failed write once the database is reachable.
            log.warning("Could not commit pre-launch terminal failure", exc_info=True)

    def abandon_unlaunched(self):
        """Settle an admitted turn whose caller left before launch (TASK-2541).

        Leased turns commit ``cancelled``/``aborted`` under the lease; legacy
        turns close only while still open. Either way a prior Stop or another
        owner's outcome wins, and nothing launched is touched.
        """
        if self._launched or self._inference_started or self._turn_id is None:
            return
        if self.follower is None:
            try:
                self.store.abandon_open_legacy_turn(self._turn_id)
            except Exception:
                log.warning("Could not close abandoned pre-launch turn", exc_info=True)
            return
        if self.follower.execution.detach_requested():
            # TASK-3736: the app is shutting down; nobody gave up on this turn.
            # Leave it open so recovery ends it as never run and it is resent.
            return
        try:
            self.follower.protocol.commit(
                self.follower.lease, status="cancelled", end_reason="aborted",
            )
        except FollowerFenceLost:
            return
        except Exception:
            # Lease expiry still lets recovery settle it once the DB is back.
            log.warning("Could not commit abandoned pre-launch turn", exc_info=True)

    def _close(self):
        follower = self.follower
        if follower is None or self._closed:
            return
        self._closed = True
        follower.close()
        execution = follower.execution
        if execution.detach_requested():
            # Shutdown left the turn open for the next process (TASK-3736).
            follower.release()
        # Never remove a different execution that owns the same key.
        if turn_executions.get(execution.turn_id) is execution:
            turn_executions.remove(execution.turn_id)
        if self._on_close is not None:
            self._on_close()

    def launch_worker(self, loop, worker, *, execution=None):
        if self.follower is None:
            self._launched = True  # legacy: the worker owns the row from here
            return (
                execution.launch_worker(loop, worker) if execution is not None
                else loop.run_in_executor(None, worker)
            )
        self.follower.check()

        def run():
            try:
                return worker()
            finally:
                self._close()

        self._launched = True
        try:
            return self.follower.execution.launch_worker(loop, run)
        except BaseException:
            self._launched = False
            self._close()
            raise
