"""The Codex ``app-server`` JSON-RPC transport over stdio (TASK-1243 P2).

``codex app-server`` keeps a turn addressable while it runs, so the bridge can
add input to it (``turn/steer``) and stop it cleanly (``turn/interrupt``).
Every Codex turn runs on it.

The protocol is newline-delimited JSON-RPC on the child's stdin/stdout,
without the ``"jsonrpc"`` member: requests ``{"id", "method", "params"}``,
replies ``{"id", "result"}`` or ``{"id", "error"}``, notifications
``{"method", "params"}``. The server can also send requests of its own
(approvals, user input, tool calls, auth refresh). The bridge runs with
``approvalPolicy=never`` and has no client-side tools, so it answers every
one of them with a JSON-RPC error: fail closed, never an implied approval.

The pinned :data:`APP_SERVER_VERSION` is the version whose schema
(``tests/fixtures/codex_app_server/``) this client was written against. A
different binary is not trusted to speak it, and the send fails.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
from pathlib import Path
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from agent_bridge.harness_telemetry import codex_telemetry_overrides
from agent_bridge.steer_contract import JOIN_ANY, STEER_RUN_FINISHING

from .process_ledger import register_process

logger = logging.getLogger(__name__)

APP_SERVER_VERSION = "0.180.0"
CLIENT_NAME = "llm_bawt_codex_bridge"
CLIENT_VERSION = "1"

# JSON-RPC error codes. app-server answers a steer or interrupt that has no
# live turn to act on (or names the wrong one) with INVALID_REQUEST.
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601

STREAM_LIMIT_BYTES = 1024 * 1024
STDERR_TAIL_LINES = 40
#: Hard ceiling for one line from codex. Lines may outgrow the reader's buffer
#: limit (see ``read_event_line``); this only stops a runaway child from
#: growing bridge memory without bound. A full-viewport Playwright screenshot
#: event is a few MiB of base64.
MAX_EVENT_LINE_BYTES = 64 * 1024 * 1024
# Teardown escalation: close stdin (app-server exits on EOF), then SIGTERM,
# then SIGKILL, waiting this long after each step.
CLOSE_STEP_GRACE_S = 2.0
# One control RPC (steer/interrupt) must answer within this.
CONTROL_RPC_TIMEOUT_S = 10.0

INTERRUPT_SENT = "interrupt_sent"
TURN_INTERRUPTED = "turn_interrupted"
TURN_ENDED = "turn_ended"
INTERRUPT_TIMEOUT = "interrupt_timeout"
INTERRUPT_NO_TURN = "interrupt_no_turn"
# Stop reasons after which the turn is known to be over without a kill.
GRACEFUL_STOPS = frozenset({TURN_INTERRUPTED, TURN_ENDED})

# CodexAppServerRun.steer outcomes. ``steered``: app-server accepted it.
# ``steered_unconfirmed``: it was written but its reply never came, so it may
# be in the turn; the turn settles it ``started`` or ``uncertain``.
STEERED = "steered"
STEERED_UNCONFIRMED = "steered_unconfirmed"

_CLOSED = object()


class AppServerError(RuntimeError):
    """A JSON-RPC error reply. The message keeps app-server's own text, so the
    bridge's auth and session-error predicates still read it."""

    def __init__(self, method: str, code: Any, message: str) -> None:
        super().__init__(f"{method}: {message} (code {code})")
        self.method = method
        self.code = code


class AppServerClosed(RuntimeError):
    """app-server exited, or its pipe closed, before answering.

    ``sent`` is False when the request never reached app-server (it was
    already gone), so nothing it asked for can have happened; True when it was
    written and the reply was lost, so the outcome is unknown.
    """

    def __init__(self, message: str, *, sent: bool) -> None:
        super().__init__(message)
        self.sent = sent


class AppServerVersionMismatch(RuntimeError):
    """The binary is not the app-server version this client speaks."""


async def read_event_line(
    stream: asyncio.StreamReader, *, max_bytes: int = MAX_EVENT_LINE_BYTES,
) -> bytes:
    """Read one newline-terminated line of any length up to ``max_bytes``.

    ``StreamReader.readline()`` raises once a line outgrows the reader's
    buffer limit, which killed whole turns whenever a tool result carried a
    screenshot. This drains the over-limit line in buffer-sized pieces
    instead. Returns ``b""`` at EOF, or the trailing partial line if the
    stream ends without a newline (same contract as ``readline``).
    """
    parts: list[bytes] = []
    total = 0
    done = False
    while not done:
        try:
            chunk = await stream.readuntil(b"\n")
            done = True
        except asyncio.IncompleteReadError as exc:
            chunk = exc.partial
            done = True
        except asyncio.LimitOverrunError as exc:
            # The buffer holds ``exc.consumed`` bytes that contain no complete
            # line yet; take them and keep scanning for the separator.
            chunk = await stream.readexactly(exc.consumed)
        total += len(chunk)
        if total > max_bytes:
            raise RuntimeError(f"Codex event line exceeded {max_bytes} bytes; aborting turn")
        parts.append(chunk)
    return b"".join(parts)


def server_version(initialize_result: Any) -> str | None:
    """The version in ``initialize``'s ``userAgent`` (``<client>/<version> (...)``)."""
    agent = initialize_result.get("userAgent") if isinstance(initialize_result, Mapping) else None
    if not isinstance(agent, str) or "/" not in agent:
        return None
    rest = agent.split("/", 1)[1].split()
    return rest[0] if rest else None


class JsonRpcStdioClient:
    """One app-server child process and its JSON-RPC conversation."""

    def __init__(self, proc: Any) -> None:
        self._proc = proc
        self._next_id = 0
        self._pending: dict[int, tuple[str, asyncio.Future]] = {}
        self._notes: asyncio.Queue = asyncio.Queue()
        self._observers: list[Callable[[dict], None]] = []
        self._write_lock = asyncio.Lock()
        self._stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        self._refusals: set[asyncio.Task] = set()
        self.closed = asyncio.Event()
        self._close_task: asyncio.Task | None = None
        self._reader = asyncio.create_task(self._read_stdout())
        self._stderr_reader = asyncio.create_task(self._read_stderr())

    @property
    def pid(self) -> Any:
        return getattr(self._proc, "pid", None)

    def stderr_tail(self) -> str:
        return "\n".join(self._stderr_tail)

    def add_observer(self, observer: Callable[[dict], None]) -> None:
        """Call ``observer(note)`` for every notification, as it is read."""
        self._observers.append(observer)

    async def request(self, method: str, params: Any, *, timeout: float | None = None) -> Any:
        """Send one request and return its ``result``; raises :class:`AppServerError`."""
        if self.closed.is_set():
            raise self._closed_error(method, sent=False)
        self._next_id += 1
        request_id = self._next_id
        future = asyncio.get_running_loop().create_future()
        self._pending[request_id] = (method, future)
        try:
            await self._write({"id": request_id, "method": method, "params": params})
            if timeout is None:
                return await future
            return await asyncio.wait_for(future, timeout)
        finally:
            self._pending.pop(request_id, None)

    async def notify(self, method: str, params: Any = None) -> None:
        message: dict[str, Any] = {"method": method}
        if params is not None:
            message["params"] = params
        await self._write(message)

    async def next_notification(self, timeout: float) -> dict | None:
        """The next notification, or ``None`` once app-server has exited.

        Raises ``TimeoutError`` if none arrives within ``timeout``.
        """
        item = await asyncio.wait_for(self._notes.get(), timeout)
        if item is _CLOSED:
            self._notes.put_nowait(_CLOSED)
            return None
        return item

    async def _write(self, message: dict) -> None:
        data = (json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        async with self._write_lock:
            stdin = self._proc.stdin
            name = str(message.get("method") or "reply")
            if stdin is None or stdin.is_closing():
                raise self._closed_error(name, sent=False)
            try:
                stdin.write(data)
                await stdin.drain()
            except (BrokenPipeError, ConnectionResetError) as exc:
                # Its stdin is gone: app-server can no longer read anything.
                raise self._closed_error(name, sent=False) from exc

    def _closed_error(self, method: str, *, sent: bool) -> AppServerClosed:
        tail = self.stderr_tail()
        return AppServerClosed(
            f"codex app-server exited before answering {method}" + (f": {tail}" if tail else ""),
            sent=sent,
        )

    async def _read_stdout(self) -> None:
        try:
            while True:
                line = await read_event_line(self._proc.stdout)
                if not line:
                    return
                try:
                    message = json.loads(line)
                except ValueError:
                    logger.warning("codex app-server wrote a non-JSON line: %.200r", line)
                    continue
                if isinstance(message, dict):
                    self._dispatch(message)
        except asyncio.CancelledError:
            raise
        except Exception:
            logger.exception("codex app-server reader failed")
        finally:
            self.closed.set()
            for method, future in list(self._pending.values()):
                if not future.done():
                    future.set_exception(self._closed_error(method, sent=True))
            self._notes.put_nowait(_CLOSED)

    async def _read_stderr(self) -> None:
        stream = getattr(self._proc, "stderr", None)
        if stream is None:
            return
        with contextlib.suppress(Exception):
            while True:
                line = await read_event_line(stream)
                if not line:
                    return
                text = line.decode("utf-8", errors="replace").rstrip()
                if text:
                    self._stderr_tail.append(text)
                    logger.debug("codex app-server: %s", text)

    def _dispatch(self, message: dict) -> None:
        method = message.get("method")
        if method is not None and "id" in message:
            task = asyncio.create_task(self._refuse(message["id"], str(method)))
            self._refusals.add(task)
            task.add_done_callback(self._refusals.discard)
            return
        if method is not None:
            for observer in self._observers:
                try:
                    observer(message)
                except Exception:
                    logger.exception("codex app-server observer failed on %s", method)
            self._notes.put_nowait(message)
            return
        pending = self._pending.get(message.get("id"))  # type: ignore[arg-type]
        if pending is None:
            logger.debug("codex app-server reply for no pending request: id=%r", message.get("id"))
            return
        name, future = pending
        if future.done():
            return
        error = message.get("error")
        if error is not None:
            code = error.get("code") if isinstance(error, Mapping) else None
            text = error.get("message") if isinstance(error, Mapping) else str(error)
            future.set_exception(AppServerError(name, code, str(text or "error")))
        else:
            future.set_result(message.get("result"))

    async def _refuse(self, request_id: Any, method: str) -> None:
        logger.warning("Refusing codex app-server request %s: the bridge answers none (fail closed)", method)
        with contextlib.suppress(AppServerClosed):
            await self._write({
                "id": request_id,
                "error": {"code": METHOD_NOT_FOUND, "message": f"{method} is not supported by this client"},
            })

    def close(self) -> asyncio.Task:
        """Start (once) the teardown and return its task; await it for the detail.

        The task outlives a cancelled awaiter, so ``await asyncio.shield(
        client.close())`` always finishes reaping the child.
        """
        if self._close_task is None:
            self._close_task = asyncio.create_task(self._teardown())
        return self._close_task

    async def _teardown(self) -> str:
        proc = self._proc
        step = "already_exited"
        if proc.returncode is None:
            step = "stdin"
            stdin = proc.stdin
            if stdin is not None and not stdin.is_closing():
                with contextlib.suppress(Exception):
                    stdin.close()
            if not await _reaped(proc, CLOSE_STEP_GRACE_S):
                step = "sigterm"
                with contextlib.suppress(ProcessLookupError):
                    proc.terminate()
                if not await _reaped(proc, CLOSE_STEP_GRACE_S):
                    step = "sigkill"
                    with contextlib.suppress(ProcessLookupError):
                        proc.kill()
                    await _reaped(proc, CLOSE_STEP_GRACE_S)
        for task in (self._reader, self._stderr_reader, *self._refusals):
            if not task.done():
                task.cancel()
        await asyncio.gather(self._reader, self._stderr_reader, *self._refusals, return_exceptions=True)
        exited = proc.returncode is not None
        return f"teardown:close={step};exited={'true' if exited else 'false'}"


async def _reaped(proc: Any, timeout: float) -> bool:
    try:
        await asyncio.wait_for(proc.wait(), timeout)
    except TimeoutError:
        return False
    return True


async def spawn_app_server(
    executable: str,
    *,
    overrides: Iterable[str],
    env: Mapping[str, str],
    cwd: str | None,
    timeout: float,
) -> JsonRpcStdioClient:
    """Start ``codex [--config k=v ...] app-server`` and complete its handshake.

    ``--config`` pairs are global options, so they go before the subcommand.
    The process is ledgered before anything else can fail, so the send's
    teardown report covers it. Raises :class:`AppServerVersionMismatch` (after
    reaping the child) when the binary is not :data:`APP_SERVER_VERSION`.
    """
    # TASK-2683: harness telemetry off unless the operator opted in.
    overrides = (*codex_telemetry_overrides(), *overrides)
    args = [part for item in overrides for part in ("--config", item)]
    proc = await asyncio.create_subprocess_exec(
        executable, *args, "app-server",
        stdin=asyncio.subprocess.PIPE,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        env=dict(env),
        cwd=cwd,
        limit=STREAM_LIMIT_BYTES,
    )
    register_process(proc)
    client = JsonRpcStdioClient(proc)
    try:
        result = await client.request(
            "initialize",
            {"clientInfo": {"name": CLIENT_NAME, "title": None, "version": CLIENT_VERSION}},
            timeout=timeout,
        )
        version = server_version(result)
        if version != APP_SERVER_VERSION:
            raise AppServerVersionMismatch(
                f"codex app-server {version or 'unknown'} is not the supported {APP_SERVER_VERSION}"
            )
        await client.notify("initialized")
    except BaseException:
        await close_and_reap(client)
        raise
    return client


async def close_and_reap(client: Any) -> str:
    """Tear ``client`` down and wait until its child is reaped, even if cancelled.

    A bare ``await asyncio.shield(client.close())`` keeps the teardown running
    but lets a cancel that lands meanwhile return at once, so the caller could
    release its session while the child still lives. Here a cancel during the
    teardown is held until it finishes, then re-raised. The wait is bounded by
    the teardown's own grace steps.
    """
    task = client.close()
    interrupted = False
    while True:
        try:
            detail = await asyncio.shield(task)
            break
        except asyncio.CancelledError:
            if task.done():
                raise
            interrupted = True
    if interrupted:
        raise asyncio.CancelledError
    return detail


@dataclass
class PendingSteer:
    """A steer sent into the live turn, until its outcome is known."""

    origin: str
    steer_rpc_id: str | None
    # TASK-4901: the user's own message, which may share a bubble, and the
    # still-unread message it was added to.
    joinable: bool = False
    joined_to: str | None = None
    # TASK-5186: it carries the frame that unread messages after it share.
    framed: bool = False
    spoken: bool = False
    accepted: bool = False
    started: bool = False
    resolved: asyncio.Event = field(default_factory=asyncio.Event)


class CodexAppServerRun:
    """The send's live app-server turn: the steer and stop target.

    Registered as the session's active client once ``turn/start`` has
    returned a turn id, and removed when the send leaves the turn. The send
    owns the client and its teardown; this object only issues control RPCs
    and exposes the state an abort waits on.
    """

    def __init__(self, client: JsonRpcStdioClient, *, request_id: str, thread_id: str,
                 image_dir: Path | None) -> None:
        self.client = client
        self.request_id = request_id
        self.thread_id = thread_id
        self.turn_id: str | None = None
        self.turn_status: str | None = None
        self.stopping = False
        self.turn_done = asyncio.Event()
        self.closed = asyncio.Event()
        self.teardown_detail: str | None = None
        self.pending_steers: dict[str, PendingSteer] = {}
        self.queued_events = 0  # "queued" events published for them
        self.image_dir = image_dir
        # TASK-774: temp image files written for steers; the send removes
        # them when it leaves the turn.
        self.tmp_paths: list[str] = []
        self._finished_turns: dict[str, str] = {}
        client.add_observer(self._observe)

    def set_turn(self, turn_id: str) -> None:
        self.turn_id = turn_id
        if turn_id in self._finished_turns:
            self.mark_finished(self._finished_turns[turn_id])

    def _observe(self, note: dict) -> None:
        if note.get("method") != "turn/completed":
            return
        turn = (note.get("params") or {}).get("turn") or {}
        turn_id = turn.get("id")
        if not isinstance(turn_id, str):
            return
        status = str(turn.get("status") or "")
        # The turn/start reply and this notification can be read back to
        # back, before the send has recorded the turn id.
        self._finished_turns[turn_id] = status
        if turn_id == self.turn_id:
            self.mark_finished(status)

    def mark_finished(self, status: str) -> None:
        """Record the turn's end once; the first status wins."""
        if self.turn_done.is_set():
            return
        self.turn_status = status
        self.turn_done.set()

    async def steer(self, text: str, *, message_id: str | None, origin: str,
                    steer_rpc_id: str | None, images: list[dict] | None = None,
                    join: str = "", item: str = "", spoken: bool = False) -> str:
        """Add ``text`` to the running turn (``turn/steer``).

        ``item`` is the message without its frame. The turn reads everything
        sent since its last step in one go, and a sent message can't be taken
        back, so one added to unread messages goes as its item, under the frame
        the first of them carries (TASK-5186). ``spoken`` says the user said it
        on a call: it brings its own frame unless an unread one already did.

        ``join`` (``JOIN_FIELD``) lets it be added to the user's message the turn
        hasn't read yet (TASK-4901).

        Returns :data:`STEERED`, or :data:`STEERED_UNCONFIRMED` when the
        outcome is unknown (a timeout, or app-server gone after the write).
        An unknown steer stays pending, so the turn settles it ``started`` or
        ``uncertain`` and the caller never sends it again.

        Raises only on a definite non-delivery: ``RuntimeError(run_finishing)``
        when the turn is stopping or over, or app-server's own error reply.
        """
        if self.stopping or self.turn_done.is_set() or self.turn_id is None:
            raise RuntimeError(STEER_RUN_FINISHING)
        framed = bool(item)
        if item and message_id and any(
            one.framed and one.accepted and not one.started and (one.spoken or not spoken)
            for uuid, one in self.pending_steers.items() if uuid != message_id
        ):
            text, framed = item, False
        # Same input a normal send builds, local-image files included (TASK-774).
        from .event_ops import CodexEventMixin

        input_items, paths = CodexEventMixin._build_prompt_input(
            text, images or [], image_dir=self.image_dir)
        self.tmp_paths.extend(paths)
        if len(input_items) - 1 != len(images or []):
            raise RuntimeError("chat.steer attachment could not be decoded")
        params: dict[str, Any] = {
            "threadId": self.thread_id,
            "expectedTurnId": self.turn_id,
            "input": input_items,
        }
        pending = None
        if message_id:
            params["clientUserMessageId"] = message_id
            head = self._join_head(message_id) if join else None
            pending = self.pending_steers[message_id] = PendingSteer(
                origin, steer_rpc_id, joinable=bool(join), joined_to=head if join in (JOIN_ANY, head) else None,
                framed=framed, spoken=spoken)
        try:
            await self.client.request("turn/steer", params, timeout=CONTROL_RPC_TIMEOUT_S)
        except BaseException as exc:
            if pending is not None and pending.started:
                # The turn already settled it (started, or uncertain because
                # the turn ended first). That outcome stands.
                if isinstance(exc, asyncio.CancelledError):
                    raise
                return STEERED_UNCONFIRMED
            # Definite non-delivery: app-server answered with an error, or
            # never received it.
            refused = isinstance(exc, AppServerError)
            unsent = isinstance(exc, AppServerClosed) and not exc.sent
            if refused or unsent:
                if message_id:
                    self.pending_steers.pop(message_id, None)
                if unsent or exc.code == INVALID_REQUEST:  # no live turn, or not this one
                    raise RuntimeError(STEER_RUN_FINISHING) from exc
                raise
            # Unknown: it was written and may be in the turn. Kept pending as
            # possibly accepted, so the turn settles it.
            if pending is not None:
                pending.accepted = True
            if isinstance(exc, asyncio.CancelledError):
                raise
            logger.warning("turn/steer outcome unknown (%s: %s); settling it with the turn",
                           type(exc).__name__, exc)
            return STEERED_UNCONFIRMED
        else:
            if pending is not None:
                pending.accepted = True
            return STEERED
        finally:
            if pending is not None:
                pending.resolved.set()

    def _join_head(self, message_id: str) -> str | None:
        """The user's message this turn hasn't read yet, if the next can join it."""
        for uuid, pending in reversed(self.pending_steers.items()):
            if pending.origin == "user" and pending.joined_to is None and uuid != message_id:
                return uuid if pending.joinable and not pending.started else None
        return None

    async def interrupt(self) -> str:
        """Ask app-server to interrupt the turn; returns a stop reason."""
        if self.turn_done.is_set():
            return TURN_ENDED
        if self.turn_id is None:
            return INTERRUPT_NO_TURN
        try:
            await self.client.request(
                "turn/interrupt", {"threadId": self.thread_id, "turnId": self.turn_id},
                timeout=CONTROL_RPC_TIMEOUT_S,
            )
        except AppServerError as exc:
            if exc.code == INVALID_REQUEST:
                # No live turn to interrupt: it is ending on its own.
                await self.turn_done.wait()
                return TURN_ENDED
            return f"interrupt_error:{exc.code}"
        except AppServerClosed:
            # app-server is gone, so the turn is too.
            self.mark_finished("interrupted")
            return TURN_ENDED
        except TimeoutError:
            return INTERRUPT_TIMEOUT
        return INTERRUPT_SENT

    async def stop(self, bound: float) -> str:
        """Interrupt and wait up to ``bound`` for the turn to end.

        ``turn_interrupted``/``turn_ended`` mean the turn is over without a
        kill (:data:`GRACEFUL_STOPS`); anything else means the caller must
        cancel the send.
        """
        self.stopping = True
        try:
            return await asyncio.wait_for(self._interrupt_and_wait(), bound)
        except TimeoutError:
            return INTERRUPT_TIMEOUT

    async def _interrupt_and_wait(self) -> str:
        reason = await self.interrupt()
        if reason != INTERRUPT_SENT:
            return reason
        await self.turn_done.wait()
        return TURN_INTERRUPTED if self.turn_status == "interrupted" else TURN_ENDED

    def track_close(self, close_task: asyncio.Task) -> None:
        """Record the client's teardown when ``close_task`` finishes.

        A done callback, not the awaiting send, so the record lands even if
        the send is cancelled again while it waits on the shielded close.
        """
        def _done(task: asyncio.Task) -> None:
            if task.cancelled():
                self.teardown_detail = "teardown:cancelled"
            elif task.exception() is not None:
                self.teardown_detail = f"teardown:error={type(task.exception()).__name__}"
            else:
                self.teardown_detail = task.result()
            self.mark_finished("closed")
            self.closed.set()

        close_task.add_done_callback(_done)

    async def wait_closed(self, bound: float) -> str:
        try:
            await asyncio.wait_for(self.closed.wait(), bound)
        except TimeoutError:
            return "teardown:pending"
        return self.teardown_detail or "teardown:unknown"


__all__ = [
    "APP_SERVER_VERSION", "AppServerClosed", "AppServerError", "AppServerVersionMismatch",
    "CodexAppServerRun", "GRACEFUL_STOPS", "INVALID_REQUEST", "JsonRpcStdioClient",
    "PendingSteer", "STEERED", "STEERED_UNCONFIRMED", "close_and_reap", "read_event_line", "server_version",
    "spawn_app_server",
]
