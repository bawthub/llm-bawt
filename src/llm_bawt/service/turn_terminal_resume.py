"""Follow a still-running bridge run again after an app restart (TASK-3745).

The bridge keeps a run going while the app restarts, and its Redis stream keeps
every event. Recovery used to only wait for the end, so an open chat went silent
and nothing the bot did in between was recorded. Here the new process reads the
run from the start through the normal live path: what the turn already recorded
is recognised and dropped, everything after it is recorded and published once.

This never starts, cancels or finishes a turn. When the run ends, the ordinary
fenced recovery writes the one final reply.
"""
from __future__ import annotations

import asyncio
import json
import logging
from threading import Event
import time
from types import SimpleNamespace

from agent_bridge.events import AgentEventKind as Kind
from agent_bridge.logfmt import bind_log_context
from agent_bridge.publisher import RUN_STREAM_PREFIX

from .pending_tool_calls import PendingToolCallCorrelator
from .tool_event_interceptor import ToolEventInterceptor, js_len
from .tool_execution_stamps import ToolExecutionStamps
from .turn_execution import TurnExecutionDetached, turn_executions
from .turn_stream_publish import TurnStreamPublishMixin
from .turn_terminal_evidence import load_recovery_evidence, recorded_compactions
from .turn_terminal_follower import TerminalFollowerScope
from .turn_terminal_protocol import FollowerFenceLost
from .turn_terminal_recovery import recover_terminal_turn

log = logging.getLogger(__name__)

SCAN_COUNT = 500
# An open chat accepts a limited number of events per second for one turn, so
# activity it missed is sent a little slower than it can be read back.
CATCH_UP_AGE_SECONDS = 5.0
CATCH_UP_PAUSE_SECONDS = 0.02

# Read even when already recorded. The text and tool events rebuild the offsets
# and open calls that everything newer is measured against. A mid-turn message is
# settled again because a recorded tool does not prove its own write succeeded;
# those writes are fenced by generation or message ID, so a repeat changes nothing.
_ALWAYS_READ = frozenset({
    Kind.ASSISTANT_DELTA, Kind.REASONING_DELTA, Kind.TOOL_PENDING,
    Kind.TOOL_START, Kind.TOOL_END, Kind.TOOL_EXECUTING, Kind.STEER_LIFECYCLE,
})


class RunResume:
    """Where the turn's own records leave off inside the run's stream."""

    def __init__(self, row, tools):
        self.session_key = row.agent_session_key
        self.request_id = row.agent_request_id
        self.call_ids = {tool.tool_use_id: tool.call_id for tool in tools if tool.tool_use_id and tool.call_id}
        self.started = frozenset(tool.tool_use_id for tool in tools if tool.tool_use_id)
        self.ended = frozenset(tool.tool_use_id for tool in tools if tool.tool_use_id and tool.ended_at is not None)
        self._boundary: str | None = None

    async def locate(self, redis) -> None:
        """Find the newest tool event the previous process recorded."""
        key, start, self._boundary = f"{RUN_STREAM_PREFIX}{self.request_id}", "-", None
        if not self.started:
            return
        while True:
            rows = await redis.xrange(key, min=start, max="+", count=SCAN_COUNT)
            for _, fields in rows:
                payload = fields.get("payload") or ""
                if '"tool_start"' not in payload and '"tool_end"' not in payload:
                    continue
                try:
                    data = json.loads(payload)
                except ValueError:
                    continue
                recorded = {"tool_start": self.started, "tool_end": self.ended}.get(data.get("kind"), ())
                if data.get("tool_use_id") in recorded:
                    self._boundary = data.get("event_id")
            if len(rows) < SCAN_COUNT:
                return
            start = f"({rows[-1][0]}"

    def handled(self, event) -> bool:
        """Whether the previous process already acted on this event."""
        if self._boundary is None:
            return False
        if event.event_id == self._boundary:
            self._boundary = None
        return event.kind not in _ALWAYS_READ


class _ResumedPublisher(TurnStreamPublishMixin):
    """The live publisher, minus what the turn already recorded and showed."""

    def __init__(self, ctx, resume: RunResume, row):
        self.ctx = ctx
        self._resume = resume
        self._text_units = js_len(row.response_text or "")
        self._reasoning_units = js_len(row.reasoning or "")
        self._stale_text = False

    def _publish_event_direct(self, event: dict):
        kind = event.get("_type")
        if kind == "tool_event":
            tool = event.get("tool_use_id")
            if tool in self._resume.ended or (event.get("pending") and tool in self._resume.started):
                return None
            if time.time() - (event.get("ts") or 0) > CATCH_UP_AGE_SECONDS:
                time.sleep(CATCH_UP_PAUSE_SECONDS)
        elif kind == "text_delta":
            # The last recorded piece is sent again: it may have been saved but
            # not shown. Clients place text by offset, so it cannot double.
            self._stale_text = event["text_offset"] + js_len(event["delta"]) < self._text_units
            if self._stale_text:
                return None
        elif kind == "reasoning_delta":
            if event["reasoning_offset"] + js_len(event["delta"]) < self._reasoning_units:
                return None
        elif kind == "tts_delta" and self._stale_text:
            return None
        return super()._publish_event_direct(event)


class _ResumedPartial:
    """Checkpoint through the lease, never replacing a longer saved partial."""

    def __init__(self, follower, row):
        self._follower = follower
        self._text = len(row.response_text or "")
        self._reasoning = len(row.reasoning or "")

    def write_partial(self, *, text_value: str, reasoning: str | None = None) -> None:
        if len(text_value) < self._text:
            self._follower.check()
            return
        if reasoning is not None and len(reasoning) < self._reasoning:
            reasoning = None
        self._follower.write_partial(text_value=text_value, reasoning=reasoning)


class _ResumedChangedFiles:
    def __init__(self, inner, ended):
        self._inner, self._ended = inner, ended

    def persist(self, event: dict):
        return None if event.get("tool_use_id") in self._ended else self._inner.persist(event)


def _noop_observer():
    return SimpleNamespace(observe=lambda item: None)


def _follow_run(service, loop, evidence, follower) -> None:
    """Worker thread: read the run to its end through the live event path."""
    from ..agent_backends.agent_bridge import AgentBridgeBackend, get_agent_subscriber
    from ..agent_backends.registry import get_backend
    from ..utils.speech_text import StreamingTTSScrubber
    from .tool_changed_files import ToolChangedFilesCoordinator
    from .tool_event_coordinator import ToolEventCoordinator
    from .turn_usage import TurnUsageCoordinator

    row, execution = evidence.row, follower.execution
    backend = get_backend(row.agent_backend)
    if not isinstance(backend, AgentBridgeBackend):
        raise RuntimeError(f"no bridge backend {row.agent_backend!r} to resume")
    resume = RunResume(row, evidence.tools)
    engine = service._turn_log_store.engine
    ctx = SimpleNamespace(
        svc=service, loop=loop, _redis_sub=get_agent_subscriber(), publish_lock=follower.publish_lock,
        request=SimpleNamespace(session_id=row.history_session_id),
        turn_log_id=row.id, trigger_message_id=row.trigger_message_id,
        bot_id=row.bot_id, user_id=row.user_id, model_alias=row.model,
        is_agent_backend=True, cancel_event=execution.cancel_event,
        execution=execution, terminal_follower=_ResumedPartial(follower, row),
        tts_scrubber=StreamingTTSScrubber(), stream_text_offset=0,
        _tool_event_coordinator=ToolEventCoordinator(engine), tool_start_persist_failures=0,
        _upstream_model=[None], token_usage_holder=[None], agent_attachments_holder=[],
        reasoning_holder=[""], tool_call_details_holder=[], cancelled_holder=[False],
        approval_id_holder=[None], approval_persist_failed_holder=[None], question_id_holder=[None],
        _approval_handled={item.id for item in evidence.approvals},
        _await_handled={item.tool_use_id for item in evidence.questions},
    )
    publisher = _ResumedPublisher(ctx, resume, row)
    tool_calls = PendingToolCallCorrelator()
    interceptor = ToolEventInterceptor(
        ctx, svc=service,
        publish_event_direct=publisher._publish_event_direct,
        persist_publish_approval=publisher._persist_publish_approval,
        persist_publish_await=publisher._persist_publish_await,
        changed_files=_ResumedChangedFiles(ToolChangedFilesCoordinator(engine), resume.ended),
        turn_usage=TurnUsageCoordinator(follower),
        # The first process confirmed this run's start and its notices.
        pin_confirmer=_noop_observer(), scheduled_notices=_noop_observer(),
        tool_calls=tool_calls,
        exec_stamps=ToolExecutionStamps(tool_calls, publisher._publish_event_direct, {
            "turn_id": row.id, "trigger_message_id": row.trigger_message_id,
            "bot_id": row.bot_id, "user_id": row.user_id,
        }),
        known_call_ids=resume.call_ids,
        known_compactions=recorded_compactions(row),
    )
    # The base reader, not the backend's own override: overrides only compose
    # a new prompt, and nothing is sent here.
    stream = AgentBridgeBackend.stream_raw(backend, "", {
        "resume_run": resume, "request_id": row.agent_request_id, "turn_execution": execution,
        "bot_id": row.bot_id, "user_id": row.user_id, "turn_id": row.id,
        "thread_session_id": row.history_session_id, "ordered_steer_events": True,
    }, trigger_message_id=row.trigger_message_id)
    for _ in interceptor.run(stream):
        pass
    interceptor._publish_tts("", end_block=True)


class TurnRunResumer:
    """Give a confirmed-live run one follower in this process. Call on the loop."""

    def __init__(self, service, protocol, stop: asyncio.Event):
        self.service = service
        self.protocol = protocol
        self.stop = stop
        self.tasks: dict[str, asyncio.Task] = {}

    def __call__(self, turn_id: str) -> None:
        from ..agent_backends.agent_bridge import get_agent_subscriber

        if (self.stop.is_set() or turn_id in self.tasks or turn_executions.get(turn_id) is not None
                or get_agent_subscriber() is None):
            return
        task = asyncio.create_task(self._run(turn_id), name=f"resume-{turn_id}")
        self.tasks[turn_id] = task
        task.add_done_callback(lambda _: self.tasks.pop(turn_id, None))

    async def _run(self, turn_id: str) -> None:
        try:
            if await self._follow(turn_id):
                from ..agent_backends.agent_bridge import get_agent_subscriber

                subscriber = get_agent_subscriber()
                if subscriber is not None and not self.stop.is_set():
                    # No resume callback: a run that is only quiet is picked up
                    # again by the next recovery pass, never in a tight loop.
                    await recover_terminal_turn(self.protocol, turn_id, subscriber)
        except (FollowerFenceLost, TurnExecutionDetached):
            pass  # Stop, shutdown or another process owns the turn now.
        except Exception:
            log.exception("Could not follow turn %s again; recovery will retry", turn_id)

    async def _follow(self, turn_id: str) -> bool:
        """Read the run until it ends; False when the turn was let go instead."""
        from ..sessions.persistence import is_private_session

        lease = await asyncio.to_thread(self.protocol.claim, turn_id)
        if lease is None:
            return False
        scope = TerminalFollowerScope(self.protocol.turn_store)
        worker_running = False
        try:
            await asyncio.to_thread(
                scope.admitted, lease, turn_id=turn_id, cancel_event=Event(), is_agent=True,
            )
            follower = scope.follower
            follower.publish_lock = asyncio.Lock()
            evidence = await asyncio.to_thread(load_recovery_evidence, self.protocol, follower.lease)
            row = evidence.row
            if row.status == "cancelling" or row.terminal_protocol_state != "open":
                return False
            if await asyncio.to_thread(is_private_session, row.history_session_id):
                # A private turn's records lived only in the old process.
                return False
            bind_log_context(req=row.agent_request_id, bot=row.bot_id, session=row.agent_session_key)
            execution = follower.execution
            execution.resume_bridge(
                backend=row.agent_backend, session_key=row.agent_session_key, request_id=row.agent_request_id,
            )
            if self.stop.is_set():
                # Shutdown detaches registered turns once; do not start after it.
                execution.detach()
            log.info("Following turn %s again after a restart", turn_id)
            loop = asyncio.get_running_loop()
            try:
                await scope.launch_worker(loop, lambda: _follow_run(self.service, loop, evidence, follower))
            except TurnExecutionDetached:
                raise
            except asyncio.CancelledError:
                # Cancelling this task does not stop the worker thread. Tell it
                # to let go; it hands the lease back itself when it has exited.
                worker_running = not execution.worker_exited()
                execution.detach()
                raise
            except Exception as exc:
                if execution.detach_requested():
                    return False
                # A failed or silent run; recovery reads the retained outcome.
                log.warning("Resumed turn %s stopped streaming: %s", turn_id, exc)
            async with follower.publish_lock:
                pass  # Queued live events go out before the final one.
            return not execution.detach_requested()
        finally:
            scope.close_if_unlaunched()
            if worker_running:
                pass
            elif scope.follower is not None:  # None: admission itself failed
                await asyncio.to_thread(scope.follower.release)
            else:
                await asyncio.to_thread(self._release, lease)

    def _release(self, lease) -> None:
        try:
            self.protocol.release(lease)
        except FollowerFenceLost:
            pass
