"""Shared agent-bridge backend — generic base for bridge-style agents.

All bridge backends (Claude Code, Codex, local model) speak the same
Redis command/event protocol; only the upstream transport differs:

  Main App → Redis command → Bridge → upstream (SDK / process)
  Upstream → Bridge → Redis run stream → Main App

Concrete backends subclass :class:`AgentBridgeBackend` and override
``name`` (registry key) plus ``_resolve_session_key`` if they need
backend-specific session routing. Everything else — command publish,
run subscription, tool-call assembly, token-usage forwarding — is
inherited.
"""

from __future__ import annotations

import asyncio
import functools
import logging
import queue
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

from agent_bridge.abort_contract import ABORT_RPC_TIMEOUT_S
from agent_bridge.computer_lock import OPEN
from agent_bridge.events import AgentEventKind
from agent_bridge.logfmt import bind_log_context, carry_log_context
from agent_bridge.steer_contract import LIFECYCLE_REJECTED, LIFECYCLE_STARTED, LIFECYCLE_UNCERTAIN
from agent_bridge.user_scope import session_bot

from .base import AgentBackend
from .bridge_command import _number, bridge_command
from .bridge_run_events import (
    AgentToolCall,
    RunEventTranslator,
    event_meta,
    steer_lifecycle_item,
)
from ..seed_framing import resolve_seed_framing
from ..computer_access import turn_lock, with_access_notice
from ..setting_definitions import SETTING_DEFINITIONS
from ..room_freeze_notice import room_freeze_state, with_room_freeze_notice
from ..turn_cutoff_notice import is_session_command, with_cutoff_notice
from ..service.turn_stream_context import (
    SPEECH_IDLE_ITEM,
    SPEECH_IDLE_S,
    STREAM_IDLE_FLUSH_S,
    STREAM_IDLE_ITEM,
)
from ..utils.config import Config
from .workspace_files import name_for

logger = logging.getLogger(__name__)

# Items after which the consumer has already flushed its buffered text.
_TEXT_FLUSHING_EVENTS = frozenset({"tool_call", "tool_result", "steer_lifecycle"})


def drain_with_idle_flush(
    result_queue,
    producer_alive,
    *,
    idle_s: float = STREAM_IDLE_FLUSH_S,
    speech_idle_s: float = SPEECH_IDLE_S,
    clock=time.monotonic,
):
    """Yield queued stream items until the ``None`` sentinel (TASK-2613).

    The first text after a flush arms a deadline ``idle_s`` later. Only the
    consumer's own text flushes clear it; other frames (subagent progress,
    usage) neither extend nor disarm it. When it passes, one internal
    ``stream_idle`` item is yielded so the consumer publishes its text tail
    while the model is still writing a tool input.
    """
    deadline: float | None = None
    # TASK-3455: every text item pushes this out; when text then stays quiet
    # (thinking before a tool call), one ``speech_idle`` ends the speech block.
    speech_deadline: float | None = None
    while True:
        if deadline is not None and clock() >= deadline:
            deadline = None
            yield dict(STREAM_IDLE_ITEM)
        if speech_deadline is not None and clock() >= speech_deadline:
            speech_deadline = None
            yield dict(SPEECH_IDLE_ITEM)
        pending = [d for d in (deadline, speech_deadline) if d is not None]
        timeout = 2.0 if not pending else max(0.0, min(pending) - clock())
        try:
            item = result_queue.get(timeout=timeout)
        except queue.Empty:
            if deadline is None and speech_deadline is None and not producer_alive():
                break
            continue
        if item is None:
            break
        if isinstance(item, str):
            if deadline is None:
                deadline = clock() + idle_s
            speech_deadline = clock() + speech_idle_s
        elif isinstance(item, dict) and item.get("event") in _TEXT_FLUSHING_EVENTS:
            deadline = None
            # A message landing mid-turn shows the text but doesn't speak it,
            # so the held paragraph still needs its timer (TASK-4903).
            if item["event"] != "steer_lifecycle":
                speech_deadline = None
        yield item

# Module-level subscriber singleton — set by service startup
_subscriber = None


def set_agent_subscriber(subscriber) -> None:
    """Set the Redis subscriber shared by all AgentBridgeBackend instances."""
    global _subscriber
    _subscriber = subscriber


def get_agent_subscriber():
    """Get the current Redis subscriber."""
    return _subscriber


def _turn_log_engine():
    """The service's turn-log engine, or None outside a running service."""
    try:
        from ..service.dependencies import get_turn_log_store

        return get_turn_log_store().engine
    except Exception:
        return None


async def _settle_bot_steer(payload: dict[str, Any], execution: Any) -> None:
    """Apply a bot steer's lifecycle to its delivery row (TASK-1300).

    The run's turn is the steer's target turn. Never raises: a failure here
    leaves the row where it is (``recover_expired`` and the claim's own
    settlement still run), and must not break the run's event stream.
    """
    from ..service.inter_bot_steer_lifecycle import apply_bot_steer_lifecycle

    try:
        from ..service.dependencies import get_service

        await asyncio.to_thread(
            apply_bot_steer_lifecycle, get_service().dispatcher, payload,
            target_turn_id=getattr(execution, "turn_id", None),
        )
    except Exception:
        logger.exception("Could not settle bot steer lifecycle %s", payload.get("steer_rpc_id"))


async def _readmit_stop_swept_steer(
    meta: dict[str, Any], bot_id: str, user_id: str,
) -> tuple[str | None, Any]:
    """Queue a user steer Stop proved unstarted as the next turn (TASK-3406).

    Returns the ``(state, proof)`` clients should see. ``cancelled`` /
    ``stop_sweep`` is forwarded only once the delivery row has committed; on
    any failure the message is reported ``uncertain`` instead, so the client
    keeps its recovery status. Awaited in event order (oldest first).
    """
    from ..service.stop_swept_steer import (
        PROOF_STOP_READMIT_FAILED, is_stop_swept_user_steer, readmit_stop_swept_steer,
    )

    state, proof = meta.get("state"), meta.get("proof")
    if not is_stop_swept_user_steer(meta):
        return state, proof
    try:
        from ..service.dependencies import get_service

        await asyncio.to_thread(
            readmit_stop_swept_steer, get_service(), meta, bot_id=bot_id, user_id=user_id,
        )
    except Exception:
        logger.exception("Could not queue stop-swept steer %s", meta.get("message_id"))
        return "uncertain", PROOF_STOP_READMIT_FAILED
    return state, proof


# ---------------------------------------------------------------------------
# Structured result returned by chat_full()
# ---------------------------------------------------------------------------

@dataclass
class AgentResult:
    """Full structured result from an agent-bridge run."""

    text: str
    model: str = ""
    provider: str = ""
    duration_ms: int = 0
    session_id: str = ""
    tool_calls: list[AgentToolCall] = field(default_factory=list)
    usage: dict[str, Any] = field(default_factory=dict)
    raw: dict[str, Any] = field(default_factory=dict)


@dataclass
class _BridgeRun:
    """What one ``stream_raw`` call shares with the thread reading its run."""

    config: dict
    session_key: str
    request_id: str
    timeout: int
    execution: Any
    resume: Any
    command: Callable[[], dict[str, Any]]  # built only once the run may start
    translator: RunEventTranslator
    items: queue.Queue = field(default_factory=queue.Queue)


def granted_remote_mcp(app_config, bot_id: str) -> list[str]:
    """Slugs of the enabled remote MCP servers granted to ``bot_id`` (TASK-2610).

    Fails closed: any lookup error means no remote servers this turn, never a
    failed turn. The gateway re-checks the grant and credential per request.
    """
    if not bot_id:
        return []
    try:
        from ..integrations.mcp_servers.service import McpServers
        return [s.slug for s in McpServers(app_config).granted(bot_id)]
    except Exception as exc:  # noqa: BLE001 - storage outage or missing table
        logger.warning("Remote MCP grants unavailable for %s: %s", bot_id, type(exc).__name__)
        return []


class AgentBridgeBackend(AgentBackend):
    """Agent backend that sends messages through the agent-bridge transport.

    Subclassed by ``CodexBackend``, ``ClaudeCodeBackend`` and ``LocalModelBackend``.
    Each subclass overrides ``name`` (registry key, also stamped onto every
    event as ``provider``) and may override ``_resolve_session_key`` to
    define backend-specific session routing.

    Configuration keys (``agent_backend_config`` in bot DB profile):
        session_key: routing key (semantics defined by the subclass)
    """

    name = "agent-bridge"

    #: The harness remembers earlier turns, so a turn sends only its own message.
    keeps_history = True

    def __init__(self) -> None:
        # Per-request state is stored in threading.local to avoid races
        # between concurrent stream_raw() calls (e.g. different bots).
        self._thread_local = threading.local()

    @functools.cached_property
    def _config(self) -> Config:
        # Built by the first run that needs it: a capability lookup makes a
        # backend on the event loop and must not read settings from disk there.
        return Config()

    def _resolve_session_key(self, config: dict) -> str:
        explicit = str(config.get("session_key") or "").strip()
        if explicit:
            return explicit
        return "main"

    async def _persist_approval_decision(self, event, config: dict) -> bool:
        """App persistence boundary, independent of SSE/consumer iteration.

        Commit before draining the next run event. Three bounded attempts; a DB
        outage never retroactively changes a tool decision. No durable retry
        outbox exists here: exhaustion/app death can lose audit events.
        """
        from ..approvals.policy_store import ToolApprovalPolicyStore

        def commit():
            store = getattr(self, "_approval_audit_store", None)
            if store is None or store.engine is None:
                store = ToolApprovalPolicyStore(self._config)
                self._approval_audit_store = store
            store.record_bridge_decision(
                event, bot_id=config.get("bot_id"), user_id=config.get("user_id"),
                session_id=config.get("thread_session_id"), turn_id=config.get("turn_id"),
            )

        for attempt in range(3):
            try:
                await asyncio.to_thread(commit)
                return True
            except Exception as exc:
                # Never log SQL parameters or the payload on persistence errors.
                logger.warning("Bridge decision audit commit failed request=%s event=%s attempt=%d error=%s",
                               event.run_id, event.event_id, attempt + 1, type(exc).__name__)
                if attempt < 2:
                    await asyncio.sleep(0.1 * (attempt + 1))
        logger.error("Bridge decision audit LOST request=%s event=%s; best-effort retries exhausted",
                     event.run_id, event.event_id)
        return False

    def stream_raw(
        self,
        prompt: str,
        config: dict,
        attachments: list | None = None,
        trigger_message_id: str | None = None,
    ) -> Iterator[str | dict[str, Any]]:
        """Stream response deltas and tool events via the bridge.

        Sends a command to the bridge via Redis, then subscribes to the
        per-run response stream. Yields text deltas and tool event dicts.

        ``trigger_message_id`` is forwarded to the bridge so every emitted
        tool event carries the originating frontend user-message UUID.
        """
        # A run that fails before it opens must not report the previous run's result.
        self._thread_local.last_stream_result = None
        subscriber = get_agent_subscriber()
        if not subscriber:
            raise RuntimeError(
                "Agent-bridge subscriber not initialized. "
                "Ensure REDIS_URL is set and the bridge is running."
            )

        # TASK-3745: reattach to a run an earlier app process started. It sends
        # no command and binds nothing; it only reads the run's retained stream.
        resume = config.get("resume_run")
        session_key = resume.session_key if resume is not None else self._resolve_session_key(config)
        timeout = int(config.get("timeout_seconds") or SETTING_DEFINITIONS["timeout_seconds"].default)
        configured_request_id = str(config.get("request_id") or "").strip()
        request_id = configured_request_id or f"req_{uuid.uuid4().hex}"
        execution = config.get("turn_execution")
        if execution is not None:  # the turn's own worker, whose context ends with it
            bind_log_context(req=request_id, session=session_key)
        # TASK-3887: a side chat takes no steered or queued input.
        pinned_steer_caps = (
            frozenset() if config.get("lane") == "side" else self.steer_capabilities(config)
        )
        if execution is not None and resume is None:
            from ..steer_capabilities import encode_caps

            # TASK-1243: the run's steer capabilities are pinned with its binding.
            execution.bind_bridge(
                backend=self.name, session_key=session_key, request_id=request_id,
                steer_caps=encode_caps(pinned_steer_caps),
            )
        # Fall back to config so callers that thread it through agent_backend_config
        # (rather than as a kwarg) still propagate.
        if not trigger_message_id:
            tmid = config.get("trigger_message_id")
            if isinstance(tmid, str) and tmid.strip():
                trigger_message_id = tmid.strip()

        # TASK-1738: after a restart or watchdog cut-off, the resumed session
        # holds the SDK's "user rejected" text for the killed tool call; say
        # plainly that it was the system, before the agent reads it as a person.
        room_freeze = None
        computer_state = None
        workspace_bot = None
        answer_only = (config.get("local_answer_only") is True and resume is None and not attachments
                       and not config.get("bridge_reset_action"))
        if resume is None:
            prompt = with_cutoff_notice(
                prompt, engine=_turn_log_engine(),
                bot_id=str(config.get("bot_id") or "").strip() or None,
                session_key=session_key, request_id=request_id,
                reset_action=config.get("bridge_reset_action"),
            )
            # TASK-1692: while the user is "in the room", say so on every turn, and
            # tell the bridge's git hook whether this turn's message asked to commit.
            room_freeze = room_freeze_state(
                prompt, engine=_turn_log_engine(),
                bot_id=str(config.get("bot_id") or "").strip() or None,
            )
            prompt = with_room_freeze_notice(
                prompt, room_freeze, bot_id=str(config.get("bot_id") or "").strip() or None,
                reset_action=config.get("bridge_reset_action"),
            )
            # TASK-4073: while computer access is off, the bridge runs the turn in
            # the bots' workspace, which can't reach the computer.
            computer_state = turn_lock(_turn_log_engine(), self.name)
            if computer_state is not None and self.name != "local":  # a local model has no files
                workspace_bot = name_for(_turn_log_engine(), session_bot(session_key))
            prompt = with_access_notice(
                prompt, computer_state, engine=_turn_log_engine(), backend=self.name,
                bot_id=str(config.get("bot_id") or "").strip() or None,
                session_key=session_key, reset_action=config.get("bridge_reset_action"),
                private=bool(_private_session(config.get("thread_session_id"))),
                local_answer_only=(answer_only and self.name == "claude-code"
                                   and str(config.get("model") or "").startswith("local/")),
            )
            # TASK-4511: a model without tools can't open files, so it gets their text.
            if self.name == "local" and attachments and not is_session_command(
                    prompt, config.get("bridge_reset_action")):
                from ..media.attached_files import files_as_text

                prompt, attachments = files_as_text(
                    prompt, attachments, window=_number(config.get("context_window")),
                    private_session=bool(_private_session(config.get("thread_session_id"))))

        # TASK-1579: a non-empty seed carries its registry framing, resolved
        # here at dispatch so bot overrides apply and bridges hold no copy.
        seed_framing = resolve_seed_framing(
            config.get("inject_messages"), str(config.get("bot_id") or "").strip() or None,
        )

        # TASK-2610: slugs of the owner-added MCP servers granted to this bot.
        # Only with a turn capability (the gateway's proof).
        remote_mcp: list[str] = []
        if str(config.get("task_turn_capability") or "").strip():
            # stream_raw runs on a worker thread, so a direct DB read is fine here.
            remote_mcp = granted_remote_mcp(self._config, str(config.get("bot_id") or "").strip())

        def command() -> dict[str, Any]:
            from ..houses.fallback import house_fallback_for

            fields = bridge_command(
                config, backend=self.name, prompt=prompt, session_key=session_key,
                request_id=request_id, attachments=attachments,
                trigger_message_id=trigger_message_id, room_freeze=room_freeze,
                computer_access=OPEN if computer_state is None else computer_state, workspace_bot=workspace_bot,
                seed_framing=seed_framing, remote_mcp=remote_mcp,
                private_session=_private_session(config.get("thread_session_id")),
                on_house_fallback=house_fallback_for(config),
            )
            if answer_only:
                fields["local_answer_only"] = "1"
            return fields

        translator = RunEventTranslator(self.name, request_id, stamp_tools=resume is not None)
        run = _BridgeRun(
            config=config, session_key=session_key, request_id=request_id, timeout=timeout,
            execution=execution, resume=resume, command=command, translator=translator,
        )
        termination_reason = "completed"
        errors: list[Exception] = []

        def _read_in_thread():
            try:
                asyncio.run(self._read_run(subscriber._redis_url, run))
            except Exception as exc:  # noqa: BLE001 - raised to the consumer below
                errors.append(exc)
            finally:
                run.items.put(None)  # sentinel

        try:
            # The run is read on its own thread and event loop, with its own
            # Redis client, to avoid event loop cross-contamination.
            thread = threading.Thread(target=carry_log_context(_read_in_thread), daemon=True)
            thread.start()
            if execution is not None:
                execution.attach_stream_thread(thread)

            yield from drain_with_idle_flush(run.items, thread.is_alive)

            if execution is not None and execution.detach_requested() and not translator.terminal_seen:
                # TASK-1286: the stream ended because of detach (its subscriber
                # stops within one XREAD block), not because the run finished.
                # Join the thread with no timeout so the worker returns only
                # once nothing is left reading the run the next process will
                # reattach to. A run whose terminal arrived first ends normally.
                termination_reason = "detached"
                thread.join()
                execution.check_detached()
            thread.join(timeout=5.0)

            if errors:
                raise errors[0]

        except Exception:
            if termination_reason != "detached":
                termination_reason = "error"
            raise
        finally:
            duration_ms = (time.time() - translator.started_at) * 1000
            logger.info(
                "%s stream termination: reason=%s total_latency_ms=%.1f request_id=%s",
                self.name, termination_reason, duration_ms, request_id,
            )
            self._thread_local.last_stream_result = AgentResult(
                text=translator.text,
                model=translator.upstream_model or self.name,
                provider=self.name,
                duration_ms=int(duration_ms),
                tool_calls=translator.tool_calls,
                usage=dict(translator.token_usage),
                raw={"request_id": request_id, "termination_reason": termination_reason,
                     "finish_reason": translator.finish_reason},
            )

    async def _read_run(self, redis_url: str, run: _BridgeRun) -> None:
        """Start (or find) the run, then queue its items until it ends."""
        # Reuse the original URL for this loop's fresh client. Parsed pool
        # kwargs do not retain it, and rebuilding host/port/db loses
        # authentication, TLS and URL query options.
        from agent_bridge.subscriber import RedisSubscriber

        execution = run.execution
        private_session = _private_session(run.config.get("thread_session_id"))
        if private_session:
            from ..sessions.private_streams import note_run

            await asyncio.to_thread(note_run, run.request_id, private_session,
                                    getattr(execution, "turn_id", None), resumed=run.resume is not None)
        sub = RedisSubscriber(redis_url)
        await sub.connect()
        try:
            if run.resume is None:
                await self._dispatch(sub, run)
            else:
                await run.resume.locate(sub._redis)
            async for event in sub.subscribe_run(
                run.request_id, timeout_s=run.timeout,
                should_stop=execution.detach_requested if execution is not None else None,
                **({"forget_read": True} if private_session else {}),
            ):
                if run.resume is not None and run.resume.handled(event):
                    continue
                if event.kind == AgentEventKind.STEER_LIFECYCLE:
                    await self._steer_lifecycle(sub, run, event)
                    continue
                # Records commit before the consumer can see the event.
                await self._record_event(run, event)
                for item in run.translator.translate(event):
                    run.items.put(item)
        except TimeoutError:
            await self._cancel_silent_run(sub, run)
            raise
        finally:
            await sub.close()
        if run.translator.error is not None:
            raise run.translator.error

    async def _dispatch(self, sub, run: _BridgeRun) -> None:
        """Publish the run's command, honouring a Stop or detach that got in first."""
        execution = run.execution
        if execution is not None:
            execution.check_cancelled()
            # A worker detached before publication never starts the run.
            execution.check_detached()
        command = run.command()
        if not run.config.get("house") or command.get("computer_access") != OPEN:
            # TASK-2692: a mansion turn nobody reads would hang until the
            # inactivity timeout; refuse it now.
            from agent_bridge.consumer_liveness import (
                BridgeUnavailable,
                mansion_consumer_live,
                unavailable_message,
            )

            if await mansion_consumer_live(getattr(sub, "_pub_redis", None), self.name) is False:
                raise BridgeUnavailable(unavailable_message(self.name))

        if execution is not None:
            await asyncio.to_thread(execution.begin_publication)
        await sub.send_command(**command)
        if execution is not None and execution.dispatched():
            # Stop won while send_command was in flight. Publish AFTER
            # chat.send so cancellation cannot overtake it.
            await self._abort_run(sub, run)
        logger.info(
            "%s request via bridge: session=%s request_id=%s",
            self.name, run.session_key, run.request_id,
        )

    async def _record_event(self, run: _BridgeRun, event) -> None:
        """Write what ``event`` proves about the run to its owning record."""
        meta = event_meta(event)
        bot_id = str(run.config.get("bot_id") or "")
        if event.kind == AgentEventKind.ASSISTANT_DONE and meta.get("new_session_ack"):
            from ..service.session_lifecycle.receipt import NewSessionReceipt
            from ..utils.db import get_shared_engine

            engine = get_shared_engine(self._config)
            if engine is None:
                raise RuntimeError("reset acknowledgement has no durable database")
            await asyncio.to_thread(
                NewSessionReceipt.record_provider_ack, engine,
                request_id=run.request_id, bot_id=bot_id, event=event,
            )
        elif event.kind == AgentEventKind.APPROVAL_DECISION:
            # Persisted in this app-owned run consumer, including chat_full()
            # and detached/disconnected UI requests.
            await self._persist_approval_decision(event, run.config)
        elif event.kind == AgentEventKind.RUN_ACCEPTED and run.execution is not None:
            # The boot that admitted the run (TASK-1233 B1 (b)).
            run.execution.record_accept(event.raw)
        elif event.kind == AgentEventKind.RUN_TERMINAL and run.execution is not None:
            run.execution.record_exit(event.raw)
        elif (event.kind == AgentEventKind.ERROR
                and meta.get("error_code") == "credential_expired" and meta.get("provider")):
            from ..providers import credential_events

            credential_events.record(
                str(meta["provider"]), credential_events.EXPIRED,
                actor_type="bot", actor_id=bot_id or None, bot_id=bot_id or None)

    async def _steer_lifecycle(self, sub, run: _BridgeRun, event) -> None:
        """Settle a steer's records, then show clients its settled state."""
        meta = event_meta(event)
        message_id, state, proof = meta.get("message_id"), meta.get("state"), meta.get("proof")
        bot_id, user_id = run.config.get("bot_id"), run.config.get("user_id")
        if message_id and bot_id and user_id and state in LIFECYCLE_STARTED | LIFECYCLE_REJECTED:
            # TASK-4904: before the run can end, so the next turn knows what main has.
            from ..service.inter_bot_steer_lifecycle import settle_side_chats
            from ..utils.db import get_shared_engine

            await settle_side_chats(get_shared_engine(self._config), str(bot_id), str(user_id),
                                    str(message_id), started=state in LIFECYCLE_STARTED)
        if meta.get("origin") == "bot":
            # TASK-1300: settle the steered delivery row.
            await _settle_bot_steer(meta, run.execution)
        elif meta.get("joined_to"):
            # TASK-4901: this text belongs to the message it was added to, whose
            # own events speak for both. Only its loss is news, told as theirs.
            if state != LIFECYCLE_UNCERTAIN:
                return
            message_id = meta["joined_to"]
        elif message_id and bot_id and user_id:
            state, proof = await _readmit_stop_swept_steer(meta, bot_id, user_id)
        if not (message_id and state and bot_id and user_id):
            return
        item = steer_lifecycle_item(meta, message_id=message_id, state=state, proof=proof)
        if run.config.get("ordered_steer_events"):
            # Keep the consumption barrier in the SAME queue as text/tools. A
            # separate Redis publish can overtake previously buffered text.
            run.items.put(item)
            return
        # Non-worker consumers (including chat_full) retain their existing UI
        # lifecycle channel.
        try:
            await sub.publish_tool_event(bot_id, user_id, {
                **{k: v for k, v in item.items() if k != "event"},
                "_type": "steer_lifecycle", "bot_id": bot_id,
                "user_id": user_id, "ts": time.time(),
            })
        except Exception:
            logger.warning("Could not publish user steer lifecycle", exc_info=True)

    async def _abort_run(self, sub, run: _BridgeRun) -> None:
        """Ask the run's bridge to stop exactly this request."""
        result = await sub.send_rpc(
            "chat.abort", {"sessionKey": run.session_key, "requestId": run.request_id},
            f"abort_{uuid.uuid4().hex}", timeout_s=ABORT_RPC_TIMEOUT_S,
            backend=self.name,
            bot_id=str(run.config.get("bot_id") or "").strip() or None,
        )
        if result.get("cancelled") is not True:
            logger.warning("Abort unconfirmed request=%s: %s", run.request_id, result)

    async def _cancel_silent_run(self, sub, run: _BridgeRun) -> None:
        """Cancel a run that passed the inactivity limit, where that is safe."""
        # Never cancel a run this process is handing to its successor on
        # shutdown (TASK-1286). A resumed run that is only quiet goes back to
        # recovery.
        detached = run.execution is not None and run.execution.detach_requested()
        if detached or run.resume is not None:
            return
        try:
            await self._abort_run(sub, run)
        except Exception:
            logger.exception(
                "Could not confirm cancellation of timed-out request %s", run.request_id,
            )

    def get_last_stream_result(self) -> AgentResult | None:
        return getattr(self._thread_local, "last_stream_result", None)

    # ----- public API -----------------------------------------------------

    async def chat(
        self,
        prompt: str,
        config: dict,
        stream: bool = False,
    ) -> str:
        """Return just the text response (backward compat)."""
        result = await self.chat_full(prompt, config)
        return result.text

    async def chat_full(
        self,
        prompt: str,
        config: dict,
    ) -> AgentResult:
        """Run the agent and return a structured result with tool call data."""
        # Collect all stream results
        text_parts: list[str] = []
        tool_calls: list[AgentToolCall] = []

        config = dict(config)
        attachments = config.pop("attachments", None)
        for item in self.stream_raw(
            prompt, config, **({"attachments": attachments} if attachments else {}),
        ):
            if isinstance(item, str):
                text_parts.append(item)
            elif isinstance(item, dict):
                if item.get("event") == "tool_call":
                    if item.get("result") is not None and tool_calls:
                        # TOOL_END: update last tool call with result
                        tool_calls[-1].result = item["result"]
                    else:
                        # TOOL_START: new tool call
                        tool_calls.append(AgentToolCall(
                            name=item.get("name", "unknown"),
                            arguments=item.get("arguments", {}),
                        ))

        result = self.get_last_stream_result()
        if result:
            return result

        return AgentResult(
            text="".join(text_parts),
            tool_calls=tool_calls,
            provider=self.name,
        )

    async def health_check(self, config: dict) -> bool:
        """Check if bridge subscriber is connected."""
        subscriber = get_agent_subscriber()
        return subscriber is not None and subscriber.connected


def _private_session(session_id) -> str | None:
    """The session id when it is private, so the bridge runs the harness in a
    per-session temporary home (TASK-3002)."""
    from ..sessions.persistence import is_private_session

    sid = str(session_id or "").strip() or None
    return sid if sid and is_private_session(sid) else None
