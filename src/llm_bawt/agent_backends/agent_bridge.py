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
import logging
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Iterator

from .base import AgentBackend
from ..seed_framing import resolve_seed_framing
from ..room_freeze_notice import room_freeze_state, with_room_freeze_notice
from ..turn_cutoff_notice import with_cutoff_notice
from ..service.turn_stream_context import (
    SPEECH_IDLE_ITEM,
    SPEECH_IDLE_S,
    STREAM_IDLE_FLUSH_S,
    STREAM_IDLE_ITEM,
)
from ..service.upstream_status import upstream_status_queue_item
from ..utils.config import Config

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
    import queue as queue_mod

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
        except queue_mod.Empty:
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


async def _settle_bot_steer(payload: dict[str, Any], execution: Any) -> str | None:
    """Apply a bot steer's lifecycle to its delivery row (TASK-1300).

    The run's turn is the steer's target turn. Never raises: a failure here
    leaves the row where it is (``recover_expired`` and the claim's own
    settlement still run), and must not break the run's event stream.
    """
    from ..service.inter_bot_steer_lifecycle import apply_bot_steer_lifecycle

    try:
        from ..service.dependencies import get_service

        dispatcher = getattr(get_service(), "_inter_bot_dispatcher", None)
        if dispatcher is None:
            logger.warning("bot steer lifecycle %s: no delivery dispatcher", payload.get("steer_rpc_id"))
            return
        outcome = await asyncio.to_thread(
            apply_bot_steer_lifecycle, dispatcher, payload,
            target_turn_id=getattr(execution, "turn_id", None),
        )
        if "inbox_write" in payload and outcome != "ignored":
            record = await asyncio.to_thread(dispatcher.store.get, payload["inbox_write"]["delivery_id"])
            return record.user_message_id if record is not None else None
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
class AgentToolCall:
    """One tool invocation extracted from an agent-bridge response."""

    name: str
    arguments: dict[str, Any] = field(default_factory=dict)
    display_name: str = ""  # friendly name for UI (e.g. first word of exec command)
    result: Any | None = None
    tool_use_id: str | None = None

    def __post_init__(self):
        if not self.display_name:
            self.display_name = _friendly_tool_name(self.name, self.arguments)


class AgentTurnError(RuntimeError):
    """A bridge ERROR terminal, carrying its structured code (TASK-2836)."""

    def __init__(self, message: str, *, error_code: str | None = None,
                 provider: str | None = None) -> None:
        super().__init__(message)
        self.error_code = error_code if isinstance(error_code, str) and error_code else None
        self.provider = provider if isinstance(provider, str) and provider else None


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


def _friendly_tool_name(name: str, arguments: dict[str, Any]) -> str:
    if name == "exec":
        cmd = arguments.get("command", "")
        if cmd:
            first_word = cmd.split()[0] if cmd.split() else name
            first_word = first_word.rsplit("/", 1)[-1]
            return first_word
    return name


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
        timeout_seconds: Max wait for response (default: 600)
    """

    name = "agent-bridge"

    def __init__(self) -> None:
        self._config = Config()
        # Per-request state is stored in threading.local to avoid races
        # between concurrent stream_raw() calls (e.g. different bots).
        self._thread_local = threading.local()
        self._active_request_id: str | None = None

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
        from ..approval_policies import ToolApprovalPolicyStore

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
        timeout = int(config.get("timeout_seconds", 600))
        configured_request_id = str(config.get("request_id") or "").strip()
        request_id = configured_request_id or f"req_{uuid.uuid4().hex}"
        self._active_request_id = request_id  # diagnostics only; never abort authority
        execution = config.get("turn_execution")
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

        request_started = time.time()
        first_delta_at: float | None = None
        run_terminal_seen = False  # the run finished on its own (TASK-1286 detach)
        tool_calls: list[AgentToolCall] = []
        text_parts: list[str] = []
        upstream_model: str = ""
        token_usage: dict[str, Any] = {}
        termination_reason = "completed"
        event_callback = config.get("event_callback")

        def _notify_event(item: dict[str, Any]) -> None:
            if not callable(event_callback):
                return
            try:
                event_callback(item)
            except Exception:
                logger.debug("agent event callback failed", exc_info=True)

        import queue as queue_mod

        result_queue: queue_mod.Queue[str | dict | None] = queue_mod.Queue()
        error_holder: list[Exception] = []

        try:
            # Schedule async work on the running event loop from this sync context.
            # We use a separate thread with its own Redis client to avoid
            # event loop cross-contamination.
            import threading

            def _run_in_thread():
                async def _worker():
                    from agent_bridge.events import AgentEventKind
                    # Reuse the original URL for this loop's fresh client. Parsed
                    # pool kwargs do not retain it, and rebuilding host/port/db
                    # loses authentication, TLS and URL query options.
                    from agent_bridge.subscriber import RedisSubscriber
                    local_sub = RedisSubscriber(subscriber._redis_url)
                    await local_sub.connect()
                    pending_error: RuntimeError | None = None

                    async def _dispatch():
                        if execution is not None:
                            execution.check_cancelled()
                            # A worker detached before publication never starts the run.
                            execution.check_detached()
                        from llm_bawt.house_fallback import house_fallback_for

                        if not config.get("house"):
                            # TASK-2692: a mansion turn nobody reads would hang
                            # until the inactivity timeout; refuse it now.
                            from agent_bridge.consumer_liveness import (
                                BridgeUnavailable,
                                mansion_consumer_live,
                                unavailable_message,
                            )

                            pub_redis = getattr(local_sub, "_pub_redis", None)
                            if await mansion_consumer_live(pub_redis, self.name) is False:
                                raise BridgeUnavailable(unavailable_message(self.name))

                        if execution is not None:
                            await asyncio.to_thread(execution.begin_publication)
                        await local_sub.send_command(
                            session_key=session_key,
                            message=prompt,
                            request_id=request_id,
                            attachments=attachments or [],
                            system_prompt=config.get("system_prompt"),
                            system_prompt_delivery=config.get("system_prompt_delivery"),
                            model=config.get("model"),
                            backend=self.name,
                            inbox_next="inbox_next" in pinned_steer_caps,
                            bot_id=str(config.get("bot_id") or "").strip() or None,
                            user_id=str(config.get("user_id") or "").strip() or None,
                            trigger_message_id=trigger_message_id,
                            effort=(
                                str(config.get("effort")).strip().lower()
                                if config.get("effort") else None
                            ),
                            max_turns=(
                                int(config.get("max_turns"))
                                if config.get("max_turns") is not None else None
                            ),
                            skill_selection=config.get("skill_selection"),
                            injected_skills=config.get("injected_skills"),
                            room_freeze=room_freeze,
                            house=config.get("house"),
                            on_house_fallback=house_fallback_for(config),
                            subagent_model=(
                                str(config.get("subagent_model")).strip()
                                if config.get("subagent_model") else None
                            ),
                            disallowed_tools=(
                                config.get("disallowed_tools")
                                if isinstance(config.get("disallowed_tools"), list)
                                else None
                            ),
                            inject_messages=config.get("inject_messages"),
                            inject_seed_framing=seed_framing,
                            bridge_reset_action=config.get("bridge_reset_action"),
                            reset_skills=config.get("reset_skills"),
                            context_window=(
                                int(config.get("context_window"))
                                if config.get("context_window") else None
                            ),
                            compact_threshold=(
                                int(config.get("compact_threshold"))
                                if config.get("compact_threshold") else None
                            ),
                            responses_transport=(
                                str(config.get("responses_transport")).strip()
                                if config.get("responses_transport") else None
                            ),
                            openrouter_provider=(
                                config.get("openrouter_provider")
                                if isinstance(config.get("openrouter_provider"), dict)
                                else None
                            ),
                            # TASK-3052: only the local proxy adapter takes
                            # its upstream from the catalog access path.
                            local_base_url=(
                                str(config.get("base_url")).strip()
                                if config.get("access_path_provider") == "local"
                                and config.get("base_url")
                                else None
                            ),
                            responses_strict_tools=(
                                config.get("responses_strict_tools") is True
                            ),
                            responses_apply_patch=(
                                config.get("responses_apply_patch")
                                if config.get("responses_apply_patch") in ("freeform", "function")
                                else None
                            ),
                            codex_transport=(
                                str(config.get("codex_transport")).strip()
                                if config.get("codex_transport") else None
                            ),
                            mcp_tool_timeout_ms=(
                                int(config.get("mcp_tool_timeout_ms"))
                                if config.get("mcp_tool_timeout_ms") else None
                            ),
                            question_answer_wait_seconds=config.get("question_answer_wait_seconds"),
                            prompt_cache_ttl=config.get("prompt_cache_ttl"),
                            # TASK-2836: a scoped (quota-fallback) turn has its
                            # own SDK binding; it never resumes or writes back
                            # the canonical thread's provider session key.
                            thread_session_id=(
                                None if config.get("session_scope") else
                                str(config.get("thread_session_id") or "").strip()
                                or None
                            ),
                            thread_resume_id=(
                                None if config.get("session_scope") else
                                str(config.get("thread_resume_id") or "").strip()
                                or None
                            ),
                            explicit_thread=bool(config.get("explicit_thread")),
                            fork_session=bool(
                                config.get("fork_session") and not config.get("session_scope")
                            ),
                            task_turn_capability=(
                                str(config.get("task_turn_capability") or "").strip()
                                or None
                            ),
                            remote_mcp=remote_mcp,
                            # TASK-1295: the resolved endpoint's access path
                            # picks the bridge credential. Passed through as-is
                            # (None only when the catalog supplied none).
                            access_path=(
                                str(config["access_path"])
                                if config.get("access_path") is not None else None
                            ),
                            access_path_provider=(
                                str(config.get("access_path_provider") or "").strip()
                                or None
                            ),
                            secondary_route=config.get("secondary_route") or None,
                            private_session=_private_session(config.get("thread_session_id")),
                        )
                        if execution is not None and execution.dispatched():
                            # Stop won while send_command was in flight. Publish
                            # AFTER chat.send so cancellation cannot overtake it.
                            from agent_bridge.abort_contract import ABORT_RPC_TIMEOUT_S

                            result = await local_sub.send_rpc(
                                "chat.abort", {"sessionKey": session_key, "requestId": request_id},
                                f"abort_{uuid.uuid4().hex}", timeout_s=ABORT_RPC_TIMEOUT_S,
                                backend=self.name,
                                bot_id=str(config.get("bot_id") or "").strip() or None,
                            )
                            if result.get("cancelled") is not True:
                                logger.warning("Dispatch-time abort unconfirmed request=%s", request_id)
                        logger.info(
                            "%s request via bridge: session=%s request_id=%s",
                            self.name,
                            session_key, request_id,
                        )

                    try:
                        if resume is None:
                            await _dispatch()
                        else:
                            await resume.locate(local_sub._redis)
                        nonlocal first_delta_at, run_terminal_seen
                        async for event in local_sub.subscribe_run(
                            request_id, timeout_s=timeout,
                            should_stop=execution.detach_requested if execution is not None else None,
                        ):
                            if resume is not None and resume.handled(event):
                                continue
                            if event.kind == AgentEventKind.ASSISTANT_DELTA:
                                delta = event.text or ""
                                if delta:
                                    if first_delta_at is None:
                                        first_delta_at = time.time()
                                        logger.debug(
                                            "%s first-token latency: %.1fms request_id=%s",
                                        self.name,
                                            (first_delta_at - request_started) * 1000,
                                            request_id,
                                        )
                                    text_parts.append(delta)
                                    result_queue.put(delta)

                            elif event.kind == AgentEventKind.USAGE_UPDATE:
                                if event.token_usage:
                                    # The same final snapshot must reach chat_full()
                                    # on nonstream turns, not just the live queue.
                                    # ASSISTANT_DONE was already published, so this
                                    # overwrites its earlier unenriched usage.
                                    token_usage.clear()
                                    token_usage.update(event.token_usage)
                                    result_queue.put({
                                        "event": "live_usage",
                                        "token_usage": event.token_usage,
                                        "model": event.model,
                                    })

                            elif event.kind == AgentEventKind.STEER_LIFECYCLE:
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                message_id, state = meta.get("message_id"), meta.get("state")
                                bot_id, user_id = config.get("bot_id"), config.get("user_id")
                                if meta.get("origin") == "bot":
                                    # TASK-1300: settle the steered delivery row.
                                    history_message_id = await _settle_bot_steer(meta, execution)
                                    if "inbox_write" in meta:
                                        # SDK command UUID is not the durable history
                                        # UUID. Publish only a validated row's ID,
                                        # never the private write-proof envelope.
                                        if history_message_id is None:
                                            continue
                                        message_id = history_message_id
                                proof = meta.get("proof")
                                if meta.get("origin") != "bot" and message_id and bot_id and user_id:
                                    state, proof = await _readmit_stop_swept_steer(meta, bot_id, user_id)
                                if message_id and state and bot_id and user_id:
                                    # Keep the consumption barrier in the SAME queue
                                    # as text/tools. A separate Redis publish can
                                    # overtake previously buffered assistant text.
                                    lifecycle = {
                                        "event": "steer_lifecycle", "message_id": message_id,
                                        "state": state, "origin": meta.get("origin"),
                                        "proof": proof,
                                        "run_request_id": meta.get("run_request_id"),
                                        "steer_rpc_id": meta.get("steer_rpc_id"),
                                        # TASK-3806: the waiting row's controls.
                                        **{k: meta[k] for k in ("user_authored", "can_escalate", "can_cancel")
                                           if k in meta},
                                    }
                                    if config.get("ordered_steer_events"):
                                        result_queue.put(lifecycle)
                                    else:
                                        # Non-worker consumers (including chat_full)
                                        # retain their existing UI lifecycle channel.
                                        try:
                                            await local_sub.publish_tool_event(bot_id, user_id, {
                                                **{k: v for k, v in lifecycle.items() if k != "event"},
                                                "_type": "steer_lifecycle", "bot_id": bot_id,
                                                "user_id": user_id, "ts": time.time(),
                                            })
                                        except Exception:
                                            logger.warning("Could not publish user steer lifecycle", exc_info=True)

                            elif event.kind == AgentEventKind.UPSTREAM_STATUS:
                                result_queue.put(upstream_status_queue_item(event))

                            elif event.kind == AgentEventKind.ASSISTANT_DONE:
                                if isinstance(event.raw, dict) and event.raw.get("end_reason") == "aborted":
                                    from agent_bridge.abort_contract import abort_cause_of

                                    # TASK-1231B: carry the bridge's machine cause
                                    # (host_shutdown) to the turn row; None otherwise.
                                    result_queue.put({"event": "turn_cancelled",
                                                      "abort_cause": abort_cause_of(event.raw)})
                                if isinstance(event.raw, dict) and event.raw.get("new_session_ack"):
                                    from ..service.session_lifecycle.receipt import NewSessionReceipt
                                    from ..utils.db import get_shared_engine

                                    engine = get_shared_engine(self._config)
                                    if engine is None:
                                        raise RuntimeError("reset acknowledgement has no durable database")
                                    await asyncio.to_thread(
                                        NewSessionReceipt.record_provider_ack, engine,
                                        request_id=request_id,
                                        bot_id=str(config.get("bot_id") or ""), event=event,
                                    )
                                # Capture actual upstream model if provided
                                if event.model:
                                    nonlocal upstream_model
                                    upstream_model = event.model
                                    result_queue.put({
                                        "event": "metadata",
                                        "upstream_model": upstream_model,
                                    })
                                # Forward token usage / context window so the
                                # SSE generator can surface it on turn_complete
                                # for the chat UI's per-bubble usage pill.
                                if event.token_usage:
                                    token_usage.clear()
                                    token_usage.update(event.token_usage)
                                    result_queue.put({
                                        "event": "token_usage",
                                        "token_usage": event.token_usage,
                                    })
                                # Media the bridge persisted during the turn
                                # (e.g. Playwright screenshots) — forward the
                                # {asset_id, kind} refs so the app can attach
                                # them to this assistant reply.
                                if event.attachments:
                                    result_queue.put({
                                        "event": "attachments",
                                        "attachments": event.attachments,
                                    })
                                # ASSISTANT_DONE carries the complete response
                                # text.  Yield any portion not already streamed
                                # as deltas — this is critical for tool-heavy
                                # turns where the final synthesis text only
                                # appears in the done event, not as individual
                                # ASSISTANT_DELTA events.
                                done_text = event.text or ""
                                if done_text:
                                    accumulated = "".join(text_parts)
                                    if done_text.startswith(accumulated):
                                        extra = done_text[len(accumulated):]
                                        if extra.strip():
                                            text_parts.append(extra)
                                            result_queue.put(extra)
                                            logger.info(
                                                "ASSISTANT_DONE: supplemented %d chars "
                                                "(accumulated=%d, done=%d) request_id=%s",
                                                len(extra), len(accumulated),
                                                len(done_text), request_id,
                                            )
                                    elif len(done_text) > len(accumulated):
                                        # Deltas don't prefix-match done text;
                                        # yield the full done text so the
                                        # response is at least complete for
                                        # persistence.  May duplicate some
                                        # content in the SSE stream, but the
                                        # DB record will be correct on reload.
                                        logger.warning(
                                            "ASSISTANT_DONE: prefix mismatch, "
                                            "yielding full done_text (done=%d, "
                                            "accumulated=%d) request_id=%s",
                                            len(done_text), len(accumulated),
                                            request_id,
                                        )
                                        text_parts.clear()
                                        text_parts.append(done_text)
                                        result_queue.put(
                                            done_text[len(accumulated):]
                                            if accumulated
                                            else done_text
                                        )

                            elif event.kind == AgentEventKind.TOOL_PENDING:
                                # TASK-3378: display-only early row; the
                                # TOOL_START that follows is the real call.
                                pending_item = {
                                    "event": "tool_pending",
                                    "name": event.tool_name or "unknown",
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                    "tool_use_id": event.tool_use_id,
                                    # TASK-3873: known before the real start.
                                    "response_id": (event.raw or {}).get("response_id") or None,
                                }
                                # TASK-3670: args the model is still writing.
                                if event.tool_arguments:
                                    pending_item["arguments"] = event.tool_arguments
                                result_queue.put(pending_item)

                            elif event.kind == AgentEventKind.TOOL_START:
                                tc = AgentToolCall(
                                    name=event.tool_name or "unknown",
                                    arguments=event.tool_arguments or {},
                                    tool_use_id=event.tool_use_id,
                                )
                                tool_calls.append(tc)
                                logger.debug("%s tool event: %s", self.name, tc.display_name)
                                tool_item = {
                                    "event": "tool_call",
                                    "name": tc.display_name,
                                    "arguments": tc.arguments,
                                    "provider": event.provider,
                                    # Forward bridge-stamped originating user-msg UUID
                                    # so the SSE emitter doesn't have to fall back to
                                    # request-scope state.
                                    "trigger_message_id": event.trigger_message_id,
                                    # Forward the SDK tool_use id (toolu_…) so the
                                    # unified tool_start event can stamp it on the
                                    # live activity card.  AskUserQuestion's inline
                                    # picker pairs the card to its pending-question
                                    # row by this id; without it the live card can't
                                    # match and the picker only appears on reload.
                                    "tool_use_id": event.tool_use_id,
                                    # Parent Agent/Workflow tool_use_id when this call
                                    # is a sub-agent's inner activity — lets the UI nest
                                    # it under the parent card (TASK-344). None otherwise.
                                    "parent_tool_use_id": event.parent_tool_use_id,
                                    # TASK-1095: backend will report execution start.
                                    "exec_tracked": bool((event.raw or {}).get("exec_tracked")),
                                    # TASK-2110: provider id of the LLM response
                                    # that requested this call (None = unknown).
                                    "response_id": (event.raw or {}).get("response_id") or None,
                                }
                                if resume is not None:
                                    tool_item["ts"] = event.timestamp.timestamp()
                                _notify_event(tool_item)
                                result_queue.put(tool_item)

                            elif event.kind == AgentEventKind.TOOL_END:
                                if tool_calls:
                                    # Gateway may not include actual result —
                                    # use meta/summary or a placeholder so the
                                    # SSE handler always sees a non-None result.
                                    result = event.tool_result if event.tool_result is not None else "(completed)"
                                    # Match completion to its start by the stable SDK
                                    # tool_use id. Parallel calls need not finish LIFO.
                                    matched_call = tool_calls[-1]
                                    if event.tool_use_id:
                                        for candidate in reversed(tool_calls):
                                            if getattr(candidate, "tool_use_id", None) == event.tool_use_id:
                                                matched_call = candidate
                                                break
                                    matched_call.result = result
                                    tool_item = {
                                        "event": "tool_result",
                                        "name": matched_call.display_name,
                                        "arguments": matched_call.arguments,
                                        "result": result,
                                        "tool_result_payload": event.tool_result_payload,
                                        "provider": event.provider,
                                        "trigger_message_id": event.trigger_message_id,
                                        "tool_use_id": event.tool_use_id,
                                        # Carry the SDK failure flag (bridge-stamped
                                        # tool_error) downstream so the published
                                        # tool_end can persist is_error. Without this
                                        # the red error ring never lights for agent
                                        # turns — the flag died here.
                                        "is_error": event.tool_error,
                                        # Parent Agent/Workflow tool_use_id for nesting
                                        # sub-agent tool results under the parent card
                                        # (TASK-344). None for top-level calls.
                                        "parent_tool_use_id": event.parent_tool_use_id,
                                        # Media refs the bridge persisted for THIS
                                        # tool call (Playwright screenshots) so the
                                        # UI can render them inline in the tool card
                                        # immediately (TASK-483). The end-of-turn
                                        # ASSISTANT_DONE attachments flush is
                                        # unchanged and still backs history/reload.
                                        "attachments": event.attachments or None,
                                    }
                                    if resume is not None:
                                        tool_item["ts"] = event.timestamp.timestamp()
                                    _notify_event(tool_item)
                                    result_queue.put(tool_item)

                            elif event.kind == AgentEventKind.LLM_RESPONSE:
                                # TASK-2110: per-response identity + usage record.
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                if meta.get("response_id"):
                                    response_item = {"event": "llm_response", **meta}
                                    _notify_event(response_item)
                                    result_queue.put(response_item)

                            elif event.kind == AgentEventKind.TOOL_EXECUTING:
                                # TASK-1095: execution start (after queueing and
                                # any approval wait). Timing-only; never a tool row
                                # of its own.
                                if event.tool_use_id:
                                    result_queue.put({
                                        "event": "tool_executing",
                                        "tool_use_id": event.tool_use_id,
                                        "name": event.tool_name,
                                        "ts": event.timestamp.timestamp(),
                                    })

                            elif event.kind == AgentEventKind.AWAIT_TOOL_RESULT:
                                # Claude-code bridge has paused the SDK on an
                                # interactive tool call (AskUserQuestion).  The
                                # frontend renders a picker and POSTs the user's
                                # answer to /v1/chat/tool-result, which fans out
                                # a chat.tool_result Redis command back to the
                                # bridge — that resolves the pending Future and
                                # the SDK turn continues.  No state to mutate
                                # here; just forward the event downstream.
                                result_queue.put({
                                    "event": "await_tool_result",
                                    "tool_name": event.tool_name or "",
                                    "tool_use_id": event.tool_use_id or "",
                                    "arguments": event.tool_arguments or {},
                                    "session_key": event.session_key,
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                    "live_deadline": (event.raw or {}).get("live_deadline"),
                                })

                            elif event.kind == AgentEventKind.APPROVAL_DECISION:
                                # Persist in this app-owned run consumer, including
                                # chat_full() and detached/disconnected UI requests.
                                await self._persist_approval_decision(event, config)

                            elif event.kind == AgentEventKind.APPROVAL_REQUIRED:
                                logger.info(
                                    "DEBUG-292 agent_bridge: APPROVAL_REQUIRED received tool=%s tuid=%s raw_keys=%s",
                                    event.tool_name, event.tool_use_id,
                                    list((event.raw or {}).keys()),
                                )
                                # TASK-292: an approval-gated tool policy matched.
                                # The bridge denied the call and ended the turn;
                                # the app persists a tool_approval_requests row and
                                # surfaces an Approve/Deny card. The user's decision
                                # comes back via /v1/chat/approvals/{id}/resolve,
                                # which grants the bridge a one-shot allow and the
                                # client dispatches a continuation turn. Forward the
                                # event with its policy metadata (event.raw).
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                result_queue.put({
                                    "event": "approval_required",
                                    "tool_name": event.tool_name or "",
                                    "tool_use_id": event.tool_use_id or "",
                                    "arguments": event.tool_arguments or {},
                                    "session_key": event.session_key,
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                    "policy_id": meta.get("policy_id"),
                                    "severity": meta.get("severity") or "medium",
                                    "category": meta.get("category"),
                                    "subject": meta.get("subject") or "",
                                    "prompt": meta.get("prompt") or "",
                                    "grant_key": meta.get("grant_key") or "",
                                })

                            elif event.kind == AgentEventKind.TOOL_PREAPPROVED:
                                # TASK-305: a previously gated tool was re-attempted
                                # on this continuation turn and consumed a live
                                # one-shot grant. Forward so the UI can mark that
                                # specific tool card as pre-approved (gold/lock).
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                result_queue.put({
                                    "event": "tool_preapproved",
                                    "tool_name": event.tool_name or "",
                                    "tool_use_id": event.tool_use_id or "",
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                    "policy_id": meta.get("policy_id"),
                                    "severity": meta.get("severity") or "medium",
                                    "grant_key": meta.get("grant_key") or "",
                                })

                            elif event.kind == AgentEventKind.REASONING_DELTA:
                                # Model reasoning ("thinking"). Forward as a dict
                                # item — NOT a str — so downstream text
                                # accumulation (full_response_holder) never sees
                                # it and it cannot leak into the saved message.
                                # Deliberately does not touch text_parts or
                                # first_delta_at (reasoning is not the answer and
                                # must not register as first-token latency).
                                # TASK-301.
                                reasoning = event.text or ""
                                if reasoning:
                                    result_queue.put({
                                        "event": "reasoning",
                                        "text": reasoning,
                                        "provider": event.provider,
                                    })

                            elif event.kind == AgentEventKind.SUBAGENT_STARTED:
                                # TASK-344: sub-agent spawned by Agent/Workflow tool.
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                result_queue.put({
                                    "event": "subagent_started",
                                    "task_id": meta.get("task_id", ""),
                                    "description": meta.get("description", ""),
                                    "task_type": meta.get("task_type"),
                                    "tool_use_id": event.tool_use_id,
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                })

                            elif event.kind == AgentEventKind.SUBAGENT_PROGRESS:
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                result_queue.put({
                                    "event": "subagent_progress",
                                    "task_id": meta.get("task_id", ""),
                                    "description": meta.get("description", ""),
                                    "last_tool_name": event.tool_name,
                                    "status": meta.get("status"),
                                    "usage": meta.get("usage"),
                                    "failure": meta.get("failure"),
                                    "tool_use_id": event.tool_use_id,
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                })

                            elif event.kind == AgentEventKind.SUBAGENT_DONE:
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                result_queue.put({
                                    "event": "subagent_done",
                                    "task_id": meta.get("task_id", ""),
                                    "status": meta.get("status", "completed"),
                                    "summary": event.text or "",
                                    "usage": meta.get("usage"),
                                    "failure": meta.get("failure"),
                                    "tool_use_id": event.tool_use_id,
                                    "provider": event.provider,
                                    "trigger_message_id": event.trigger_message_id,
                                })

                            elif event.kind == AgentEventKind.FILE_CHANGED:
                                meta = event.raw if isinstance(event.raw, dict) else {}
                                file_data = meta.get("file")
                                if isinstance(file_data, dict):
                                    result_queue.put({
                                        "event": "file_changed",
                                        "file": file_data,
                                        "tool_name": event.tool_name,
                                        "arguments": event.tool_arguments or {},
                                        "tool_use_id": event.tool_use_id,
                                        "trigger_message_id": event.trigger_message_id,
                                    })

                            elif event.kind == AgentEventKind.RUN_ACCEPTED:
                                # The boot that admitted the run (TASK-1233 B1 (b)).
                                if execution is not None:
                                    execution.record_accept(event.raw)

                            elif event.kind == AgentEventKind.RUN_TERMINAL:
                                # The run's one terminal (TASK-1233 B1 source (a)).
                                run_terminal_seen = True
                                if execution is not None:
                                    execution.record_exit(event.raw)

                            elif event.kind == AgentEventKind.ERROR:
                                # Terminal failures can still carry a provider-reported
                                # last-iteration usage snapshot (TASK-304). Preserve it
                                # before raising so the app can persist usage-so-far.
                                if event.token_usage:
                                    token_usage.clear()
                                    token_usage.update(event.token_usage)
                                    result_queue.put({
                                        "event": "token_usage",
                                        "token_usage": event.token_usage,
                                    })
                                # Do not abort the run subscription immediately.
                                # Drain through run_done so any already-completed
                                # tool/file events queued before the error persist.
                                raw = event.raw if isinstance(event.raw, dict) else {}
                                pending_error = AgentTurnError(
                                    f"{self.name} error: {event.text}",
                                    error_code=raw.get("error_code"),
                                    provider=raw.get("provider"),
                                )
                                if raw.get("error_code") == "credential_expired" and raw.get("provider"):
                                    from llm_bawt.service.usage import credential_events
                                    credential_events.record(
                                        str(raw["provider"]), credential_events.EXPIRED,
                                        actor_type="bot", actor_id=str(config.get("bot_id") or "") or None,
                                        bot_id=str(config.get("bot_id") or "") or None)
                    except TimeoutError:
                        # Never cancel a run this process is handing to its
                        # successor on shutdown (TASK-1286).
                        detached = execution is not None and execution.detach_requested()
                        # A resumed run that is only quiet goes back to recovery.
                        if self.name == "claude-code" and not detached and resume is None:
                            try:
                                receipt = await local_sub.send_rpc(
                                    "chat.cancel",
                                    {"sessionKey": session_key, "requestId": request_id},
                                    request_id=f"cancel_{request_id}",
                                    backend=self.name,
                                )
                                if not receipt.get("ok"):
                                    logger.error("Bridge cancellation rejected: %s", receipt)
                            except Exception:
                                logger.exception(
                                    "Could not confirm cancellation of timed-out request %s",
                                    request_id,
                                )
                        raise
                    finally:
                        await local_sub.close()
                    if pending_error is not None:
                        raise pending_error

                try:
                    asyncio.run(_worker())
                except Exception as e:
                    error_holder.append(e)
                finally:
                    result_queue.put(None)  # sentinel

            t = threading.Thread(target=_run_in_thread, daemon=True)
            t.start()
            if execution is not None:
                execution.attach_stream_thread(t)

            # Drain the queue, yielding items to the caller
            yield from drain_with_idle_flush(result_queue, t.is_alive)

            if execution is not None and execution.detach_requested() and not run_terminal_seen:
                # TASK-1286: the stream ended because of detach (its subscriber
                # stops within one XREAD block), not because the run finished.
                # Join the thread with no timeout so the worker returns only
                # once nothing is left reading the run the next process will
                # reattach to. A run whose terminal arrived first ends normally.
                termination_reason = "detached"
                t.join()
                execution.check_detached()
            t.join(timeout=5.0)

            if error_holder:
                termination_reason = "error"
                raise error_holder[0]

        except Exception as exc:
            if termination_reason != "detached":
                termination_reason = "error"
            raise exc
        finally:
            end_time = time.time()
            logger.info(
                "%s stream termination: reason=%s total_latency_ms=%.1f request_id=%s",
                self.name,
                termination_reason,
                (end_time - request_started) * 1000,
                request_id,
            )
            full_text = "".join(text_parts)
            result = AgentResult(
                text=full_text,
                model=upstream_model or self.name,
                provider=self.name,
                duration_ms=int((end_time - request_started) * 1000),
                tool_calls=tool_calls,
                usage=dict(token_usage),
                raw={"request_id": request_id, "termination_reason": termination_reason},
            )
            self._thread_local.last_stream_result = result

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
