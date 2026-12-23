"""Chat completion streaming mixin (native + agent bridges).

Extracted from background_service.py — handles SSE streaming for
chat completions including tool call handling and bridge integration.
"""

from __future__ import annotations

import asyncio
import json
import threading
import time
import uuid
from typing import AsyncIterator

from agent_bridge.maintenance import is_new_command

from ..request_identity import AdmissionUnavailable as IdentityAdmissionUnavailable
from ..bots import (
    StreamingEmoteFilter,
    StreamingTTSScrubber,
    should_scrub_for_tts,
)
from ..default_user import request_user_id
from .inter_bot_claims import continuation_author, trigger_sent_at, turn_admission_claim, validate_inter_bot_claim
from .session_lifecycle.bridge_reset import BridgeSessionResetMixin
from .http_errors import client_error_text, safe_error_text
from .logging import RequestContext, generate_request_id, get_service_logger
from .schemas import ChatCompletionRequest
from .stream_request_attachments import prepare_stream_request_attachments
from .turn_attachments import TurnAttachments
from .ordinary_turn_queue import admit_ordinary_agent_turn
from .owned_thread import finish_in_thread, run_in_thread
from .tool_event_coordinator import ToolEventCoordinator
from .turn_admission import (
    MAIN_LANE,
    SIDE_LANE,
    AdmissionFenceLost,
    AdmissionUnavailable,
    TargetBusy,
    turn_start_extensions,
)
from .turn_stream_context import TurnStreamContext
from .turn_stream_finalize import turn_failure_suffix
from .turn_stream_worker import TurnStreamWorker

log = get_service_logger(__name__)


def stream_stop_events(response_id: str, created: int, model: str) -> list[str]:
    """OpenAI stream trailer: an empty stop chunk followed by [DONE]."""
    stop = {
        "id": response_id, "object": "chat.completion.chunk", "created": created, "model": model,
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
    }
    return [f"data: {json.dumps(stop)}\n\n", "data: [DONE]\n\n"]


def request_failed_events(response_id: str, created: int, model: str, error: Exception) -> list[str]:
    """In-band failure for a stream whose 200 headers were already sent."""
    warning = {"object": "service.warning", "model": model, "warnings": [
        f"request_failed: {client_error_text(error, 'Streaming request failed')}"]}
    return [f"data: {json.dumps(warning)}\n\n", *stream_stop_events(response_id, created, model)]

# TASK-622: the streaming coalescing (_TEXT_DELTA_FLUSH_CHARS) and approval-
# persist retry knobs (_APPROVAL_PERSIST_*) now live in turn_stream_context.py
# alongside the worker/publisher that use them.


class ChatStreamingMixin(BridgeSessionResetMixin):
    """Mixin providing streaming chat completions for BackgroundService.

    Agent session reset lives on the inherited
    :class:`BridgeSessionResetMixin` (TASK-554).
    """


    async def chat_completion_stream(
        self,
        request: ChatCompletionRequest,
    ) -> AsyncIterator[str]:
        from .turn_terminal_follower import TerminalFollowerScope

        terminal_scope = TerminalFollowerScope(self._turn_log_store)
        stream = self._chat_completion_stream(request, terminal_scope=terminal_scope)
        try:
            async for event in stream:
                yield event
        except (asyncio.CancelledError, GeneratorExit):
            # TASK-2541: a disconnect before launch (persist or /new prep)
            # settles the admitted row instead of leaving it open.
            await finish_in_thread(terminal_scope.abandon_unlaunched)
            raise
        except Exception as exc:
            # TASK-3320: fail_setup commits the turn row; keep that DB work off
            # the event loop. It finishes before close_if_unlaunched below.
            await finish_in_thread(
                terminal_scope.fail_setup, safe_error_text(exc, "Turn setup failed"),
            )
            raise
        finally:
            try:
                await stream.aclose()
            finally:
                terminal_scope.close_if_unlaunched()

    async def _chat_completion_stream(
        self, request: ChatCompletionRequest, *, terminal_scope,
    ) -> AsyncIterator[str]:
        """Handle a streaming chat completion request.

        Uses llm_bawt's internal history + memory for context.
        Yields Server-Sent Events (SSE) formatted chunks.
        """
        # Flush an SSE comment IMMEDIATELY so the reverse proxy (Traefik) and
        # the Next.js /api/chat passthrough see bytes the instant the response
        # opens, before any of the slow setup below (model resolution, history
        # build, object-store attachment fetch, and — for agent bots — the
        # upstream image upload/analysis that delays the first real delta by
        # several seconds).  Without an early byte, a slow first token can trip
        # a gateway timeout and surface as a 502 on the client even though the
        # turn completes server-side.  Comment lines (": ...") are part of the
        # SSE spec and are ignored by every consumer — browser EventSource and
        # our own reader (ChatStreamContext skips lines starting with ":").
        yield ": connected\n\n"

        # Claim validation reads the DB and may call the MCP server
        # synchronously: keep it off the event loop (TASK-2802).
        inter_bot_author = await asyncio.to_thread(validate_inter_bot_claim, self, request)

        # Create request context for logging
        if request.client_system_context is not None:
            req_path = f"/v1/botchat/{request.bot_id}/{request.user}/chat/completions"
        else:
            req_path = "/v1/chat/completions"
        ctx = RequestContext(
            request_id=generate_request_id(),
            method="POST",
            path=req_path,
            model=request.model,
            bot_id=request.bot_id,
            user_id=request.user,
            stream=True,
        )

        # Log incoming request (verbose mode will show the full payload)
        log.api_request(ctx, request.model_dump(exclude_none=True))

        bot_id = request.bot_id or self._default_bot
        user_id = await request_user_id(self.config, request.user)
        from ..message_authorship import AuthorReference
        user_author = inter_bot_author or continuation_author(request) or AuthorReference.user(user_id)
        local_mode = not request.augment_memory

        # Immutable automation/routing endpoints use disposable request-local
        # instances. Ordinary turns retain their existing cached resolver.
        from .stream_execution_selection import select_stream_execution
        try:
            # Catalog/registry reads and instance builds stay off the event loop.
            model_alias, model_warnings, prompt_instance, prompt_record = await asyncio.to_thread(
                select_stream_execution, self, request, bot_id, local_mode,
            )
        except Exception as e:
            log.api_error(ctx, str(e), 400)
            raise

        response_id = f"chatcmpl-{uuid.uuid4().hex[:12]}"
        created = int(time.time())

        # Get cached LLMBawt instance
        try:
            llm_bawt = prompt_instance or await asyncio.to_thread(
                self._get_llm_bawt, model_alias, bot_id, user_id, local_mode,
            )
        except Exception as e:
            log.api_error(ctx, str(e), 500)
            for event in request_failed_events(response_id, created, model_alias, e):
                yield event
            return

        turn_attachments = await TurnAttachments.resolve(
            request, client=llm_bawt.client, bot_id=bot_id, user_id=user_id, log=log,
            prepare=prepare_stream_request_attachments,
        )
        user_prompt = turn_attachments.user_prompt
        user_attachments = turn_attachments.images
        attachments_to_persist = turn_attachments.refs
        media_store = turn_attachments.media_store
        private_files = turn_attachments.private_files

        # Extract the user message ID so tool-call events and turn logs are
        # joinable with the frontend's history rendering.  Prefer the explicit
        # request.user_message_id (frontend-supplied UUID) and fall back to
        # scanning the trailing user message in request.messages.
        trigger_message_id = getattr(request, "user_message_id", None)
        if not trigger_message_id:
            for _m in reversed(request.messages):
                if _m.role != "user":
                    continue
                _mid = getattr(_m, "id", None) or getattr(_m, "message_id", None)
                if isinstance(_mid, str) and _mid.strip():
                    trigger_message_id = _mid.strip()
                    break
        # Every streaming turn needs one exact, durable trigger UUID before the
        # turn log and agent command are created. BawtHub already supplies one;
        # direct/server callers may not. Minting here keeps the history row,
        # turn_log, bridge events, and task association on the same join key.
        if not trigger_message_id:
            trigger_message_id = str(uuid.uuid4())

        # Frontend-minted UUID for the ASSISTANT reply row. Persisting the
        # assistant message under this id makes the live streaming bubble and the
        # reloaded history row share ONE id, so they merge into a single bubble
        # (closes the EPIC TASK-217 assistant-identity gap). Callers that send
        # none (CLI, server-originated turns) get one minted here, as nonstream
        # does, so turn_start/turn_complete carry the id the row is saved under
        # and an open chat window merges instead of duplicating (TASK-1393).
        _amid = getattr(request, "assistant_message_id", None)
        assistant_message_id = (
            _amid.strip() if isinstance(_amid, str) and _amid.strip() else str(uuid.uuid4())
        )

        # TASK-425: an attachment-only turn (empty text + resolved images) is
        # a real user message, not a missing one.
        if not turn_attachments.has_user_turn:
            warning_data = {
                "object": "service.warning",
                "model": model_alias,
                "warnings": ["request_failed: No user message found in request"],
            }
            yield f"data: {json.dumps(warning_data)}\n\n"
            data = {
                "id": response_id,
                "object": "chat.completion.chunk",
                "created": created,
                "model": model_alias,
                "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
            }
            yield f"data: {json.dumps(data)}\n\n"
            yield "data: [DONE]\n\n"
            return

        chunk_queue: asyncio.Queue = asyncio.Queue()
        full_response_holder = [""]  # Use list to allow mutation in nested function
        # TTS scrub decision — computed ONCE here (single source of truth via
        # should_scrub_for_tts), tracked on the turn, and shared by every
        # downstream consumer: the turn_start flag, the block-boundary scrubber
        # that emits `tts_delta` events, and the persisted `tts_scrubbed` column.
        tts_scrub = should_scrub_for_tts(llm_bawt.bot)
        tts_scrubber = StreamingTTSScrubber() if tts_scrub else None
        reasoning_holder = [""]  # TASK-301: accumulated model reasoning, persisted display-only
        animation_holder = [None]   # Populated by the embedding classifier (TASK-215)
        tool_context_holder = [""]  # Store tool context from native tool calls
        tool_call_details_holder: list[dict] = []
        timing_holder = [0.0, 0.0]  # [start_time, end_time]
        cancelled_holder = [False]  # Track if we were cancelled
        token_usage_holder: list[dict | None] = [None]  # Captures upstream SDK token usage for turn_complete
        # {asset_id, kind} refs for media the agent backend persisted during the
        # turn (e.g. Playwright screenshots) — attached to the assistant reply.
        agent_attachments_holder: list[dict] = []
        # TASK-269: tool_use_id of an AskUserQuestion the agent deferred this
        # turn.  Set when an await_tool_result chunk arrives; consumed at turn
        # completion to mark end_reason="question" + question_id on the turn log
        # and in the turn_complete event so the UI renders a QuestionMessage.
        question_id_holder: list[str | None] = [None]
        # TASK-292: request_id of an approval-gated tool call deferred this turn.
        # Set when an approval_required chunk arrives; consumed at turn
        # completion to mark end_reason="approval" so the UI keeps the card.
        approval_id_holder: list[str | None] = [None]
        # TASK-306 Section A: structured failure when a gated tool's approval
        # row could NOT be durably committed. When set, the turn ends honestly
        # (end_reason="approval_persist_failed") and the user is told the gate
        # did not reach them — never a silent success.
        approval_persist_failed_holder: list[dict | None] = [None]

        # Capture the event loop before entering the thread
        loop = asyncio.get_running_loop()

        # Start new generation.
        # Agent-backend bots queue messages as separate runs, so we must NOT
        # cancel a previous generation — each request streams independently.  For native models we cancel the
        # previous generation so only the latest request runs.
        is_agent_backend = llm_bawt.client.model_definition.get("type") in ("agent_backend", "claude-code")

        # Admission must succeed before _start_generation cancels the prior
        # chat generation. Agent turns use independent execution handles.
        cancel_event = threading.Event()
        done_event = threading.Event()
        _reserved_turn_id = getattr(request, "inter_bot_turn_id", None)
        turn_log_id = (
            _reserved_turn_id.strip()
            if isinstance(_reserved_turn_id, str) and _reserved_turn_id.strip()
            else f"turn-{uuid.uuid4().hex}"
        )

        # Abort routing retains the ordinary per-bot/user bridge key; explicit
        # SDK transcript identity is carried separately by thread_binding.
        oc_session_key: str | None = None
        admission_claim = turn_admission_claim(self, request)
        # TASK-3887: decided before the thread binding, which it may redirect.
        side = False
        if is_agent_backend:
            from .side_chat import request_side

            try:
                side = await run_in_thread(
                    request_side, self._turn_log_store.engine, request,
                    claimed=admission_claim is not None, user_prompt=user_prompt,
                )
            except ValueError as exc:
                log.api_error(ctx, f"admission refused: {exc}", 409)
                for event in request_failed_events(response_id, created, model_alias, exc):
                    yield event
                return
        # TASK-501: seed history the app pre-assembles and pushes to the bridge
        # so it need not call back to /v1/history/context-seed. Stays None
        # unless this is a claude-code agent turn that will open a fresh session.
        inject_seed_messages: list | None = None
        # TASK-252: request-local explicit-thread binding (None = continuous).
        thread_binding: dict | None = None
        if is_agent_backend:
            bc = getattr(llm_bawt.bot, "agent_backend_config", None) or {}
            backend_name = getattr(llm_bawt.bot, "agent_backend", "")
            # TASK-276: the "local" backend routes the same way claude-code /
            # codex do — f"{bot_id}:{user_id}" — so chat.abort RPCs reach the
            # right active stream on the local-model-bridge.  Fall back to the
            # client's resolved backend when the bot has no agent_backend set
            # (local GPU bots are ordinary chat bots whose model_definition was
            # rewritten to type=agent_backend/backend=local in core.py).
            client_backend = ""
            try:
                client_backend = str(
                    llm_bawt.client.model_definition.get("backend") or ""
                ).strip()
            except Exception:
                client_backend = ""
            if backend_name in ("claude-code", "codex") or client_backend == "local":
                oc_session_key = f"{bot_id}:{user_id}:side" if side else f"{bot_id}:{user_id}"
            else:
                oc_session_key = bc.get("session_key")

            # Resolve the request-local thread binding BEFORE the seed
            # decision. Explicit selection wins; otherwise bind the current
            # ACTIVE thread so seed/resume decisions use canonical per-thread
            # metadata rather than the retired bot scalar.
            # TASK-2395: DB-bound; keep it off the event loop.
            thread_binding = await run_in_thread(self._bind_agent_thread, llm_bawt, request)
            if prompt_record and (not thread_binding or not thread_binding.get("explicit_thread")):
                raise ValueError("Scheduled prompt could not bind its isolated thread")
            # Explicit selection is a read-only validation. Resolving an
            # unscoped active thread can CREATE one, so defer it and every /new
            # effect until the turn has passed admission below.

        # Persist turn log immediately so the user's prompt is recorded
        # even if the backend times out or errors before responding.
        # TASK-269: a continuation turn answering a deferred question carries
        # the awaiting turn as parent_turn_id (threads the chain + drives
        # cross-tab resolution via turn_start{parent_turn_id}).
        parent_turn_id = getattr(request, "parent_turn_id", None)
        answered_question_id = getattr(request, "answered_question_id", None)
        try:
            # TASK-2395: admission can wait on a per-target advisory lock;
            # run it in a worker so contention never stalls the event loop.
            decision = await run_in_thread(
                admit_ordinary_agent_turn,
                self, llm_bawt.bot, request, is_agent_backend=is_agent_backend,
                admission_claim=admission_claim, bot_id=bot_id, user_id=user_id,
                user_prompt=user_prompt, trigger_message_id=trigger_message_id,
                side=side,
            )
        except (ValueError, AdmissionUnavailable, AdmissionFenceLost, IdentityAdmissionUnavailable) as exc:
            # Headers are already sent; report the refusal in-band, never a
            # silently truncated stream.
            log.api_error(ctx, f"admission refused: {exc}", getattr(exc, "status_code", 409))
            for event in request_failed_events(response_id, created, model_alias, exc):
                yield event
            return
        if decision is not None:
            from .side_chat import publish_side_ended_by_new

            await publish_side_ended_by_new(self, bot_id, user_id, user_prompt)
            yield f"data: {json.dumps(decision.receipt())}\n\n"
            yield "data: [DONE]\n\n"
            return
        from .turn_terminal_admission import direct_protocol_options
        protocol_options = await direct_protocol_options(
            self.config, bot_id, request, user_prompt, admission_claim,
        )
        from ..sessions.persistence import bind_turn_for_session
        # TASK-3002: bind the turn's session sink before its first write.
        await run_in_thread(
            bind_turn_for_session, turn_log_id, getattr(request, "session_id", None), bot_id, user_id,
        )
        try:
            admission_lease, abandoned = await finish_in_thread(
                self._persist_turn_log,
                turn_id=turn_log_id, request_id=ctx.request_id, path=ctx.path,
                stream=True, model=model_alias, bot_id=bot_id, user_id=user_id,
                status="streaming", latency_ms=None, user_prompt=user_prompt,
                prepared_messages=[], response_text="", agent_session_key=oc_session_key,
                trigger_message_id=trigger_message_id, assistant_message_id=assistant_message_id,
                parent_turn_id=parent_turn_id, admission_claim=admission_claim,
                **protocol_options,
                request_extensions=turn_start_extensions(
                    request, is_agent_backend=is_agent_backend, admission_claim=admission_claim,
                    side=side,
                ),
            )
        except TargetBusy as refused:  # TASK-1233 C4: refuse a direct start in-band
            if admission_claim is not None or not (side or hasattr(refused, "status_code")):
                raise  # a durable producer defers it as TargetBusy (not an attempt)
            if side and not hasattr(refused, "status_code"):
                from .side_chat import SideChatRefused

                refused = SideChatRefused("side_busy")
            log.api_error(ctx, f"admission refused: {refused}", refused.status_code)
            for event in request_failed_events(response_id, created, model_alias, refused):
                yield event
            return
        if admission_lease is not None and admission_lease.assistant_message_id:
            assistant_message_id = admission_lease.assistant_message_id
        # The follower's first renewal is a DB write; keep it off the loop.
        _, admit_cancelled = await finish_in_thread(
            terminal_scope.admitted,
            admission_lease, turn_id=turn_log_id, cancel_event=cancel_event,
            is_agent=is_agent_backend,
            on_close=lambda: self._end_generation(cancel_event, done_event, bot_id),
        )
        if abandoned or admit_cancelled:
            # TASK-2541: the caller left while the turn row was being written.
            # Never launch; the outer cleanup settles the now-owned row.
            raise asyncio.CancelledError()
        from ..content_provenance import ContentTurn
        from .content_lineage import inherit_admitted_request

        content_note = await asyncio.to_thread(
            inherit_admitted_request, self, request,
            ContentTurn(bot_id, user_id, turn_log_id, trigger_message_id),
        )
        # TASK-2502: the lineage marker is model-only (outbound context_prefix);
        # user_prompt stays the clean body for turn_start, history and logs.
        if is_agent_backend:
            from .turn_task_attribution import stamp_turn_task
            await stamp_turn_task(
                self._turn_log_store, turn_id=turn_log_id, bot_id=bot_id, user_id=user_id,
            )
        chat_reset = None
        if not is_agent_backend:
            try:
                from .session_lifecycle.execution import NewSessionExecution

                chat_reset = await run_in_thread(
                    NewSessionExecution.prepare_chat,
                    self, llm_bawt, request, bot_id=bot_id,
                    user_id=user_id, user_prompt=user_prompt,
                )
                if chat_reset is not None:
                    # Bind history AND the terminal UI event to the exact keyed
                    # successor, not an active thread selected on a later turn.
                    request = request.model_copy(update={"session_id": chat_reset.session_id})
            except Exception as exc:
                # Off the loop: this write blocked it behind a schema lock (TASK-3320).
                await asyncio.to_thread(
                    self._update_turn_log,
                    turn_id=turn_log_id, status="error",
                    error_text=f"Chat reset setup failed: {safe_error_text(exc)}",
                )
                raise
            if terminal_scope.follower is None:
                cancel_event, done_event = await self._start_generation(bot_id)
            else:
                cancel_event, done_event = await self._start_generation(
                    bot_id, cancel_event=cancel_event, done_event=done_event,
                )

        from .session_lifecycle.execution import NativeSelectedHistory

        selected_history = NativeSelectedHistory.take(
            request, llm_bawt, bot_id=bot_id, user_id=user_id,
            turn_id=turn_log_id, trigger_message_id=trigger_message_id,
            is_agent_backend=is_agent_backend, admission_claim=admission_claim,
        )

        task_turn_capability: str | None = None
        bridge_reset_action: str | None = None
        bridge_prompt: str | None = None
        auto_new = None
        session_id: str = ""
        session_resumption = None
        if is_agent_backend:
            try:
                from .agent_new_rotation import prepare_delivery_new_binding
                from .session_lifecycle.execution import NewSessionExecution

                def _prepare_agent_reset(binding):
                    # TASK-2395: binding, /new summarize (bounded thread
                    # join), seed build and rotation are blocking DB/LLM
                    # work; the caller runs this in a worker thread.
                    if binding is None:
                        binding = self._resolve_active_thread_binding(
                            llm_bawt, retry_transient=True,
                        )
                    binding, delivery_new_id = prepare_delivery_new_binding(
                        self, llm_bawt, request, bot_id=bot_id, user_id=user_id,
                        user_prompt=user_prompt, thread_binding=binding,
                        backend_name=backend_name,
                    )
                    return NewSessionExecution.prepare_agent(
                        self, llm_bawt, request, bot_id=bot_id,
                        user_prompt=user_prompt, model_alias=model_alias,
                        thread_binding=binding, delivery_id=delivery_new_id,
                        backend_name=backend_name, prompt_record=prompt_record,
                    )

                prepared_reset = await run_in_thread(_prepare_agent_reset, thread_binding)
                inject_seed_messages = prepared_reset.seed_messages
                thread_binding = prepared_reset.thread_binding
                bridge_reset_action = prepared_reset.bridge_reset_action
                bridge_prompt = prepared_reset.bridge_prompt
                auto_new = prepared_reset.auto_new
                session_id = (
                    str(thread_binding.get("thread_session_id") or "").strip()
                    if thread_binding else ""
                )
                # Ordinary accepted bindings, including explicitly reopened
                # archives, advance the bot-wide pointer before inference.
                # Reset commands need a first-transition stamp at the rotation
                # boundary; never advance this pointer on a keyed replay.
                reset_turn = is_new_command(user_prompt) or prepared_reset.auto_new is not None
                if (
                    session_id and not getattr(request, "inter_bot_session_policy", None)
                    and ((thread_binding or {}).get("explicit_thread") or not reset_turn)
                ):
                    session_resumption = await run_in_thread(
                        self._turn_log_store.accept_session_binding,
                        turn_id=turn_log_id, bot_id=bot_id, user_id=user_id,
                        session_id=session_id, admission_claim=admission_claim,
                        record_resumption=not reset_turn,
                    )
                from .session_continuity import record_session_continuity
                # Config reads and the DB commit block; keep them off the loop
                # (TASK-3000). Awaited, so ordering relative to the seed holds.
                await run_in_thread(record_session_continuity, llm_bawt, thread_binding,
                                    inject_seed_messages, bot_id=bot_id, user_id=user_id,
                                    history_scope=prepared_reset.history_scope,
                                    report_empty=prepared_reset.report_empty_seed,
                                    seed_size=prepared_reset.seed_size)
                from ..inspection_admission import inspection_is_fresh
                from ..task_turn_context import mint_for_agent_turn

                web_admission = request._inspection_web_admission
                inspection = None
                if (
                    web_admission and web_admission[:2] == (bot_id, user_id)
                    and user_author == AuthorReference.user(user_id)
                    and request._internal_approval_claim is None
                    and inspection_is_fresh(web_admission.admitted_at, int(time.time()))
                ):
                    inspection = (web_admission.account_id, web_admission.origin, web_admission.admitted_at)
                task_turn_capability = mint_for_agent_turn(
                    backend=str(getattr(llm_bawt.bot, "agent_backend", "") or ""),
                    session_id=session_id,
                    turn_id=turn_log_id,
                    trigger_message_id=trigger_message_id,
                    bot_id=bot_id,
                    user_id=user_id,
                    inspection=inspection,
                )
            except Exception as exc:
                # Off the loop: this write blocked it behind a schema lock (TASK-3320).
                await asyncio.to_thread(
                    self._update_turn_log,
                    turn_id=turn_log_id, status="error",
                    error_text=f"Agent turn setup failed: {safe_error_text(exc)}",
                )
                raise
            if side:
                from .side_chat import with_side_notice

                content_note = await run_in_thread(
                    with_side_notice, content_note, thread_binding, bot_id)
        elif chat_reset is not None:
            session_id = chat_reset.session_id
            auto_new = chat_reset.auto_new
            thread_binding = {"thread_session_id": session_id}
        if terminal_scope.follower is not None:
            from .turn_terminal_sessions import bind_terminal_session

            # TASK-2814: resolves and commits the session binding in the DB.
            session_id = await asyncio.to_thread(
                bind_terminal_session,
                terminal_scope.follower, llm_bawt, bot_id=bot_id, user_id=user_id,
                resolved_session_id=session_id or getattr(request, "session_id", None),
                is_agent=is_agent_backend,
            )
        mcp_turn_capability: str | None = None
        if not is_agent_backend:
            # Regular bots call BawtHub MCP under this turn's own identity.
            from ..task_turn_context import mint_mcp_turn_identity

            mcp_turn_capability = mint_mcp_turn_identity(
                llm_bawt, turn_id=turn_log_id, trigger_message_id=trigger_message_id,
            )
        # Record which continuation turn carried the answer back to the agent.
        if answered_question_id:
            try:
                self._pending_question_store.set_answered_turn(
                    answered_question_id, turn_log_id,
                )
            except Exception as _link_err:
                log.debug("set_answered_turn failed for %s: %s", answered_question_id, _link_err)

        # Capture Redis subscriber for direct publish from the background
        # thread — ensures tool events (and turn_complete) reach Redis even
        # if the SSE generator is cancelled (client disconnect / page refresh).
        _redis_sub = getattr(self, "_redis_subscriber", None)

        _approval_handled: set[str] = set()
        _await_handled: set[str] = set()
        _upstream_model = [None]  # Actual model reported by agent backend
        _tool_event_coordinator = ToolEventCoordinator(self._turn_log_store.engine)
        _turn_ctx = TurnStreamContext(
            svc=self,
            request=request,
            llm_bawt=llm_bawt,
            loop=loop,
            bot_id=bot_id,
            user_id=user_id,
            model_alias=model_alias,
            user_prompt=user_prompt,
            content_note=content_note,
            user_attachments=user_attachments,
            private_files=private_files,
            user_author=user_author,
            attachments_to_persist=attachments_to_persist,
            media_store=media_store,
            trigger_message_id=trigger_message_id,
            assistant_message_id=assistant_message_id,
            turn_log_id=turn_log_id,
            is_agent_backend=is_agent_backend,
            inject_seed_messages=inject_seed_messages,
            thread_binding=thread_binding,
            bridge_reset_action=bridge_reset_action,
            auto_new=auto_new,
            bridge_prompt=bridge_prompt,
            chat_reset=chat_reset,
            selected_history=selected_history,
            task_turn_capability=task_turn_capability,
            mcp_turn_capability=mcp_turn_capability,
            cancel_event=cancel_event,
            done_event=done_event,
            chunk_queue=chunk_queue,
            tts_scrub=tts_scrub,
            tts_scrubber=tts_scrubber,
            full_response_holder=full_response_holder,
            reasoning_holder=reasoning_holder,
            animation_holder=animation_holder,
            tool_context_holder=tool_context_holder,
            tool_call_details_holder=tool_call_details_holder,
            timing_holder=timing_holder,
            cancelled_holder=cancelled_holder,
            token_usage_holder=token_usage_holder,
            agent_attachments_holder=agent_attachments_holder,
            question_id_holder=question_id_holder,
            approval_id_holder=approval_id_holder,
            approval_persist_failed_holder=approval_persist_failed_holder,
            _redis_sub=_redis_sub,
            _tool_event_coordinator=_tool_event_coordinator,
            _approval_handled=_approval_handled,
            _await_handled=_await_handled,
            _upstream_model=_upstream_model,
            terminal_follower=terminal_scope.follower,
            terminal_history_session_id=session_id if terminal_scope.follower is not None else None,
        )
        from .turn_execution import TurnExecution, turn_executions
        if terminal_scope.follower is not None:
            _turn_ctx.execution = terminal_scope.follower.execution
        else:
            _turn_ctx.execution = TurnExecution(
                turn_log_id, cancel_event, is_agent=is_agent_backend, store=self._turn_log_store,
            )
            turn_executions.register(_turn_ctx.execution)
        _turn_worker = TurnStreamWorker(_turn_ctx)

        # Announce turn kickoff to the unified SSE stream BEFORE the worker
        # thread starts.  Other clients subscribed to this bot (other browser
        # tabs, the dashboard, CLI tools, scheduled jobs) flip their "bot is
        # active" indicators on the turn_start event — without it they'd only
        # find out a turn was running when the first tool_start arrived
        # (could be many seconds for non-tool turns) or on the next page
        # refresh via /api/chat/active-bots.  turn_complete (line ~1435)
        # is the matching teardown event.
        #
        # TASK-358: the payload also carries the user message itself
        # (``role``/``content``/``attachments``) so a SECOND window with no
        # prior bubble for this turn can render the USER BUBBLE live — not
        # just the "bot is active" rail. ``content`` is already rendered
        # client-side elsewhere (history + the originating tab's own optimistic
        # bubble), so this is not new exposure. ``attachments`` is enriched to
        # the SAME shape /v1/history emits ({asset_id, kind, mime_type, width,
        # height, urls}) via the canonical serializer, so the client can reuse
        # ``normalizeHistoryAttachment`` verbatim. Enrichment does a synchronous
        # media_assets SELECT, so it is offloaded to a thread and only when the
        # turn actually carries attachments (the common no-attachment path skips
        # all of it).
        turn_start_attachments: list[dict] = []
        if attachments_to_persist:
            try:
                turn_start_attachments = await asyncio.to_thread(
                    _turn_worker._enrich_turn_start_attachments
                )
            except Exception as _att_err:
                # A degraded MediaStore must never block the turn_start
                # announcement — fall back to no attachments (text bubble
                # still renders; images fill in on the receiving tab's next
                # history load).
                log.warning(
                    "TASK-358: turn_start attachment enrichment failed: %s",
                    _att_err,
                )
                turn_start_attachments = []

        from ..entity_presentation import EntityPresentationResolver
        assistant_author = AuthorReference.bot(bot_id)
        # TASK-3293: two sync DB reads; keep them off the event loop.
        author_presentations = await asyncio.to_thread(
            EntityPresentationResolver(self._turn_log_store.engine).resolve_many_safe,
            [user_author, assistant_author],
        )

        sent_at = await asyncio.to_thread(trigger_sent_at, self, request)
        await _turn_worker._publish_unified({
            "_type": "turn_start",
            "turn_id": turn_log_id,
            "trigger_message_id": trigger_message_id,
            # TASK-3163: when a queued message was sent; voice lets a reply
            # that began after it finish reading aloud.
            "trigger_sent_at": sent_at,
            # Canonical assistant row id (frontend-minted). Lets a non-originating
            # window key its assistant bubble on the SAME id the reload will carry,
            # so live→reload is a merge, not a duplicate.
            "assistant_message_id": assistant_message_id,
            "bot_id": bot_id,
            "user_id": user_id,
            # TASK-709: durable session id, so a receiving window can route this
            # event to the correct thread WITHOUT a follow-up DB fetch. Present
            # for agent-backend turns bound to an active/explicit thread; null
            # for continuous non-agent turns or on resolution failure — the
            # client's backward-compat path (adopt as before) still applies.
            "session_id": session_id or None,
            "lane": SIDE_LANE if side else MAIN_LANE,
            "parent_turn_id": parent_turn_id,
            "role": "user",
            "content": user_prompt,
            "author": author_presentations[
                (user_author.entity_type, user_author.entity_id)
            ],
            "assistant_author": author_presentations[
                (assistant_author.entity_type, assistant_author.entity_id)
            ],
            "attachments": turn_start_attachments,
            # TTS consumers (chat_tts_driver): when true, IGNORE raw text_delta
            # and synthesize the scrubbed `tts_delta` events instead. Markdown
            # is scrubbed at block boundaries (not per-token), so audio still
            # streams — just at paragraph granularity.
            "tts_scrubbed": tts_scrub,
            # TASK-2950: a bare /new replies with an app-authored status
            # receipt, not a bot reply, so speak-responses must not read it.
            "speak": not (
                bridge_reset_action == "reset_only"
                or (chat_reset is not None and chat_reset.follow_up is None)
            ),
            "ts": time.time(),
        })

        if isinstance(session_resumption, dict):
            from .session_resumption import event as resumption_event

            resumed = resumption_event(session_resumption, bot_id=bot_id,
                                       user_id=user_id, trigger_message_id=trigger_message_id)
            # turn_start has now supplied the canonical user anchor. Acceptance
            # committed earlier; never derive this from the requested/viewed id.
            await _turn_worker._publish_unified(resumed)
            yield f"data: {json.dumps({**resumed, 'object': 'chat.completion.session_resumed'})}\n\n"

        # ── Durable approval handling (TASK-292/306 race hardening) ──
        # The approval row + its surfacing MUST NOT depend on the SSE async
        # generator draining the chunk. A gated tool ends the turn and the
        # generator is torn down (client disconnect) before it dequeues the
        # already-delivered approval chunk — so the row never persisted and the
        # user saw nothing (a silent vacuum). We persist + publish from the
        # streaming WORKER THREAD (_intercept_tool_events), which runs to
        # completion regardless of client teardown. Idempotent: record_request
        # is keyed on tool_use_id and _approval_handled guards the async-gen
        # path from double-handling.

        # TASK-370: tool_use_ids of AskUserQuestion awaits already persisted +
        # surfaced by the streaming WORKER THREAD (_intercept_tool_events), which
        # runs to completion regardless of client/SSE teardown. Before this, a
        # deferred question was persisted INLINE in the async generator — which
        # can be torn down on turn-end before it drains the await chunk on a LONG
        # turn, silently dropping the question (turn ends end_reason="stop", no
        # chat_pending_questions row, bot believes it asked and never retries).
        # This is the exact durability fix approvals got in TASK-292/306.
        # _await_handled guards the async-gen path from double-handling.

        try:
            # Visual emote filtering belongs only to voice-optimized non-agent
            # bots. Unlike audio scrubbing, it changes the displayed text.
            # NEVER for agent backends (TASK-799): their asterisks are markdown
            # (**bold** / *italic*), not roleplay emotes — the filter mangled
            # them AND removed wire chars that _text_chars/text_offset had
            # already counted, shifting every later tool anchor forward so
            # bubbles split mid-sentence live ("Before Taurus," / "Integration"
            # stranding). Persisted content is unfiltered, so offsets only map
            # onto an unfiltered wire. TTS scrubbing (tts_scrubber → tts_delta
            # in the worker) is a separate path and stays on.
            emote_filter = (
                StreamingEmoteFilter()
                if getattr(llm_bawt.bot, "voice_optimized", False) and not is_agent_backend
                else None
            )
            agent_tool_call_index = 0  # agent backend tool call index

            from .chat_stream_buffer import content_buffer
            _content_buf, _drain_content_buf = content_buffer(response_id, created, model_alias)

            # Send service warnings (e.g. model fallback) before content
            if model_warnings:
                warning_data = {
                    "object": "service.warning",
                    "model": model_alias,
                    "warnings": model_warnings,
                }
                yield f"data: {json.dumps(warning_data)}\n\n"

            # In-process GPU inference is gone (local models run in the
            # standalone local_model_bridge, TASK-276/278), so every model
            # streams on the default thread pool — multiple bots run
            # concurrently and nothing is serialized on a single GPU thread.
            await asyncio.to_thread(terminal_scope.record_in_process_start)
            terminal_scope.launch_worker(
                loop, _turn_worker._stream_to_queue, execution=_turn_ctx.execution,
            )

            # Yield SSE chunks (with keepalive to prevent client timeout
            # during slow backends like vLLM first-inference)
            while True:
                try:
                    chunk = await asyncio.wait_for(chunk_queue.get(), timeout=15.0)
                except asyncio.TimeoutError:
                    # Send SSE comment as keepalive to prevent client/proxy timeout
                    yield ": keepalive\n\n"
                    continue

                # DEBUG-292: trace every dict chunk through the async generator
                if isinstance(chunk, dict) and chunk.get("event") == "approval_required":
                    log.info(
                        "DEBUG-292 async_gen: approval_required chunk DEQUEUED "
                        "bot=%s turn=%s req_id=%s",
                        bot_id, turn_log_id,
                        chunk.get("tool_use_id", "?"),
                    )

                if chunk is None:
                    # Release the held text tail before closing (TASK-367).
                    sse = _drain_content_buf(flush_all=True)
                    if sse:
                        yield sse
                    # Stream complete - flush any buffered content from emote filter
                    if emote_filter:
                        final_chunk = emote_filter.flush()
                        if final_chunk:
                            data = {
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_alias,
                                "choices": [{"index": 0, "delta": {"content": final_chunk}, "finish_reason": None}],
                            }
                            yield (f"data: {json.dumps(data)}\n\n")

                    # Emit animation event (avatar visible, normal completion only)
                    if animation_holder[0]:
                        anim_data = {"object": "service.animation", "animation": animation_holder[0]}
                        yield (f"data: {json.dumps(anim_data)}\n\n")

                    # Use upstream model name if available (e.g. "claude-opus-4-6[1m]")
                    final_model = _upstream_model[0] or model_alias

                    # Send final chunk
                    data = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": final_model,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    yield ("data: [DONE]\n\n")
                    break

                if isinstance(chunk, Exception):
                    # Upstream stream failed; close SSE cleanly so downstream clients
                    # don't see an incomplete chunked read protocol error.
                    log.error("Streaming backend failed: %s", chunk)
                    # Release the held text tail before the interruption notice
                    # so no buffered prose is lost on error (TASK-367).
                    sse = _drain_content_buf(flush_all=True)
                    if sse:
                        yield sse
                    warning_data = {
                        "object": "service.warning",
                        "model": model_alias,
                        "warnings": [
                            f"stream_interrupted: {client_error_text(chunk, 'Streaming backend failed', 'Stream interrupted')}"],
                    }
                    yield (f"data: {json.dumps(warning_data)}\n\n")

                    # Flush any buffered content from emote filter.
                    if emote_filter:
                        final_chunk = emote_filter.flush()
                        if final_chunk:
                            data = {
                                "id": response_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_alias,
                                "choices": [{"index": 0, "delta": {"content": final_chunk}, "finish_reason": None}],
                            }
                            yield (f"data: {json.dumps(data)}\n\n")

                    # Stream the same failure marker finalize persists; the UI
                    # drops the warning sidecar whenever partial text exists.
                    marker = turn_failure_suffix(
                        full_response_holder[0], safe_error_text(chunk, "Stream interrupted"),
                        _turn_ctx.model_failure)
                    data = {
                        "id": response_id, "object": "chat.completion.chunk",
                        "created": created, "model": model_alias,
                        "choices": [{"index": 0, "delta": {"content": marker}, "finish_reason": None}],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    data = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    yield ("data: [DONE]\n\n")
                    break

                # Past the None/Exception guards, a dict chunk is an event (tool
                # call, tool result, reasoning, terminal marker…) — NOT text.
                # Release the held text tail FIRST so buffered prose always
                # reaches the client before the event that follows it; this is
                # what anchors a tool card after its complete lead-in text
                # instead of mid-word (TASK-367). Guarded to dicts so a normal
                # str text chunk keeps accumulating in the boundary buffer below
                # instead of force-flushing every token.
                if isinstance(chunk, dict):
                    sse = _drain_content_buf(flush_all=True)
                    if sse:
                        yield sse

                # OpenAI-compatible delta.tool_calls streaming
                if isinstance(chunk, dict) and chunk.get("_type") == "tool_call_delta":
                    data = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": chunk["index"],
                                    "id": chunk["id"],
                                    "type": "function",
                                    "function": {
                                        "name": chunk["name"],
                                        "arguments": chunk["arguments"],
                                    },
                                }],
                            },
                            "finish_reason": None,
                        }],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    continue

                if isinstance(chunk, dict) and chunk.get("_type") == "tool_event":
                    # Already published directly from the background thread
                    # via _publish_tool_event_direct — just skip.
                    continue

                if isinstance(chunk, dict) and chunk.get("_type") == "turn_usage":
                    usage_chunk = {
                        "id": response_id,
                        "created": created,
                        **{key: value for key, value in chunk.items() if key != "_type"},
                    }
                    yield f"data: {json.dumps(usage_chunk)}\n\n"
                    continue

                # Model reasoning ("thinking") → OpenAI-compat reasoning lane.
                # Emitted as choices[].delta.reasoning_content so it lands in a
                # separate UI channel, never in delta.content / the saved
                # message. The chunk is a dict, so consume_stream_chunks already
                # kept it out of full_response_holder (TASK-301).
                if isinstance(chunk, dict) and chunk.get("_type") == "reasoning_delta":
                    data = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [{
                            "index": 0,
                            "delta": {"reasoning_content": chunk.get("delta", "")},
                            "finish_reason": None,
                        }],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    continue

                # Agent backend tool events (from the agent_bridge backend queue)
                if isinstance(chunk, dict) and chunk.get("event") == "tool_call":
                    tc_name = chunk.get("name", "unknown")
                    tc_args = chunk.get("arguments", {})
                    # Use the call_id injected by _intercept_tool_events so
                    # HTTP stream and SSE events share the same ID.
                    tc_id = chunk.get("_call_id") or f"call_{uuid.uuid4().hex[:8]}"
                    data = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [{
                            "index": 0,
                            "delta": {
                                "tool_calls": [{
                                    "index": agent_tool_call_index,
                                    "id": tc_id,
                                    "type": "function",
                                    "function": {
                                        "name": tc_name,
                                        "arguments": json.dumps(tc_args, ensure_ascii=False) if isinstance(tc_args, dict) else str(tc_args),
                                    },
                                    # Authoritative char offset (chars of assistant
                                    # text before this tool), stamped by
                                    # _intercept_tool_events from the SAME _text_chars
                                    # counter persisted to tool_calls_json. Lets the
                                    # client anchor the tool at the byte-identical
                                    # position it will land on refresh, instead of its
                                    # own drifting local count (TASK-367). Non-standard
                                    # field — other OpenAI consumers ignore it.
                                    "text_offset": chunk.get("_text_offset"),
                                }],
                            },
                            "finish_reason": None,
                        }],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    agent_tool_call_index += 1
                    # Tool events already published from background thread
                    continue

                if isinstance(chunk, dict) and chunk.get("event") == "metadata":
                    if chunk.get("upstream_model"):
                        _upstream_model[0] = chunk["upstream_model"]
                    continue

                if isinstance(chunk, dict) and chunk.get("event") == "tool_result":
                    if agent_tool_call_index > 0:
                        data = {
                            "id": response_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": model_alias,
                            "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                        }
                        yield (f"data: {json.dumps(data)}\n\n")
                        agent_tool_call_index = 0
                    continue

                if isinstance(chunk, dict) and chunk.get("event") == "await_tool_result":
                    # TASK-269/370 — deferred AskUserQuestion from the agent
                    # bridge. Durable persistence (chat_pending_questions),
                    # question_id_holder, and the unified tool_await_result event
                    # are now owned ENTIRELY by the streaming worker thread
                    # (_persist_publish_await), which runs to completion
                    # regardless of client/SSE teardown — the fix for a question
                    # emitted at the tail of a LONG turn being dropped when this
                    # async generator is torn down before draining the chunk
                    # (TASK-370). By the time this branch runs the worker has
                    # already persisted the row, set question_id_holder, and
                    # published the cross-tab event. This branch is now a pure
                    # sidecar: emit the originating client's OpenAI-compat SSE
                    # chunk so the live (still-connected) tab renders the question
                    # inline without waiting for a reload. (Mirrors the
                    # approval_required async-gen branch, likewise a dedup skip
                    # after _persist_publish_approval.)
                    tool_use_id = chunk.get("tool_use_id") or ""
                    tool_args = chunk.get("arguments") or {}
                    await_payload = {
                        "object": "tool.await_result",
                        "tool_use_id": tool_use_id,
                        "tool_name": chunk.get("tool_name", ""),
                        "arguments": tool_args,
                        "session_key": chunk.get("session_key", ""),
                        "provider": chunk.get("provider", ""),
                        "live_deadline": chunk.get("live_deadline"),
                        "trigger_message_id": chunk.get("trigger_message_id"),
                        "bot_id": bot_id,
                        "turn_id": turn_log_id,
                    }
                    yield (f"data: {json.dumps(await_payload)}\n\n")
                    continue

                if isinstance(chunk, dict) and chunk.get("event") == "approval_required":
                    # TASK-292/306 — approval persistence + surfacing is owned
                    # ENTIRELY by the streaming worker thread
                    # (_persist_publish_approval). That path is the single source
                    # of truth: it commit-confirms the durable row (bounded retry),
                    # fails closed + informed on a confirmed write failure, and
                    # publishes the live event — all from a thread that runs to
                    # completion regardless of client/SSE teardown. By the time an
                    # approval_required chunk reaches this async generator the
                    # worker has already handled it, so this branch is a pure
                    # dedup skip. (Previously this branch carried a second, full
                    # copy of the persist/retry/emit logic — deleted: duplicated
                    # persistence is exactly the failure mode TASK-306 set out to
                    # remove.)
                    req_id = chunk.get("tool_use_id") or ""
                    if not req_id or req_id in _approval_handled:
                        continue
                    # Reaching here means the chunk bypassed _intercept_tool_events
                    # (a wiring bug) — the worker is wired unconditionally for every
                    # backend, so this should never happen. Log loudly rather than
                    # silently re-implementing persistence a second time.
                    log.error(
                        "approval_required reached async-gen UNHANDLED id=%s — "
                        "worker thread never persisted it; check "
                        "_intercept_tool_events wiring",
                        req_id,
                    )
                    continue

                if isinstance(chunk, dict) and chunk.get("event") == "tool_preapproved":
                    # TASK-305 — a previously approval-gated tool was re-attempted
                    # on this continuation turn and consumed a live one-shot grant.
                    # Publish to the unified stream so the tab(s) showing this turn
                    # mark that exact tool card as pre-approved (gold/lock). No HTTP
                    # yield needed: it's a live activity-card flag, and every chat
                    # tab is on the unified stream.
                    _preapproved_tuid = chunk.get("tool_use_id", "")
                    await _turn_worker._publish_unified({
                        "_type": "tool_preapproved",
                        "turn_id": turn_log_id,
                        "trigger_message_id": trigger_message_id,
                        "bot_id": bot_id,
                        "user_id": user_id,
                        "tool_use_id": _preapproved_tuid,
                        "tool_name": chunk.get("tool_name", ""),
                        "policy_id": chunk.get("policy_id"),
                        "severity": chunk.get("severity", "medium"),
                        "provider": chunk.get("provider", ""),
                        "ts": time.time(),
                    })
                    # Persist the preapproved flag on the tool_call_record so the
                    # gold badge survives a page reload (TASK-305 persistence).
                    if _preapproved_tuid and self._turn_log_store:
                        try:
                            self._turn_log_store.set_preapproved(_preapproved_tuid)
                        except Exception:
                            pass  # best-effort; live event is the primary surface
                    continue

                if isinstance(chunk, dict) and chunk.get("_type") == "tool_calls_finish":
                    data = {
                        "id": response_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": model_alias,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}],
                    }
                    yield (f"data: {json.dumps(data)}\n\n")
                    continue

                # Apply emote filter for voice_optimized bots
                if emote_filter:
                    chunk = emote_filter.process(chunk)
                    if not chunk:
                        # Chunk was filtered out or buffered
                        continue

                # Agent-backend text: hold the forming tail, release only at a
                # clean boundary (TASK-367). Every dict/terminal handler above
                # already flushed the buffer, so text→tool order is preserved.
                if is_agent_backend:
                    _content_buf.append(chunk)
                    sse = _drain_content_buf(flush_all=False)
                    if sse:
                        yield sse
                    continue

                # Normal chunk
                data = {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model_alias,
                    "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}],
                }
                yield (f"data: {json.dumps(data)}\n\n")
        finally:
            # Generation lifecycle (done_event / _end_generation) is now
            # signalled from the worker thread's finally block so that it
            # fires only after _finalize_turn completes.  The worker runs
            # independently of this async generator, so a client disconnect
            # (GeneratorExit here) does not interrupt persistence.
            pass
