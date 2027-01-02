"""TASK-622: the per-turn streaming worker thread.

``TurnStreamWorker`` selects the blocking stream, consumes/forwards events,
and finalizes the turn. Native chat-tool iteration is composed through
:class:`NativeToolStream`; agent dispatch stays request-local here. The shared
:class:`TurnStreamContext` carries per-turn state and the sibling publish helpers
are inherited from :class:`TurnStreamPublishMixin`.
"""
from __future__ import annotations

import time
from functools import partial

from ..avatar.moves import played_in_turn
from ..calls.handover import with_handover_note
from ..delivery.reply_channel import append_request_reply_channel_note
from ..delivery.reply_ending import tell_what_was_added, with_reply_ending, written_for
from ..delivery.user_batch import with_others
from agent_bridge.stage_clock import StageClock
from ..agent_backends.local_answer_mode import names_workspace_input
from ..assigned_cards_notice import apply_assigned_cards
from ..model_switch_notice import apply_model_switch_notice
from .reply_stream.chat_reply_stream import apply_request, chat_reply_stream
from .chat_turn_files import chat_file_note
from .calls.head_start import head_starts
from .turn_attachments import agent_attachments
from .chat_stream_worker import consume_stream_chunks, put_queue_item_threadsafe
from .http_errors import client_error_text
from .logging import get_service_logger
from .model_failure import explain as explain_model_failure
from .pending_tool_calls import PendingToolCallCorrelator
from .steer_persistence import save_batch_others
from .system_prompt_pin import SessionPinConfirmer, apply_session_pin, pin_backend_kwargs
from .tool_event_interceptor import ToolEventInterceptor
from .tool_execution_stamps import ToolExecutionStamps
from .turn_lifecycle import log_prompt
from .turn_stream_context import TurnStreamContext
from .turn_stream_finalize import TurnStreamFinalizer
from .turn_stream_publish import TurnStreamPublishMixin
from .turn_usage import TurnUsageCoordinator
from ..tools.cut_off_note import with_cut_off_note
from ..working_memory.turn import WorkingMemoryTurn
from ..statuses import TURN_STOPPED

log = get_service_logger(__name__)


class TurnStreamWorker(TurnStreamPublishMixin):
    """Owns the worker-thread streaming + finalize for one chat turn."""

    def __init__(self, ctx: TurnStreamContext) -> None:
        self.ctx = ctx

    def _ready_reply(self) -> str | None:
        """BawtHub's own reply to what the person typed, unless this turn also resets the chat or carries files."""
        from .first_run import ready_reply

        ctx = self.ctx
        if (ctx.request.voice_input or getattr(ctx.request, "_internal_batch_others", None)
                or ctx.attachments_to_persist or ctx.user_attachments or ctx.private_files
                or ctx.chat_reset is not None or ctx.auto_new is not None or ctx.bridge_reset_action
                or ctx.bridge_prompt is not None or getattr(ctx.user_author, "entity_type", None) != "user"):
            return None
        return ready_reply(ctx.svc.config, ctx.bot_id, ctx.user_id, ctx.user_prompt,
                           session_id=ctx.terminal_history_session_id)

    def _stream_to_queue(self):
        from ..clients.direct_usage import direct_turn_usage_scope

        with direct_turn_usage_scope():
            return self._stream_to_queue_with_context()

    def _stream_to_queue_with_context(self):
        """Run streaming in a thread and push chunks to the async queue."""
        ctx = self.ctx
        svc = ctx.svc
        progress = ctx.progress
        from .tool_changed_files import ToolChangedFilesCoordinator
        attachments_to_persist = ctx.attachments_to_persist
        bot_id = ctx.bot_id
        cancel_event = ctx.cancel_event
        inject_seed_messages = ctx.inject_seed_messages
        is_agent_backend = ctx.is_agent_backend
        llm_bawt = ctx.llm_bawt
        media_store = ctx.media_store
        request = ctx.request
        task_turn_capability = ctx.task_turn_capability
        trigger_message_id = ctx.trigger_message_id
        turn_log_id = ctx.turn_log_id
        user_attachments = ctx.user_attachments
        user_id = ctx.user_id
        user_prompt = ctx.user_prompt

        def _turn_was_aborted() -> bool:
            try:
                current_turn = svc._turn_log_store.get_turn(turn_log_id)
                return current_turn is not None and current_turn.status in TURN_STOPPED | {"cancelling"}
            except Exception:
                return False

        # Stable correlator for in-flight agent tool calls. Claude's
        # tool_use_id is authoritative; name/LIFO fallback covers providers
        # that do not expose one.
        _oc_tool_calls = PendingToolCallCorrelator()
        try:
            begin_usage = getattr(llm_bawt.client, "begin_turn_usage", None)
            if not is_agent_backend and callable(begin_usage):
                begin_usage()
            terminal_follower = ctx.terminal_follower
            terminal_follower.check()
            # Check if already cancelled before starting
            if cancel_event.is_set():
                progress.cancelled = True
                return

            if not ctx.terminal_history_session_id:
                raise ValueError("the worker requires its bound history session")
            apply_request(llm_bawt, request)
            # TASK-3394: a reset's successor pins writes; reads stay continuous.
            llm_bawt._session_override_seeds = ctx.chat_reset is not None

            # TASK-214: animations now arrive on the request payload from
            # bawthub (Prisma is the source of truth). llm-bawt no longer
            # owns the catalog. Caller pre-filters to enabled rows.
            #
            # TASK-215: animation selection no longer happens via an
            # injected tool call. The main LLM prompt is left untouched
            # (no "you MUST call trigger_animation" hack). Instead, we
            # run a local embedding classifier on the assistant's
            # response text *after* it finishes streaming — see the hook
            # below, before the sentinel is enqueued. The classifier
            # only runs when an avatar is actually visible so we don't
            # waste CPU on a response no one can see animated.
            # TASK-533: typed replies animate too — a visible avatar and a
            # catalog are enough; TTS mode only changes how the reply sounds.
            _animations: list = list(request.animations or [])
            _avatar_visible: bool = llm_bawt._avatar_visible
            _run_classifier = bool(_avatar_visible and _animations)
            log.debug(
                "🎬 tts_mode=%s (req=%s bot=%s) avatar_visible=%s %d animations classifier=%s",
                llm_bawt._tts_mode, request.tts_mode, llm_bawt.bot.tts_mode,
                _avatar_visible, len(_animations), _run_classifier,
            )

            prep = StageClock()
            # Use llm_bawt.prepare_messages_for_query to get full context
            # (history from DB + memory + system prompt).
            #
            # TASK-225: ``attachments`` is the tiny ``{asset_id, kind}``
            # JSONB payload persisted on the user-message row.  Bytes
            # for the LLM live on ``user_attachments`` (separate
            # argument) and never touch the DB.
            agent_context_suffix = None
            bridge_attachments = agent_attachments(
                llm_bawt.client, images=user_attachments,
                private_files=ctx.private_files,
                refs=attachments_to_persist, media_store=media_store, log=log,
            ) if is_agent_backend else []
            # Durable inter-bot delivery: tell the recipient whether its final
            # response reaches the sender. Instruction text, so it rides the
            # same outbound-only suffix and never reaches history or the
            # timeline. A reset follow-up keeps it: bridge_messages swaps only
            # the command span of this outbound message.
            if is_agent_backend:
                agent_context_suffix = append_request_reply_channel_note(
                    ctx.svc, request, agent_context_suffix,
                )
            agent_context_suffix = with_handover_note(
                getattr(request, "call_handover", None), ctx.bot_id, agent_context_suffix)
            # TASK-1281: this turn's working-memory section (set fresh; None
            # unless the policy allows the bot) and a scheduler turn's note.
            working_memory = WorkingMemoryTurn.begin(ctx)
            agent_context_suffix = working_memory.extend_suffix(agent_context_suffix)

            prep.mark("working_memory")
            terminal_follower.check()
            if not is_agent_backend:
                from ..core.base import warm_mcp_catalog

                # TASK-2839: tool_search lists these names in the tool list
                # the prompt and the tool loop are about to build.
                warm_mcp_catalog(llm_bawt, ctx.mcp_turn_capability)
                file_note = chat_file_note(
                    llm_bawt, refs=attachments_to_persist, images=user_attachments,
                    unavailable=ctx.private_files, media_store=media_store)
                agent_context_suffix = "\n\n".join(filter(None, [file_note, agent_context_suffix])) or None
            messages = llm_bawt.prepare_messages_for_query(
                user_prompt,
                user_attachments=user_attachments or None,
                message_id=trigger_message_id,
                attachments=attachments_to_persist or None,
                context_suffix=agent_context_suffix,
                context_prefix=ctx.content_note,
                author=ctx.user_author,
                history_write_session_id=ctx.terminal_history_session_id,
            )
            # Only a message that is in the chat is told to the bot with this turn.
            messages = with_others(messages, save_batch_others(ctx), bot_id)
            prep.mark("messages")
            outbound_task = (
                ctx.bridge_prompt if ctx.bridge_prompt is not None else
                ctx.chat_reset.follow_up if ctx.chat_reset is not None else None
            )
            if outbound_task is not None:
                from .session_lifecycle.execution import NewSessionExecution

                messages = NewSessionExecution.bridge_messages(
                    messages, outbound_task, user_prompt,
                )

            # TASK-1318: send (and log) the session's pinned system prompt.
            system_prompt_pin = None
            whole, ending = written_for(svc, request)
            ctx.progress.ready_reply, ctx.progress.ready_as_bot = whole or self._ready_reply(), bool(whole)
            # With a ready reply no model reads these, so its next turn still has to get them.
            told = is_agent_backend and ctx.progress.ready_reply is None
            if told:
                messages, system_prompt_pin = apply_session_pin(
                    ctx, llm_bawt.client, messages, turn_id=turn_log_id,
                    sections=working_memory.sections,
                    working_memory_text=working_memory.render.text if working_memory.render else None,
                )
                prep.mark("pin")
                # TASK-1281: floor + notice, committed before the command publishes.
                messages = working_memory.after_pin(messages, system_prompt_pin)
                # TASK-1956: a kept pin may name the model from before a switch.
                messages = apply_model_switch_notice(ctx, llm_bawt.client, messages, system_prompt_pin)
                # TASK-2836: what a quota-fallback follow-up did while the primary was out.
                from .quota_fallback_digest import apply_fallback_digests

                messages = apply_fallback_digests(ctx, llm_bawt.bot, messages)
                # TASK-4904: what an ended side chat said that main lacks.
                from .session_lifecycle.side_chat_carry import apply_ended_sides

                messages = apply_ended_sides(ctx, llm_bawt, messages)
                messages = tell_what_was_added(ctx, messages)
                prep.mark("notices")
                # TASK-2432: the bot's open cards, on every eligible turn.
                from .first_run import ready_reply

                messages = apply_assigned_cards(ctx, messages, system_prompt_pin,
                                                own_reply=partial(ready_reply, svc.config, bot_id, user_id))
                prep.mark("cards")

            from .scheduled_run_notice import ScheduledRunNotices

            scheduled_notices = ScheduledRunNotices.prepare(
                svc._turn_log_store.engine if told else None,
                bot_id=bot_id, user_id=user_id,
                session_id=(ctx.thread_binding or {}).get("thread_session_id"),
                turn_id=turn_log_id, service=svc, request=request, user_prompt=user_prompt,
            )
            messages = scheduled_notices.apply(messages)
            if told:
                from ..calls.live_voice import add_call_lines

                messages = add_call_lines(
                    messages, svc._turn_log_store.engine, bot_id=bot_id,
                    session_id=(ctx.thread_binding or {}).get("thread_session_id"), user_prompt=user_prompt)

            if request.voice_input and request.own_narrator:
                from ..calls.live_voice import with_narrator_checkpoint

                messages = with_narrator_checkpoint(messages, request, bot_id=bot_id)

            prep.mark("scheduled_and_call_lines")

            # TASK-215: the "AVATAR ANIMATION: You MUST call trigger_animation"
            # prompt-injection hack has been removed. Animation selection
            # now runs as a post-hoc embedding classifier (see hook after
            # consume_stream_chunks below) — the main LLM call no longer
            # has to manage a tool call on every turn.

            # Backfill prepared messages into the turn log.
            # TASK-501: when the app injected a session seed for this turn,
            # splice it into the logged prompt so the turn log reflects what
            # the harness session actually received: [system, ...seed
            # history..., user]. Additive — nothing dropped. The seed dicts
            # and Message objects both serialize via _message_to_dict.
            _logged_messages = messages
            if inject_seed_messages:
                _system = [m for m in messages if getattr(m, "role", None) == "system"]
                _rest = [m for m in messages if getattr(m, "role", None) != "system"]
                _logged_messages = [*_system, *inject_seed_messages, *_rest]
            log_prompt(svc, turn_log_id, _logged_messages, terminal_follower)
            prep.mark("prompt_logged")
            if is_agent_backend:
                log.info("Turn prepared, ms from worker start: %s", prep)

            # Log what we're sending to the LLM (verbose mode)
            log.llm_context(messages)

            # Track when first token arrives
            progress.started_at = time.time()

            if cancel_event.is_set():
                progress.cancelled = True
                return
            terminal_follower.check()

            if ctx.chat_reset is not None and ctx.chat_reset.follow_up is None:
                # Bare chat commands are app-authored; the normal stream worker
                # still persists their canonical user/assistant/turn rows.
                stream_iter = iter((ctx.chat_reset.confirmation,))
            elif ctx.progress.ready_reply is not None:
                stream_iter = iter((ctx.progress.ready_reply,))
            elif not is_agent_backend:
                # TASK-5203: a call may have asked the model this already.
                stream_iter = chat_reply_stream(
                    ctx, messages,
                    ask=head_starts.asker(bot_id, user_id, request.head_start_id, cancel_event))
            else:
                # Resolve per-bot generation parameters
                gen_kwargs = llm_bawt._get_generation_kwargs()
                # Pass adapter stop sequences even without tools
                adapter = getattr(llm_bawt, 'adapter', None)
                adapter_stops = adapter.get_stop_sequences() if adapter else []
                extra_kwargs = {"turn_execution": ctx.execution, "ordered_steer_events": True}
                # Use the operator's text, not filenames from injected notes or history.
                extra_kwargs["local_answer_only"] = (
                    outbound_task is None and not bridge_attachments
                    and getattr(ctx.user_author, "entity_type", None) == "user"
                    and not names_workspace_input(user_prompt)
                )
                if bridge_attachments:
                    extra_kwargs["attachments"] = bridge_attachments
                if trigger_message_id:
                    # Forward the frontend user-message UUID to the bridge
                    # so every emitted tool event carries it (frontend
                    # buckets tool activity by trigger_message_id).
                    extra_kwargs["trigger_message_id"] = trigger_message_id
                if inject_seed_messages is not None:
                    # [] is an explicit clean reset, distinct from an absent seed.
                    extra_kwargs["inject_messages"] = inject_seed_messages
                if ctx.thread_binding:
                    # TASK-252: request-local explicit-thread binding — rides
                    # the kwarg channel so it can never leak between turns.
                    extra_kwargs["thread_binding"] = ctx.thread_binding
                if ctx.bridge_reset_action:
                    extra_kwargs["bridge_reset_action"] = ctx.bridge_reset_action
                extra_kwargs.update(pin_backend_kwargs(ctx, system_prompt_pin, agent=True))
                if task_turn_capability:
                    # TASK-701: opaque current-turn authority. The client/backend
                    # forwards this request-locally; it is never model-visible.
                    extra_kwargs["task_turn_capability"] = task_turn_capability
                if request.voice_input:
                    extra_kwargs["spoken_in_call"] = True
                if request.inter_bot_bridge_request_id:
                    # Validated server-owned continuation identity. Dropping it
                    # creates a random bridge request that cannot consume the
                    # exact approval grant bound to this continuation.
                    extra_kwargs["bridge_request_id"] = request.inter_bot_bridge_request_id
                if request.inter_bot_timeout_seconds:
                    extra_kwargs["inactivity_timeout_s"] = request.inter_bot_timeout_seconds
                stream_iter = llm_bawt.client.stream_raw(
                    messages, stop=adapter_stops or None, **gen_kwargs, **extra_kwargs
                )
            if ending:
                stream_iter = with_reply_ending(
                    stream_iter, ending, lambda: progress.cancelled or cancel_event.is_set())
            stream_iter = with_cut_off_note(stream_iter)

            # Wrap stream to publish tool events directly to Redis
            # from this thread (survives SSE generator cancellation).
            _exec_stamps = ToolExecutionStamps(_oc_tool_calls, self._publish_event_direct, {
                "turn_id": turn_log_id, "trigger_message_id": trigger_message_id,
                "bot_id": bot_id, "user_id": user_id,
            })

            _pin_confirmer = SessionPinConfirmer(ctx, system_prompt_pin, turn_id=turn_log_id)

            _interceptor = ToolEventInterceptor(
                ctx,
                svc=svc,
                publish_event_direct=self._publish_event_direct,
                persist_publish_approval=self._persist_publish_approval,
                persist_publish_await=self._persist_publish_await,
                changed_files=ToolChangedFilesCoordinator(svc._turn_log_store.engine),
                turn_usage=TurnUsageCoordinator(ctx.terminal_follower),
                pin_confirmer=_pin_confirmer,
                scheduled_notices=scheduled_notices,
                tool_calls=_oc_tool_calls,
                exec_stamps=_exec_stamps,
            )

            # Stream chunks to queue
            stopped = consume_stream_chunks(
                _interceptor.run(stream_iter),
                cancel_event=cancel_event,
                loop=ctx.loop,
                chunk_queue=ctx.chunk_queue,
                progress=progress,
                stop_on_cancel=not is_agent_backend,
            )
            if stopped:
                # Only ever set: the stream itself may have said it was cancelled.
                progress.cancelled = True
                log.info("Generation cancelled - newer request received")

            # TASK-215: post-hoc embedding classifier. Runs only when
            # tts_mode is on, the avatar is actually visible, and we
            # have a non-empty response. Misses (no match above the
            # similarity threshold) leave progress.animation as None —
            # the frontend then stays on its idle animation rather than
            # forcing an awkward fallback gesture. A move the bot already
            # played itself this turn isn't followed by a second one (TASK-4985).
            if (_run_classifier and progress.text and not progress.animation
                    and not played_in_turn(progress.tool_calls)):
                try:
                    from .animation_classifier import classify_animation
                    picked = classify_animation(progress.text, _animations)
                    if picked:
                        progress.animation = picked
                except Exception as cls_err:
                    log.debug("animation classifier failed: %s", cls_err)

            progress.finished_at = time.time()

        except Exception as e:
            execution = ctx.execution
            if execution is not None and execution.detach_requested():
                # TASK-1286: process shutdown detached this worker. The bridge
                # run is still going and the next process reattaches to it, so
                # write no error and queue nothing; the finalizer skips terminals.
                execution.mark_detached_exit()
                log.info("Turn %s detached for shutdown (%s); left open for reattach",
                         turn_log_id, type(e).__name__)
                return
            externally_aborted = _turn_was_aborted()
            if not externally_aborted:
                # Before the stream sees the error: both show the same message.
                # Also when a newer message replaced this turn: its error is saved.
                progress.model_failure = explain_model_failure(
                    ctx.llm_bawt, str(e), tool_running=_oc_tool_calls.running,
                    compacting=progress.compacting)
            if externally_aborted:
                progress.cancelled = True
            elif not cancel_event.is_set():
                put_queue_item_threadsafe(ctx.loop, ctx.chunk_queue, e)
            if not externally_aborted:
                # Feeds the persisted failure marker; driver text stays in the log.
                error_text = client_error_text(e, f"Turn {turn_log_id} stream failed", "Stream interrupted")
                if is_agent_backend:
                    # TASK-1385: never claim the run ended while the bridge
                    # keeps running it; stop it first and record the ack.
                    from .turn_abort import abort_bridge_run_before_app_error

                    bridge_state = abort_bridge_run_before_app_error(
                        svc, turn_log_id, execution, ctx.loop, error=e)
                    error_text = f"{error_text} [bridge abort: {bridge_state}]"
                # The finalizer freezes this failure into the turn's ending.
                progress.terminal_error_text = error_text
                # TASK-2836: keep the bridge's structured code as evidence.
                code = getattr(e, "error_code", None)
                if isinstance(code, str) and code:
                    progress.terminal_error_code = code
                    try:
                        svc._turn_log_store.set_error_code(turn_log_id, code)
                    except Exception:
                        log.warning("error_code record failed for %s", turn_log_id)
        finally:
            if not is_agent_backend and "stream_iter" in locals():
                try:
                    close = getattr(stream_iter, "close", None)
                    if close is not None:
                        close()
                except Exception:
                    log.warning("Native stream close failed for %s", turn_log_id)
            prepared_messages = (
                _logged_messages
                if "_logged_messages" in locals()
                else (messages if "messages" in locals() else [])
            )
            TurnStreamFinalizer(
                ctx,
                enrich_attachment_refs=self._enrich_attachment_refs,
            ).finalize(prepared_messages=prepared_messages)
