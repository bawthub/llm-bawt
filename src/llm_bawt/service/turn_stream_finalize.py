"""Terminal lifecycle coordinator for one streaming chat turn."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from agent_bridge.house_move import moved_into_house

from .chat_stream_worker import put_queue_item_threadsafe
from .logging import get_service_logger
from .model_failure import ModelFailure, without_bridge_detail
from .turn_stream_context import EMPTY_RESPONSE_ERROR, TurnStreamContext
from ..working_memory.session_state import bump_after_finalize
from .session_lifecycle.auto_new import stamp_auto_new

log = get_service_logger(__name__)


def turn_failure_suffix(partial: str, error_text: str | None, failure: ModelFailure | None = None) -> str:
    """Visible failure marker appended to a failed turn's partial reply.

    Single source for both surfaces: the live HTTP stream emits this suffix as a
    final content delta, and finalize persists ``partial.rstrip() + suffix`` —
    so the live bubble and the reloaded history row carry the same marker.
    ``failure`` is the plain message when the model itself is the cause.
    """
    has_partial = bool((partial or "").strip())
    if failure is not None:
        done = "\n\n_Anything already done stays done._" if has_partial else ""
        return f"{chr(10) * 2 if has_partial else ''}{failure.line}{done}"
    note = without_bridge_detail(error_text) or "upstream backend error"
    marker = (
        f"⚠️ **Turn failed** — {note}\n\n"
        "_This response ended with an error. Work already performed "
        "is not rolled back; a transport failure does not confirm "
        "the worker stopped. Check active work before retrying._"
    )
    return f"\n\n{marker}" if has_partial else marker


class TurnStreamFinalizer:
    """Persist and publish the terminal state for a streaming turn."""

    def __init__(
        self,
        ctx: TurnStreamContext,
        *,
        publish_event_direct: Callable[[dict[str, Any]], Any],
        enrich_attachment_refs: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    ) -> None:
        self.ctx = ctx
        self._publish_event_direct = publish_event_direct
        self._enrich_attachment_refs = enrich_attachment_refs

    def _turn_was_aborted(self) -> bool:
        try:
            current_turn = self.ctx.svc._turn_log_store.get_turn(self.ctx.turn_log_id)
            return current_turn is not None and current_turn.status in ("aborted", "cancelling")
        except Exception:
            return False

    def _turn_has_upstream_error(self) -> tuple[bool, str | None]:
        """TASK-714: was the turn already marked ``status="error"`` by an
        upstream-error signal from the bridge (agent path) or the finalize
        exception handler below (chat path)?

        The agent stream worker's error handler in
        ``turn_stream_worker.py`` already writes ``status="error"`` on
        the turn log BEFORE this finalize runs. Without this check, the
        subsequent ``_finalize_turn`` + ``turn_complete`` emit at line 253
        would clobber that honest error back to ``status="completed"`` /
        ``end_reason="stop"`` if any partial visible text was accumulated —
        the exact spec bug.

        Returns ``(had_error, error_text or None)`` so the classifier can also
        surface a stable ``end_reason`` and forward the error text on the wire.
        """
        try:
            current_turn = self.ctx.svc._turn_log_store.get_turn(self.ctx.turn_log_id)
            if current_turn is not None and current_turn.status == "error":
                return True, getattr(current_turn, "error_text", None)
        except Exception:
            pass
        return False, None

    def _usage_so_far(self) -> dict | None:
        ctx = self.ctx
        try:
            usage = ctx.svc._resolve_turn_token_usage(ctx.llm_bawt, ctx.token_usage_holder[0])
        except Exception:
            usage = ctx.token_usage_holder[0] if isinstance(ctx.token_usage_holder[0], dict) else None
        # TASK-3394: a chat client's usage never passes the agent usage event,
        # so the fresh-session action is stamped here for both bot types.
        return stamp_auto_new(usage, getattr(ctx, "auto_new", None))

    def finalize(self, *, prepared_messages: list[Any]) -> None:
        """No logger, publisher or persistence failure may strand the HTTP stream."""
        ctx = self.ctx
        try:
            execution = getattr(ctx, "execution", None)
            if execution is not None and execution.detached_exit:
                # TASK-1286 detached mode: no status, response, ended_at or
                # turn_complete. The turn row stays open for the process that
                # reattaches to the still-running bridge run.
                log.info("Turn %s detached; skipping terminal persistence", ctx.turn_log_id)
            else:
                self._finalize(prepared_messages=prepared_messages)
                if ctx.is_agent_backend and getattr(getattr(ctx, "request", None),
                                                    "inter_bot_delivery_id", None):
                    # TASK-2836: a completed follow-up leaves its digest for the primary.
                    from .quota_fallback_digest import record_after_followup

                    record_after_followup(ctx)
                if ctx.is_agent_backend and getattr(ctx, "terminal_error_code", None):
                    # TASK-2836 path C: after the terminal is durable, never on Stop.
                    from .quota_fallback import enqueue_after_failed_turn

                    enqueue_after_failed_turn(
                        ctx, cancelled=bool(ctx.cancelled_holder[0] or self._turn_was_aborted()))
        finally:
            try:
                put_queue_item_threadsafe(ctx.loop, ctx.chunk_queue, None)
            finally:
                from .turn_execution import turn_executions
                turn_executions.remove(ctx.turn_log_id)
                if ctx.is_agent_backend:
                    ctx.done_event.set()
                else:
                    ctx.svc._end_generation(ctx.cancel_event, ctx.done_event, ctx.bot_id)

    def _finalize(self, *, prepared_messages: list[Any]) -> None:
        """Finalize persistence and publish the authoritative terminal outcome."""
        ctx = self.ctx
        if getattr(ctx, "terminal_follower", None) is not None:
            self._finalize_protocol(prepared_messages=prepared_messages)
            return
        svc = ctx.svc
        end_time = ctx.timing_holder[1] or time.time()
        start_time = ctx.timing_holder[0] or end_time
        elapsed_ms = (end_time - start_time) * 1000
        externally_aborted = ctx.cancelled_holder[0] or self._turn_was_aborted()
        if externally_aborted:
            ctx.cancelled_holder[0] = True

        # TASK-714: honor a prior upstream-error status BEFORE persistence so
        # we don't clobber it back to "completed" via _finalize_turn. Ordering:
        # aborted > upstream_error > (success/timeout branches below).
        upstream_error, upstream_error_text = (False, None)
        if not externally_aborted:
            upstream_error, upstream_error_text = self._turn_has_upstream_error()
        speech_failure_suffix = ""
        empty_response = bool(
            getattr(ctx, "empty_response", False)
            and not externally_aborted and not upstream_error
            and not ctx.full_response_holder[0]
        )

        # A live answer continues this very turn; only an unanswered question
        # should mark the terminal as a deferred question.
        if ctx.question_id_holder[0]:
            row = svc._pending_question_store.get(ctx.question_id_holder[0])
            # Timeout clears live_deadline before any later continuation answer.
            # Only a live result clears the question terminal marker.
            if row is not None and row.live_deadline and row.status in ("answered", "skipped"):
                ctx.question_id_holder[0] = None

        # Wrap finalization so the sentinel, turn_complete event, and generation
        # cleanup still fire when a finalization step raises. _update_turn_log
        # swallows its own errors; this covers _finalize_turn and the rest.
        try:
            if externally_aborted:
                # /v1/chat/abort owns this terminal state. Keep any partial reply
                # as a truncated assistant message without flipping the turn to ok.
                if ctx.full_response_holder[0]:
                    svc._finalize_turn(
                        llm_bawt=ctx.llm_bawt,
                        turn_id=ctx.turn_log_id,
                        response_text=ctx.full_response_holder[0],
                        tool_context=ctx.tool_context_holder[0],
                        tool_call_details=ctx.tool_call_details_holder,
                        prepared_messages=prepared_messages,
                        user_prompt=ctx.user_prompt,
                        model=ctx.model_alias,
                        bot_id=ctx.bot_id,
                        user_id=ctx.user_id,
                        elapsed_ms=elapsed_ms,
                        stream=True,
                        animation=ctx.animation_holder[0],
                        token_usage=self._usage_so_far(),
                        attachments=ctx.agent_attachments_holder or None,
                        reasoning=ctx.reasoning_holder[0] or None,
                        status="aborted",
                        end_reason="aborted",
                        assistant_message_id=ctx.assistant_message_id,
                    )
                else:
                    svc._update_turn_log(
                        turn_id=ctx.turn_log_id,
                        latency_ms=elapsed_ms,
                        tool_calls=ctx.tool_call_details_holder or None,
                        status="aborted",
                        end_reason="aborted",
                    )
            elif upstream_error:
                # TASK-714: an upstream error was already recorded on this turn
                # (bridge ERROR handler, or the finalize-exception handler below
                # on a prior partial). The honest terminal is "error".
                #
                # TASK-790: a failed turn must never end SILENT. Previously this
                # branch only updated the turn log — no assistant row was
                # persisted, so on reload the reply vanished entirely (user
                # message with no answer, no error, no retry hint — the exact
                # "silent death" a bot hit on 2026-08-19). Now: append a visible
                # failure marker to any partial text and commit it to history as
                # the assistant message via _finalize_turn (same mechanism the
                # abort path uses to preserve partials), keeping status="error"
                # / end_reason="upstream_error". The mutated
                # full_response_holder also feeds the turn_complete wire's
                # response_text below, so live clients render the same marker
                # without a history refetch.
                _partial = ctx.full_response_holder[0] or ""
                speech_failure_suffix = turn_failure_suffix(
                    _partial, upstream_error_text, ctx.model_failure)
                _final_text = _partial.rstrip() + speech_failure_suffix
                ctx.full_response_holder[0] = _final_text
                svc._finalize_turn(
                    llm_bawt=ctx.llm_bawt,
                    turn_id=ctx.turn_log_id,
                    response_text=_final_text,
                    tool_context=ctx.tool_context_holder[0],
                    tool_call_details=ctx.tool_call_details_holder,
                    prepared_messages=prepared_messages,
                    user_prompt=ctx.user_prompt,
                    model=ctx.model_alias,
                    bot_id=ctx.bot_id,
                    user_id=ctx.user_id,
                    elapsed_ms=elapsed_ms,
                    stream=True,
                    animation=ctx.animation_holder[0],
                    token_usage=ctx.token_usage_holder[0] or self._usage_so_far(),
                    attachments=ctx.agent_attachments_holder or None,
                    reasoning=ctx.reasoning_holder[0] or None,
                    # Keep the honest terminal — _finalize_turn passes status
                    # through to the turn log; error_text set upstream survives
                    # (never passed here, so never overwritten).
                    status="error",
                    end_reason="upstream_error",
                    assistant_message_id=ctx.assistant_message_id,
                )
            elif (ctx.full_response_holder[0] or ctx.question_id_holder[0] or ctx.approval_id_holder[0]
                  or moved_into_house(ctx.tool_call_details_holder)):
                # Commit the real outcome on the first terminal write; later
                # enrichment cannot rewrite a provisional "stop" outcome.
                deferred_reason = (
                    "question" if ctx.question_id_holder[0] else
                    "approval" if ctx.approval_id_holder[0] else
                    "approval_persist_failed" if ctx.approval_persist_failed_holder[0] else "stop"
                )
                svc._finalize_turn(
                    llm_bawt=ctx.llm_bawt,
                    turn_id=ctx.turn_log_id,
                    response_text=ctx.full_response_holder[0],
                    tool_context=ctx.tool_context_holder[0],
                    tool_call_details=ctx.tool_call_details_holder,
                    prepared_messages=prepared_messages,
                    user_prompt=ctx.user_prompt,
                    model=ctx.model_alias,
                    bot_id=ctx.bot_id,
                    user_id=ctx.user_id,
                    elapsed_ms=elapsed_ms,
                    stream=True,
                    animation=ctx.animation_holder[0],
                    # The stamped resolver: a chat client's holder is empty here.
                    token_usage=self._usage_so_far(),
                    attachments=ctx.agent_attachments_holder or None,
                    reasoning=ctx.reasoning_holder[0] or None,
                    assistant_message_id=ctx.assistant_message_id,
                    end_reason=deferred_reason,
                )
            else:
                # Persist any tool details captured before a failed follow-up.
                # An empty model reply is an error with its own reason, not a
                # timeout (TASK-2872).
                svc._update_turn_log(
                    turn_id=ctx.turn_log_id,
                    status="error" if empty_response else "timeout",
                    latency_ms=elapsed_ms,
                    tool_calls=ctx.tool_call_details_holder or None,
                    token_usage=self._usage_so_far(),
                    error_text=EMPTY_RESPONSE_ERROR if empty_response else None,
                )
        except Exception as fin_err:
            upstream_error, upstream_error_text = True, f"finalize_error: {fin_err}"
            try:
                log.error("Finalization failed (turn %s): %s", ctx.turn_log_id, fin_err)
            except Exception:
                pass  # Diagnostics must not prevent terminal publication.
            try:
                svc._update_turn_log(
                    turn_id=ctx.turn_log_id,
                    status="error",
                    latency_ms=elapsed_ms,
                    response_text=ctx.full_response_holder[0] or None,
                    error_text=f"finalize_error: {fin_err}",
                    token_usage=self._usage_so_far(),
                )
            except Exception:
                pass

        # TASK-714 accounting fix: the classifier now considers upstream_error
        # ALONGSIDE aborted + full_response presence. Precedence (spec-locked):
        # cancelled/aborted > upstream_error > completed(has text) > timeout(empty).
        # Without this, an upstream-error turn with partial visible output would
        # persist status="completed"/end_reason="stop" — a lie that breaks
        # /v1/turn-logs review, task-context aggregation, and downstream
        # observability. See _turn_has_upstream_error() docstring.
        if ctx.cancelled_holder[0]:
            status = "cancelled"
        elif upstream_error:
            status = "error"
        elif (ctx.full_response_holder[0] or ctx.question_id_holder[0] or ctx.approval_id_holder[0]
              or moved_into_house(ctx.tool_call_details_holder)):
            status = "completed"
        elif empty_response:
            status = "error"
        else:
            status = "timeout"

        question_id = ctx.question_id_holder[0]
        approval_id = ctx.approval_id_holder[0]
        approval_persist_failed = ctx.approval_persist_failed_holder[0]
        if ctx.cancelled_holder[0]:
            end_reason = "aborted"
        elif question_id:
            end_reason = "question"
        elif approval_id:
            end_reason = "approval"
        elif approval_persist_failed:
            end_reason = "approval_persist_failed"
        elif upstream_error:
            # TASK-714: new terminal value for the turn_complete wire — additive
            # only; consumers that don't switch on it fall through to their
            # default handling (typically "error state" bucket).
            end_reason = "upstream_error"
        elif empty_response:
            end_reason = "empty_response"
        elif status == "timeout":
            end_reason = "error"
        else:
            end_reason = "stop"

        try:
            svc._turn_log_store.update_turn(
                turn_id=ctx.turn_log_id,
                end_reason=end_reason,
                question_id=question_id,
                error_text=(
                    json.dumps(approval_persist_failed)
                    if approval_persist_failed else None
                ),
                tts_scrubbed=ctx.tts_scrub,
            )
        except Exception as end_reason_err:
            log.debug(
                "update_turn end_reason failed for %s: %s",
                ctx.turn_log_id,
                end_reason_err,
            )

        # TASK-1281 (WORKING_MEMORY.md 9.4): after the turn row holds the
        # final usage, a successful compaction bumps the session's
        # compaction_gen in its own transaction. Never raises.
        bump_after_finalize(ctx, self._usage_so_far())

        # Cancellation may win while response persistence is running. Publish
        # the outcome that won the row lock, never a stale local success guess.
        try:
            current = svc._turn_log_store.get_turn(ctx.turn_log_id)
        except Exception:
            current = None
        if current is not None and current.status in {
            "aborted", "cancelled", "ok", "completed", "error", "timeout",
        }:
            status = {"aborted": "cancelled", "ok": "completed"}.get(current.status, current.status)
            end_reason = current.end_reason or end_reason
            if status == "error":
                upstream_error_text = current.error_text or upstream_error_text
                upstream_error = True

        # The TTS consumer closes input on turn_complete, so commit the final
        # scrubbed tail before publishing that terminal event.
        if ctx.tts_scrubber is not None and status not in ("cancelled", "aborted"):
            try:
                tts_offset = ctx.tts_scrubber.offset
                # The visible failure marker is appended during finalization,
                # outside the worker's ordinary text/speech stream. Include it
                # in both the final speech delta and canonical terminal text.
                tts_tail = ctx.tts_scrubber.feed(speech_failure_suffix)
                tts_tail += ctx.tts_scrubber.flush()
            except Exception:
                tts_tail = ""  # Optional speech cleanup cannot strand text clients.
            if tts_tail:
                tts_tail_future = self._publish_event_direct({
                    "_type": "tts_delta",
                    "turn_id": ctx.turn_log_id,
                    "bot_id": ctx.bot_id,
                    "user_id": ctx.user_id,
                    "tts_offset": tts_offset,
                    "delta": tts_tail,
                    "ts": time.time(),
                })
                if tts_tail_future is not None:
                    try:
                        tts_tail_future.result(timeout=5)
                    except Exception as order_err:
                        log.warning(
                            "Final tts_delta publish did not complete before "
                            "turn_complete for turn %s: %s",
                            ctx.turn_log_id,
                            order_err,
                        )

        try:
            changed_files = svc._turn_log_store.changed_files_summary(ctx.turn_log_id)
        except Exception:
            changed_files = None

        try:
            completed_attachments = (
                self._enrich_attachment_refs(ctx.agent_attachments_holder)
                if ctx.agent_attachments_holder else None
            )
        except Exception as attachment_err:
            completed_attachments = None
            log.warning("turn_complete attachment enrichment failed: %s", attachment_err)

        # TASK-709: session id for external-turn adoption. Read from the
        # request-local thread binding — the same source that populated
        # turn_start's session_id in chat_streaming.py. Falls back to null on
        # non-agent turns or when the turn was never thread-bound.
        _sid: str | None = None
        try:
            _binding = getattr(ctx, "thread_binding", None)
            if isinstance(_binding, dict):
                _rsid = str(_binding.get("thread_session_id") or "").strip()
                _sid = _rsid or None
        except Exception:
            _sid = None

        # TASK-779 + TASK-714: server-authoritative final text on the STREAMING
        # turn finalize path (symmetric with background_service.py's nonstream
        # emit). Streaming turns normally commit from the client-side partial
        # (accumulated text_delta), but if enough deltas drop the partial can
        # be empty at finalize and the reply vanishes. Carrying the full
        # server-side text lets commitServerOriginatedTurn fall back to the
        # same bytes the DB persisted. Additive optional field.
        #
        # TASK-714 extension: also carry the text on upstream-error terminals.
        # The error branch above appends the visible failure marker to
        # full_response_holder — preserving it here lets the client-side
        # assistant bubble still render the honest failure if the partial
        # buffer is empty. Cancellation carries the preserved partial too;
        # timeout without content remains None.
        _response_text = (
            ctx.full_response_holder[0]
            if status in ("completed", "error", "cancelled")
            else None
        )
        # TASK-1461: push the committed API balance with the turn, never poll.
        from .usage.balance import balance_update_for_turn
        balance_update = (balance_update_for_turn(svc._turn_log_store.engine, current.token_usage_json)
                          if current is not None else None)
        self._publish_event_direct({
            "_type": "turn_complete",
            "turn_id": ctx.turn_log_id,
            "lane": (_binding or {}).get("lane", "main") if isinstance(_binding, dict) else "main",
            "text_offset": getattr(ctx, "stream_text_offset", None),
            # TASK-784: symmetric with turn_start / background_service.py nonstream
            # emits — carry the assistant_message_id on the streaming success path
            # too, so commitServerOriginatedTurn on the client can adopt the reply
            # even if it never saw turn_start (mid-turn page join, HMR reconnect
            # after the run began). Additive optional field; consumers that ignore
            # it keep working.
            "assistant_message_id": ctx.assistant_message_id,
            "bot_id": ctx.bot_id,
            "user_id": ctx.user_id,
            # TASK-709: match turn_start's session id (see block above).
            "session_id": _sid,
            "status": status,
            "end_reason": end_reason,
            # TASK-790: raw upstream failure reason (e.g. "claude-code error:
            # No SDK messages for 300.0s — CLI may be hung"). Additive; only
            # populated on error terminals so clients can render WHY the turn
            # died and offer a retry, instead of a silent mid-turn stop.
            "error_text": upstream_error_text if upstream_error else None,
            "question_id": question_id,
            "approval_id": approval_id,
            "approval_persist_failed": approval_persist_failed,
            "animation": ctx.animation_holder[0],
            "token_usage": self._usage_so_far(),
            "changed_files": changed_files,
            "attachments": completed_attachments,
            "response_text": _response_text,
            # Match the exact scrubbed delta stream, including its separators.
            # Whole-response re-scrubbing can produce different whitespace and
            # cannot safely recover a suffix by the delta character offsets.
            "tts_text": (
                ctx.tts_scrubber.text
                if ctx.tts_scrubber is not None and status not in ("cancelled", "aborted")
                else None
            ),
            "balance_update": balance_update,
            "model": ctx.model_alias,
            "ts": time.time(),
        })

    def _finalize_protocol(self, *, prepared_messages: list[Any]) -> None:
        """Freeze everything before commit; only project the winning snapshot."""
        from .turn_terminal_finalize import prepare_terminal_content

        ctx = self.ctx
        follower = ctx.terminal_follower
        follower.check()
        if ctx.terminal_history_session_id is None:
            if (ctx.full_response_holder[0] or ctx.reasoning_holder[0]
                    or ctx.tool_context_holder[0] or ctx.agent_attachments_holder):
                raise ValueError("unbound stream unexpectedly contains inference output")
            try:
                result = follower.protocol.commit(
                    follower.lease, status="error", end_reason="setup_error",
                    error_text=ctx.terminal_error_text or "Turn setup failed before history binding",
                )
            except Exception:
                log.exception("Protocol setup terminal commit failed for %s", ctx.turn_log_id)
                return
            self._project_protocol_result(result)
            return
        cancelled = ctx.cancelled_holder[0] or self._turn_was_aborted()
        error_text = ctx.terminal_error_text
        if not cancelled and not error_text:
            _, error_text = self._turn_has_upstream_error()
        suffix = ""
        response = ctx.full_response_holder[0] or ""
        question = ctx.question_id_holder[0]
        if question:
            row = ctx.svc._pending_question_store.get(question)
            if row is not None and row.live_deadline and row.status in ("answered", "skipped"):
                question = None
        if not cancelled and not error_text and ctx.bridge_reset_action == "reset_only":
            from ..utils.db import get_shared_engine
            from .session_lifecycle.receipt import NewSessionReceipt

            # The app writes this reply; the bridge's words for it are not saved.
            try:
                response = NewSessionReceipt.frozen_text(
                    get_shared_engine(ctx.svc.config), turn_id=ctx.turn_log_id) or response
            except Exception:
                # Recovery reads the same record once the database answers.
                log.exception("Reset confirmation lookup failed for %s", ctx.turn_log_id)
                return
        if cancelled:
            status, reason = "aborted", "aborted"
        elif error_text:
            status, reason = "error", "upstream_error"
            suffix = turn_failure_suffix(response, error_text, ctx.model_failure)
            response = response.rstrip() + suffix
        elif (response or question or ctx.approval_id_holder[0]
              or moved_into_house(ctx.tool_call_details_holder)):
            status = "ok"
            reason = (
                "question" if question else
                "approval" if ctx.approval_id_holder[0] else
                "approval_persist_failed" if ctx.approval_persist_failed_holder[0] else "stop"
            )
        elif getattr(ctx, "empty_response", False):
            status, reason, error_text = "error", "empty_response", EMPTY_RESPONSE_ERROR
        else:
            status, reason = "timeout", "error"
        if status in ("error", "timeout"):
            # A failed turn names its reason in the service log (TASK-3471).
            log.warning(
                "Turn %s (bot=%s model=%s) ended %s/%s: %s", ctx.turn_log_id, ctx.bot_id,
                ctx.model_alias, status, reason, error_text or "no output and no upstream error",
            )

        content = prepare_terminal_content(
            ctx.svc, ctx.llm_bawt, response_text=response,
            tool_context=ctx.tool_context_holder[0], tool_call_details=ctx.tool_call_details_holder,
            token_usage=self._usage_so_far(),
        )
        try:
            attachments = (
                self._enrich_attachment_refs(ctx.agent_attachments_holder)
                if ctx.agent_attachments_holder else None
            )
        except Exception:
            attachments = list(ctx.agent_attachments_holder) or None
        try:
            changed_files = ctx.svc._turn_log_store.changed_files_summary(ctx.turn_log_id)
        except Exception:
            changed_files = None
        tail = None
        tts_text = None
        if ctx.tts_scrubber is not None and not cancelled:
            try:
                offset = ctx.tts_scrubber.offset
                speech = ctx.tts_scrubber.feed(suffix) + ctx.tts_scrubber.flush()
                tts_text = ctx.tts_scrubber.text
                if speech:
                    tail = {"tts_offset": offset, "delta": speech, "ts": time.time()}
            except Exception:
                # Speech is optional; never abandon the durable text terminal.
                log.warning("Terminal speech cleanup failed for %s", ctx.turn_log_id)
        try:
            result = follower.protocol.commit(
                follower.lease, status=status, end_reason=reason, **content["terminal"],
                reasoning=ctx.reasoning_holder[0] or None,
                attachments=attachments,
                error_text=error_text or (
                    json.dumps(ctx.approval_persist_failed_holder[0])
                    if ctx.approval_persist_failed_holder[0] else None
                ),
                tts_tail=tail, abort_cause=getattr(ctx, "abort_cause", None),
                completion_fields={
                    "question_id": question,
                    "approval_id": ctx.approval_id_holder[0],
                    "approval_persist_failed": ctx.approval_persist_failed_holder[0],
                    "animation": ctx.animation_holder[0],
                    "changed_files": changed_files,
                    "text_offset": ctx.stream_text_offset,
                    "tts_text": tts_text,
                },
            )
        except Exception:
            # Never publish a guessed success or fall back to mutable history.
            log.exception("Protocol terminal commit failed for %s", ctx.turn_log_id)
            return
        self._project_protocol_result(result)
        start = ctx.timing_holder[0]
        try:
            ctx.svc._after_turn_ended(
                llm_bawt=ctx.llm_bawt, turn_id=ctx.turn_log_id,
                response_text=result.snapshot["response_text"],
                tool_call_details=ctx.tool_call_details_holder or content["tool_calls"],
                prepared_messages=prepared_messages, user_prompt=ctx.user_prompt,
                model=ctx.model_alias, bot_id=ctx.bot_id, user_id=ctx.user_id,
                elapsed_ms=((ctx.timing_holder[1] or time.time()) - start) * 1000 if start else 0.0,
                stream=True, session_id=result.snapshot["history_session_id"], reply_loaded=False,
            )
        except Exception:
            log.exception("After-turn work failed for %s", ctx.turn_log_id)

    def _project_protocol_result(self, result) -> None:
        from .turn_terminal_finalize import project_execution_terminal_from_worker

        ctx = self.ctx
        follower = ctx.terminal_follower
        follower.close()
        # HTTP-side final rendering must use the winner too, not a losing local
        # response. Publication/history can only consume the durable snapshot.
        ctx.full_response_holder[0] = result.snapshot["response_text"]
        ctx.cancelled_holder[0] = result.snapshot["completion"]["status"] == "cancelled"
        if result.won:
            bump_after_finalize(ctx, result.snapshot["completion"]["token_usage"])
        try:
            project_execution_terminal_from_worker(
                follower.protocol, ctx.turn_log_id, ctx._redis_sub, ctx.loop,
                publish_lock=ctx.publish_lock,
            )
        except Exception:
            log.warning(
                "Committed terminal %s awaits projection recovery", ctx.turn_log_id, exc_info=True,
            )
