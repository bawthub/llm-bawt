"""Terminal lifecycle coordinator for one streaming chat turn."""
from __future__ import annotations

import json
import time
from collections.abc import Callable
from typing import Any

from agent_bridge.house_move import moved_into_house
from agent_bridge.maintenance import is_compact_receipt

from .chat_stream_worker import put_queue_item_threadsafe
from .logging import get_service_logger
from .model_failure import ModelFailure, shown_error
from .turn_lifecycle import _is_unbacked_work_claim, _turn_has_reset_ack
from .turn_stream_context import OUT_OF_ROOM_ERROR, QUESTION_NOT_SAVED_ERROR, TurnStreamContext
from ..memory.cut_off_text import (
    DONE_STAYS_DONE, FAILED_TAIL, FAILED_TITLE, OUT_OF_ROOM_NO_EFFORT_TAIL, OUT_OF_ROOM_TAIL, failure_note,
)
from ..sessions.chat_pending_questions import UNANSWERED
from ..shared.reasoning_effort import can_lower_effort
from ..working_memory.session_state import bump_after_finalize
from ..utils.error_text import StoreUnavailable
from .session_lifecycle.auto_new import stamp_auto_new
from ..statuses import TURN_STOPPED

log = get_service_logger(__name__)


def _out_of_room_tail(llm_bawt: Any) -> str:
    """What the person can change on the model this turn ran on."""
    lower = can_lower_effort(getattr(llm_bawt, "client", None),
                             getattr(getattr(llm_bawt, "bot", None), "agent_backend_config", None))
    return OUT_OF_ROOM_TAIL if lower else OUT_OF_ROOM_NO_EFFORT_TAIL


def turn_failure_suffix(
    partial: str, error_text: str | None, failure: ModelFailure | None = None, *, llm_bawt: Any = None,
) -> str:
    """Visible failure marker appended to a failed turn's partial reply.

    Single source for both surfaces: the live HTTP stream emits this suffix as a
    final content delta, and finalize persists ``partial.rstrip() + suffix`` —
    so the live bubble and the reloaded history row carry the same marker.
    ``failure`` is the plain message when the model itself is the cause.
    ``llm_bawt`` is the turn's, so the advice fits its model.
    """
    has_partial = bool((partial or "").strip())
    if failure is not None:
        done = f"\n\n{DONE_STAYS_DONE}_" if has_partial else ""
        return f"{chr(10) * 2 if has_partial else ''}{failure.line}{done}"
    note = shown_error(error_text) or "upstream backend error"
    tail = _out_of_room_tail(llm_bawt) if note == OUT_OF_ROOM_ERROR else FAILED_TAIL
    marker = f"{failure_note(FAILED_TITLE, note)}\n\n{tail}"
    return f"\n\n{marker}" if has_partial else marker


class TurnStreamFinalizer:
    """Persist and publish the terminal state for a streaming turn."""

    def __init__(
        self,
        ctx: TurnStreamContext,
        *,
        enrich_attachment_refs: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    ) -> None:
        self.ctx = ctx
        self._enrich_attachment_refs = enrich_attachment_refs

    def _turn_was_aborted(self) -> bool:
        try:
            current_turn = self.ctx.svc._turn_log_store.get_turn(self.ctx.turn_log_id)
            return current_turn is not None and current_turn.status in TURN_STOPPED | {"cancelling"}
        except Exception:
            return False

    def _answered_live(self, question_id: str) -> bool:
        """Whether this turn already got its answer, so it doesn't end on the question.

        A timeout clears live_deadline, so a later answer never counts. When the
        row can't be read the turn still ends as a question: its form is open.
        """
        try:
            row = self.ctx.svc._pending_question_store.get(question_id)
        except StoreUnavailable as exc:
            log.warning("Question id=%s can't be read; turn %s ends as waiting for it: %s",
                        question_id, self.ctx.turn_log_id, exc)
            return False
        return row is not None and bool(row.live_deadline) and row.status in ("answered", "skipped", UNANSWERED)

    def _usage_so_far(self) -> dict | None:
        ctx = self.ctx
        try:
            usage = ctx.svc._resolve_turn_token_usage(ctx.llm_bawt, ctx.progress.token_usage)
        except Exception:
            usage = ctx.progress.token_usage if isinstance(ctx.progress.token_usage, dict) else None
        # TASK-3394: a chat client's usage never passes the agent usage event,
        # so the fresh-session action is stamped here for both bot types.
        return stamp_auto_new(usage, ctx.auto_new)

    def finalize(self, *, prepared_messages: list[Any]) -> None:
        """No logger, publisher or persistence failure may strand the HTTP stream."""
        from .turn_execution import TurnExecutionDetached

        ctx = self.ctx
        execution = ctx.execution
        try:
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
                if ctx.is_agent_backend and ctx.progress.terminal_error_code:
                    # TASK-2836 path C: after the terminal is durable, never on Stop.
                    from .quota_fallback import enqueue_after_failed_turn

                    enqueue_after_failed_turn(
                        ctx, cancelled=bool(ctx.progress.cancelled or self._turn_was_aborted()))
        except TurnExecutionDetached:
            # Detached after the stream had ended, so the worker never saw it.
            # Nothing is committed yet; the next process reads the run's end back.
            if execution is not None:
                execution.mark_detached_exit()
            log.info("Turn %s detached as it ended; left open for reattach", ctx.turn_log_id)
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
        """Freeze everything before commit; only project the winning snapshot."""
        from .turn_terminal_finalize import prepare_terminal_content

        ctx = self.ctx
        follower = ctx.terminal_follower
        follower.check()
        if ctx.terminal_history_session_id is None:
            if (ctx.progress.text or ctx.progress.reasoning
                    or ctx.progress.tool_context or ctx.progress.attachments):
                raise ValueError("unbound stream unexpectedly contains inference output")
            try:
                result = follower.protocol.commit(
                    follower.lease, status="error", end_reason="setup_error",
                    error_text=ctx.progress.terminal_error_text or "Turn setup failed before history binding",
                )
            except Exception:
                log.exception("Protocol setup terminal commit failed for %s", ctx.turn_log_id)
                return
            self._project_protocol_result(result)
            return
        cancelled = ctx.progress.cancelled or self._turn_was_aborted()
        error_text = ctx.progress.terminal_error_text
        suffix = ""
        response = ctx.progress.text or ""
        question = ctx.progress.question_id
        if question:
            if self._answered_live(question):
                question = None
        elif not cancelled and not error_text and ctx.progress.question_save_failed:
            error_text = QUESTION_NOT_SAVED_ERROR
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
            suffix = turn_failure_suffix(
                response, error_text, ctx.progress.model_failure, llm_bawt=ctx.llm_bawt)
            response = response.rstrip() + suffix
        elif (response or question or ctx.progress.approval_id
              or moved_into_house(ctx.progress.tool_calls)):
            status = "ok"
            reason = (
                "question" if question else
                "approval" if ctx.progress.approval_id else
                "approval_persist_failed" if ctx.progress.approval_persist_failure else "stop"
            )
        elif ctx.progress.empty_response or (
            # TASK-5090: a bridge bot that only thought, even after the CLI asked
            # again. A call would speak the note, so it keeps the bare failure.
            ctx.is_agent_backend and ctx.progress.reasoning and not ctx.request.voice_input
        ):
            status, reason, error_text = "error", "empty_response", ctx.progress.empty_error
            # TASK-4347: with nothing saved, the message looks unanswered after a reload.
            response = suffix = turn_failure_suffix("", error_text, llm_bawt=ctx.llm_bawt)
            ctx.progress.terminal_error_text = error_text
        else:
            status, reason = "timeout", "error"

        usage = self._usage_so_far()
        app_wrote = (
            (bool(suffix) and not (ctx.progress.text or "").strip())
            or ctx.bridge_reset_action == "reset_only"
            or (ctx.chat_reset is not None and ctx.chat_reset.follow_up is None)
            or (ctx.progress.ready_reply is not None and not ctx.progress.ready_as_bot)
            or is_compact_receipt(usage)
        )
        content = prepare_terminal_content(
            ctx.svc, ctx.llm_bawt, response_text=response,
            tool_context=ctx.progress.tool_context, tool_call_details=ctx.progress.tool_calls,
            token_usage=usage,
        )
        no_model = app_wrote or ctx.progress.ready_reply is not None
        no_tools = status == "ok" and reason == "stop" and not no_model and _is_unbacked_work_claim(
            is_bridge_turn=ctx.is_agent_backend, tool_call_details=content["tool_calls"],
            response_text=content["terminal"]["response_text"],
        ) and not _turn_has_reset_ack(ctx.svc.config, ctx.turn_log_id)
        try:
            attachments = (
                self._enrich_attachment_refs(ctx.progress.attachments)
                if ctx.progress.attachments else None
            )
        except Exception:
            attachments = list(ctx.progress.attachments) or None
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
                reasoning=ctx.progress.reasoning or None,
                attachments=attachments,
                error_text=error_text or (
                    json.dumps(ctx.progress.approval_persist_failure)
                    if ctx.progress.approval_persist_failure else None
                ),
                tts_tail=tail, abort_cause=ctx.progress.abort_cause, app_wrote=app_wrote,
                no_tools=no_tools,
                completion_fields={
                    "question_id": question,
                    "approval_id": ctx.progress.approval_id,
                    "approval_persist_failed": ctx.progress.approval_persist_failure,
                    "animation": ctx.progress.animation,
                    "changed_files": changed_files,
                    "text_offset": ctx.progress.stream_text_offset,
                    "tts_text": tts_text,
                },
            )
        except Exception:
            # Never publish a guessed success or fall back to mutable history.
            log.exception("Protocol terminal commit failed for %s", ctx.turn_log_id)
            return
        if result.won and result.snapshot["completion"].get("no_tools_recorded"):
            log.warning(
                "TURN-INTEGRITY: bridge turn %s (bot=%s) finalized with non-trivial narration "
                "(%d chars) but ZERO tool_use — possible fabricated work claim.",
                ctx.turn_log_id, ctx.bot_id, len(result.snapshot["response_text"].strip()),
            )
        self._project_protocol_result(result)
        start = ctx.progress.started_at
        try:
            ctx.svc._after_turn_ended(
                llm_bawt=ctx.llm_bawt, turn_id=ctx.turn_log_id,
                response_text=result.snapshot["response_text"],
                tool_call_details=ctx.progress.tool_calls or content["tool_calls"],
                prepared_messages=prepared_messages, user_prompt=ctx.user_prompt,
                model=ctx.model_alias, bot_id=ctx.bot_id, user_id=ctx.user_id,
                elapsed_ms=((ctx.progress.finished_at or time.time()) - start) * 1000 if start else 0.0,
                session_id=result.snapshot["history_session_id"],
            )
        except Exception:
            log.exception("After-turn work failed for %s", ctx.turn_log_id)
        try:
            from .ollama.keep_loaded import after_turn

            after_turn(ctx.llm_bawt)
        except Exception:
            log.debug("Ollama keep-loaded check failed for %s", ctx.turn_log_id, exc_info=True)

    def _project_protocol_result(self, result) -> None:
        from .turn_terminal_finalize import project_execution_terminal_from_worker

        ctx = self.ctx
        follower = ctx.terminal_follower
        follower.close()
        # HTTP-side final rendering must use the winner too, not a losing local
        # response. Publication/history can only consume the durable snapshot.
        ctx.progress.text = result.snapshot["response_text"]
        ctx.progress.cancelled = result.snapshot["completion"]["status"] == "cancelled"
        ctx.progress.token_usage = result.snapshot["completion"]["token_usage"]
        if result.won:
            bump_after_finalize(ctx, result.snapshot["completion"]["token_usage"])
        try:
            project_execution_terminal_from_worker(
                follower.protocol, ctx.turn_log_id, ctx.redis_sub, ctx.loop,
                publish_lock=ctx.publish_lock,
            )
        except Exception:
            log.warning(
                "Committed terminal %s awaits projection recovery", ctx.turn_log_id, exc_info=True,
            )
