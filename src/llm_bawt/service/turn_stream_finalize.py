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
from .turn_stream_context import EMPTY_RESPONSE_ERROR, QUESTION_NOT_SAVED_ERROR, TurnStreamContext
from ..working_memory.session_state import bump_after_finalize
from ..utils.error_text import StoreUnavailable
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
        enrich_attachment_refs: Callable[[list[dict[str, Any]]], list[dict[str, Any]]],
    ) -> None:
        self.ctx = ctx
        self._enrich_attachment_refs = enrich_attachment_refs

    def _turn_was_aborted(self) -> bool:
        try:
            current_turn = self.ctx.svc._turn_log_store.get_turn(self.ctx.turn_log_id)
            return current_turn is not None and current_turn.status in ("aborted", "cancelling")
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
        return row is not None and bool(row.live_deadline) and row.status in ("answered", "skipped")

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
        suffix = ""
        response = ctx.full_response_holder[0] or ""
        question = ctx.question_id_holder[0]
        if question:
            if self._answered_live(question):
                question = None
        elif not cancelled and not error_text and getattr(ctx, "question_save_failed", False):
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
                session_id=result.snapshot["history_session_id"],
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
        ctx.token_usage_holder[0] = result.snapshot["completion"]["token_usage"]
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
