"""Turn log persistence, generation cancellation, and SSE fan-out mixin.

Extracted from background_service.py — handles turn logging to DB,
generation cancel/done signalling, and in-memory SSE event buffering.
"""

from __future__ import annotations

import asyncio
import os
import threading
from typing import Any

from ..clients.agent_backend_client import AgentBackendClient
from ..sessions.turn_payload import message_to_dict, normalize_tool_call_details, write_debug_turn_log
from .logging import get_service_logger
from .turn_execution import TurnCancel

log = get_service_logger(__name__)

# TASK-306 Section B: a bridge/agent turn that narrates this many or more
# (stripped) characters while recording ZERO tool calls is flagged as a
# possible fabricated work-claim. Below this it's treated as a trivial reply.
_MIN_NARRATION_CHARS_FOR_GUARD = 40


def _is_unbacked_work_claim(
    *,
    is_bridge_turn: bool,
    tool_call_details: list[dict] | None,
    response_text: str | None,
) -> bool:
    """TASK-306 Section B: True when a turn looks like a fabricated work-claim.

    A bridge/agent turn that finalized a non-trivial narration while recording
    ZERO tool calls is claiming work it may not have done. Pure predicate so the
    guard condition lives in exactly one place and is unit-testable without the
    full turn-lifecycle mixin. Only flags bridge turns: native-LLM chat replies
    legitimately produce text with no tools.
    """
    if not is_bridge_turn:
        return False
    if tool_call_details:
        return False
    return len((response_text or "").strip()) >= _MIN_NARRATION_CHARS_FOR_GUARD


def _turn_has_reset_ack(config, turn_id: str) -> bool:
    """TASK-2535: True when this turn is a bridge-acknowledged /new reset.

    The evidence is the provider ack the app recorded on the turn's delivery
    (NewSessionReceipt.record_provider_ack), written from the bridge's
    terminal event before the turn finalizes. Response text is never
    consulted, so a model imitating the reset confirmation is still checked.
    Runs only for turns the guard would flag, on the finalizer's worker thread.
    """
    try:
        from sqlalchemy import text

        from ..utils.db import get_shared_engine

        engine = get_shared_engine(config)
        if engine is None or not turn_id:
            return False
        with engine.connect() as conn:
            return conn.execute(text("""
                SELECT 1 FROM inter_bot_deliveries
                WHERE turn_id=:turn AND metadata_json->'new_session_provider_ack' IS NOT NULL
                LIMIT 1
            """), {"turn": turn_id}).first() is not None
    except Exception:
        log.debug("reset-ack lookup failed for turn %s", turn_id, exc_info=True)
        return False


class TurnLifecycleMixin:
    """Mixin providing turn persistence and generation lifecycle for BackgroundService."""

    @staticmethod
    def _resolve_turn_token_usage(llm_bawt: Any, explicit_usage: dict | None) -> dict | None:
        """Prefer streamed usage, then the client's measured partial/final result."""
        if isinstance(explicit_usage, dict) and explicit_usage:
            return explicit_usage
        client = getattr(llm_bawt, "client", None)
        get_token_usage = getattr(client, "get_token_usage", None)
        if callable(get_token_usage):
            usage = get_token_usage()
            if isinstance(usage, dict) and usage:
                return usage
        return None

    # ---- Generation cancellation ----

    async def _start_generation(
        self, bot_id: str | None = None, *,
        cancel_event: TurnCancel | None = None, done_event: threading.Event | None = None,
    ) -> tuple[TurnCancel, threading.Event]:
        """Start a new generation, cancelling and waiting for any in-progress one FOR THE SAME BOT.

        Returns:
            tuple of (cancel_event, done_event):
            - cancel_event: The generation should check this periodically and abort if set
            - done_event: The generation MUST set this when complete (in finally block)

        Generations are tracked per bot_id so different bots can run concurrently.
        Only a new request for the SAME bot cancels the previous generation for that bot.
        """
        loop = asyncio.get_event_loop()
        key = bot_id or "__global__"

        # Lazy-init per-bot dicts (set on BackgroundService.__init__ too, but
        # this is a mixin so we guard here).
        if not hasattr(self, "_gen_cancels"):
            self._gen_cancels: dict[str, TurnCancel] = {}
            self._gen_dones: dict[str, threading.Event] = {}

        with self._cancel_lock:
            # Cancel any existing generation for this bot and wait for it
            prev_cancel = self._gen_cancels.get(key)
            if prev_cancel is not None:
                log.debug("Cancelling previous generation for bot %s", key)
                prev_cancel.replace()

                prev_done = self._gen_dones.get(key)
                if prev_done is not None:
                    # Release lock while waiting to avoid deadlock
                    self._cancel_lock.release()
                    try:
                        await loop.run_in_executor(
                            None,
                            lambda: prev_done.wait(timeout=5.0)
                        )
                    finally:
                        self._cancel_lock.acquire()

            # Protocol admissions already own their cancellation identity before
            # session setup; do not replace it and lose an early Stop/fence loss.
            cancel_event = cancel_event if cancel_event is not None else TurnCancel()
            done_event = done_event if done_event is not None else threading.Event()
            self._gen_cancels[key] = cancel_event
            self._gen_dones[key] = done_event
            return cancel_event, done_event

    def _end_generation(self, cancel_event: threading.Event, done_event: threading.Event, bot_id: str | None = None):
        """Mark a generation as complete."""
        done_event.set()
        key = bot_id or "__global__"

        # Some call paths (agent backends) intentionally bypass _start_generation
        # to allow concurrent requests; in that case the per-bot dicts may not
        # exist yet and there's nothing to clean up.
        if not hasattr(self, "_gen_cancels"):
            return

        with self._cancel_lock:
            if self._gen_cancels.get(key) is cancel_event:
                del self._gen_cancels[key]
                self._gen_dones.pop(key, None)

    # ---- Turn log persistence ----

    def _persist_turn_log(
        self,
        *,
        turn_id: str,
        request_id: str | None,
        path: str,
        stream: bool,
        model: str | None,
        bot_id: str,
        user_id: str,
        status: str,
        latency_ms: float | None,
        user_prompt: str,
        prepared_messages: list,
        response_text: str,
        tool_calls: list[dict] | None = None,
        error_text: str | None = None,
        agent_session_key: str | None = None,
        agent_request_id: str | None = None,
        trigger_message_id: str | None = None,
        assistant_message_id: str | None = None,
        parent_turn_id: str | None = None,
        request_extensions: dict | None = None,
        admission_claim=None,
        connection=None,
    ):
        """Persist one turn record to short-lived DB storage.

        This start-row write is the turn's mandatory admission, not optional
        telemetry: every failure propagates and the caller must not proceed.
        ``TargetBusy`` / ``AdmissionFenceLost`` / ``AdmissionUnavailable`` pass
        through typed; any other store failure becomes ``AdmissionUnavailable``.
        """
        try:
            request_payload = {
                "messages": [message_to_dict(msg) for msg in prepared_messages],
            }
            if request_extensions:
                request_payload.update(request_extensions)
            return self._turn_log_store.save_turn(**self._turn_persistence(turn_id).turn_log_fields(dict(
                turn_id=turn_id,
                request_id=request_id,
                path=path,
                stream=stream,
                model=model,
                bot_id=bot_id,
                user_id=user_id,
                status=status,
                latency_ms=latency_ms,
                user_prompt=user_prompt,
                request_payload=request_payload,
                response_text=response_text,
                tool_calls=normalize_tool_call_details(tool_calls),
                error_text=error_text,
                agent_session_key=agent_session_key,
                agent_request_id=agent_request_id,
                trigger_message_id=trigger_message_id,
                assistant_message_id=assistant_message_id,
                parent_turn_id=parent_turn_id,
                admission_claim=admission_claim,
                connection=connection,
            )))
        except Exception as e:
            from ..delivery.turn_admission import (
                AdmissionFenceLost, AdmissionUnavailable, TargetBusy,
            )
            if isinstance(e, (TargetBusy, AdmissionFenceLost, AdmissionUnavailable)):
                raise
            log.warning("Turn admission failed for %s: %s", turn_id, e)
            raise AdmissionUnavailable(f"turn admission failed: {e}") from e

    def _turn_persistence(self, turn_id: str):
        """The session persistence sink for one turn (TASK-3002)."""
        from ..sessions.persistence import persistence_for_turn

        return persistence_for_turn(turn_id)

    def _extract_agent_backend_tool_calls(
        self,
        *,
        llm_bawt: Any,
    ) -> list[dict]:
        """Extract normalized tool-call details from agent backend clients."""
        if not isinstance(getattr(llm_bawt, "client", None), AgentBackendClient):
            return []

        extracted: list[dict] = []
        for tc in llm_bawt.client.get_tool_calls():
            result_payload = tc.get("result")
            if result_payload is None:
                result_payload = "Result not exposed by backend (see assistant response)."
            entry = {
                    "iteration": 1,
                    "tool": tc.get("display_name") or tc.get("name", "unknown"),
                    "parameters": tc.get("arguments", {}),
                    "result": result_payload,
                }
            if tc.get("call_id"):
                entry["call_id"] = tc["call_id"]
            extracted.append(entry)
        return extracted

    def _maybe_compact_history(
        self, llm_bawt, *, bot_id: str, user_id: str, session_id: str | None = None, unloaded_reply: str = "",
    ) -> None:
        """Queue a compaction when this chat turn may have left its thread over the threshold (TASK-3189).

        The window is set only on a chat bot's turn with a maintenance model
        (``_compaction_window``), so agent bots and the fixed-window fallback
        never get here. The loaded pool spans the user's threads, so it only
        gates the queueing: the task measures and folds the current thread
        alone, read fresh from the DB. One compaction per bot and user is
        queued at a time.

        ``session_id`` is the thread the turn is bound to, when known.
        ``unloaded_reply`` is a reply saved without passing through the loaded
        pool, so it is counted here.
        """
        history = getattr(llm_bawt, "history_manager", None)
        window = getattr(history, "compaction", None)
        if window is None or not user_id:
            return
        persistence = getattr(llm_bawt, "_persistence", None)
        if callable(persistence) and getattr(persistence(), "private", False):
            return
        try:
            from ..memory.session_compaction import raw_conversation_tokens
            from ..utils.token_estimate import estimate_message_tokens
            from .tasks import create_history_compaction_task

            size = raw_conversation_tokens(history.messages)
            if unloaded_reply:
                size += estimate_message_tokens(unloaded_reply)
            if size <= window.threshold:
                return
            pending = self.__dict__.setdefault("_compaction_pending", set())
            if (bot_id, user_id) in pending:
                return
            pending.add((bot_id, user_id))
            # Pin the thread this turn wrote to, so a /new before the task
            # runs can't retarget it: the bound or explicit thread, else the
            # one the history backend resolved for this turn's writes.
            thread = session_id or (getattr(llm_bawt, "_session_id_override", None) or "").strip() or None
            if thread is None:
                backend = getattr(history, "_db_backend", None)
                thread = str(getattr(backend, "last_write_session_id", None) or "").strip() or None
            self.submit_task(create_history_compaction_task(
                bot_id, user_id, session_id=thread,
                threshold=window.threshold, target=window.target,
            ))
        except Exception as e:  # noqa: BLE001 - compaction never fails the turn
            self.__dict__.get("_compaction_pending", set()).discard((bot_id, user_id))
            log.warning("Could not queue history compaction for %s: %s", bot_id, e)

    def _after_turn_ended(
        self, *, llm_bawt, turn_id: str, response_text: str, tool_call_details: list[dict],
        prepared_messages: list, user_prompt: str, model: str, bot_id: str, user_id: str,
        elapsed_ms: float, session_id: str | None,
    ) -> None:
        """What every ended turn with a reply does once the reply is saved.

        The reply was written straight to the database, so the bot's loaded
        history doesn't hold it yet.
        """
        if not response_text:
            return
        # TASK-306 Section B: turn-integrity guard. A bridge/agent turn that
        # produced a non-trivial narration but recorded ZERO tool calls is
        # claiming work it may not have done (the "claims work, no tool_use"
        # bug). We cannot yet reliably separate a legitimate conversational
        # reply from a fabricated work-claim without a task-bound signal (not
        # available in this turn path), so we FLAG (warn) rather than reject —
        # rejecting on this imperfect predicate would drop legitimate no-tool
        # replies, which violates the same honesty invariant in reverse.
        # Escalation to reject is gated on a reliable "claims work" predicate.
        is_bridge_turn = isinstance(getattr(llm_bawt, "client", None), AgentBackendClient)
        if _is_unbacked_work_claim(
            is_bridge_turn=is_bridge_turn,
            tool_call_details=tool_call_details,
            response_text=response_text,
        ) and not _turn_has_reset_ack(self.config, turn_id):
            log.warning(
                "TURN-INTEGRITY: bridge turn %s (bot=%s) finalized with "
                "non-trivial narration (%d chars) but ZERO tool_use — possible "
                "fabricated work claim.",
                turn_id, bot_id, len(response_text.strip()),
            )

        self._maybe_compact_history(
            llm_bawt, bot_id=bot_id, user_id=user_id, session_id=session_id,
            unloaded_reply=response_text,
        )

        log.llm_response(response_text, elapsed_ms=elapsed_ms)

        if self.config.DEBUG_TURN_LOG or os.environ.get("LLM_BAWT_DEBUG_TURN_LOG"):
            self._turn_persistence(turn_id).write_debug_turn(
                write_debug_turn_log,
                prepared_messages=prepared_messages,
                response=response_text,
                model=model,
                bot_id=bot_id,
                user_id=user_id,
                tool_calls=tool_call_details,
            )


def log_prompt(svc, turn_id: str, prepared_messages: list, follower) -> None:
    """Save what this turn sent to the model. Never fails the turn."""
    from .turn_execution import TurnExecutionDetached

    try:
        fields = svc._turn_persistence(turn_id).turn_log_fields({
            "request_payload": {"messages": [message_to_dict(msg) for msg in prepared_messages]},
        })
        follower.record_progress(request_payload=fields["request_payload"])
    except TurnExecutionDetached:
        raise
    except Exception as e:
        log.warning("Could not log the prompt for turn %s: %s", turn_id, e)
