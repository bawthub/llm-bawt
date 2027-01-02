from __future__ import annotations

import asyncio
import json
import logging
from itertools import chain
from pathlib import Path

from agent_bridge.abort_contract import ABORT_TEARDOWN_BOUND_S, STOP_SWEEP_BOUND_S, AbortState
from agent_bridge.bot_workspace import gone
from agent_bridge.deleted_chats import claude_files, claude_home_files
from agent_bridge.bridge_shell import BridgeShell
from agent_bridge.steer_contract import (
    ATTACHMENTS_FIELD,
    parse_steer_attachments,
    FRAMED_MESSAGE_FIELD,
    INTERRUPT_FRAME_FIELD,
    INTERRUPT_ITEM_FIELD,
    JOIN_FIELD,
    NEXT_FRAME_FIELD,
    SPOKEN_FIELD,
    READMIT_FIELD,
    TAKEN_BACK_FIELD,
    USER_AUTHORED_FIELD,
)

from .workspace_sessions import folder as workspace_copies

logger = logging.getLogger("claude_code_bridge.bridge")
_GONE_RETRY_SECONDS = 30.0


class ClaudeCommandMixin(BridgeShell):
    """The commands and calls only Claude has: steer, answers, abort.

    Split out of ``ClaudeCodeBridge`` (TASK-555); composed back via
    inheritance so ``self.*`` state and sibling-mixin methods resolve
    on the assembled instance.
    """

    HARNESS = "claude-code"
    GROUP_START_ID = "0"
    PRIVATE_HOME = "claude"

    def _command_handlers(self) -> dict:
        return {
            **super()._command_handlers(),
            "chat.steer": self._handle_steer,
            "chat.tool_result": self._handle_tool_result,
            # TASK-292: the user approved a gated tool. Store a one-shot allow
            # so the re-issued call on the continuation turn sails through.
            "approval.grant": self._handle_approval_grant,
            gone.ACTION: self._handle_gone,
        }

    def _on_listening(self, redis_url: str) -> None:
        self.approvals.listen_for_reloads(redis_url)
        self._forget_task = asyncio.create_task(self._forget_deleted_bots(self._redis))

    def _chat_files(self):
        return chain(claude_home_files(Path.home() / ".claude"), claude_files(workspace_copies()))

    def _delete_chats(self, ids: frozenset[str]) -> None:
        super()._delete_chats(ids)
        if self.workspace is not None:
            self.workspace.forget_chats(ids)

    def _chats_deleted(self, ids: frozenset[str]) -> bool:
        return self.workspace is None or self.workspace.forgot_chats(ids)

    async def _handle_gone(self, fields: dict, msg_id: str, async_redis) -> None:
        await self._ack(async_redis, msg_id)  # a restart looks again by itself
        await self._forget_deleted_bots(async_redis)

    async def _forget_deleted_bots(self, async_redis) -> None:
        """Delete the files of the bots the app says were deleted (TASK-5002)."""
        if self.workspace is None:
            return
        async with self._forgetting:  # one at a time, so an earlier list is never saved last
            while True:
                try:
                    if (said := await async_redis.get(gone.KEY)) is not None:
                        await asyncio.to_thread(self.workspace.forget, gone.load(said))
                    return
                except Exception:
                    logger.exception("A deleted bot's files are still here")
                    await asyncio.sleep(_GONE_RETRY_SECONDS)

    async def _handle_approval_grant(self, fields: dict, msg_id: str, async_redis) -> None:
        """Store a one-shot allow from an approval.grant command, then ACK."""
        try:
            grant_key = (fields.get("grant_key") or "").strip()
            ttl = float(fields.get("ttl_seconds") or "600")
            if grant_key:
                self.approvals.grant(
                    grant_key, ttl,
                    session_key=(fields.get("session_key") or "").strip(),
                    request_id=(fields.get("request_id") or "").strip(),
                )
        except Exception:
            logger.exception("Failed to handle approval.grant")
        finally:
            await self._ack(async_redis, msg_id)

    async def _handle_steer(
        self, fields: dict, msg_id: str, async_redis,
    ) -> None:
        """Steer one active Claude SDK run in place.

        ``priority`` ``next`` queues at the next tool boundary; explicit
        ``now`` interrupts running tools. Escalation atomically cancels an
        already-queued user message before replacing it with an interrupt.
        """
        request_id = (fields.get("request_id") or "").strip()
        session_key = (fields.get("session_key") or "").strip()
        message = (fields.get("message") or "").strip()
        priority = (fields.get("priority") or "next").strip().lower()
        escalate = fields.get("escalate") == "1" or fields.get("steer_action") == "escalate"
        cancel = fields.get("steer_action") == "cancel"
        try:
            if not session_key:
                raise ValueError("chat.steer requires session_key")
            if not (escalate or cancel) and not message:
                raise ValueError("chat.steer requires message")
            if escalate and cancel:
                raise ValueError("chat.steer cannot escalate and cancel together")
            active_run = self._session_queue.get_active_client(session_key)
            if active_run is None or not hasattr(active_run, "steer"):
                raise RuntimeError("no_active_run")
            active_request_id = getattr(active_run, "request_id", "")
            target_request_id = (fields.get("target_request_id") or "").strip()
            if target_request_id and target_request_id != active_request_id:
                raise RuntimeError("active_run_mismatch")

            message_id = (fields.get("message_id") or "").strip()
            admission: dict = {}
            if escalate or cancel:
                action = "escalation" if escalate else "cancellation"
                if message:
                    raise ValueError(f"chat.steer {action} must not include message")
                if not message_id or not target_request_id:
                    raise ValueError(f"chat.steer {action} requires message_id and target_request_id")
                method = "escalate" if escalate else "cancel_queued"
                if not hasattr(active_run, method):
                    raise RuntimeError(f"{action}_unsupported_sdk")
                if escalate:
                    # TASK-1300: the app-rendered interruption frame; the run
                    # fills in every command the sweep removes.
                    detail = await active_run.escalate(
                        message_id, interrupt_frame=fields.get(INTERRUPT_FRAME_FIELD) or None,
                    )
                else:
                    detail = await active_run.cancel_queued(message_id)
                    admission = {
                        TAKEN_BACK_FIELD: active_run.taken_back(message_id),
                        "joined_to": active_run.joined_to(message_id),
                    }
            else:
                # TASK-1300: app-rendered registry text, plus this RPC's id so
                # a lifecycle event names the delivery generation it settles.
                images = parse_steer_attachments(fields.get(ATTACHMENTS_FIELD))
                readmit = fields.get(READMIT_FIELD) or None
                admission = await active_run.steer(
                    message, priority=priority, message_id=message_id or None,
                    origin=(fields.get("origin") or "system").strip().lower(),
                    framed_message=fields.get(FRAMED_MESSAGE_FIELD) or None,
                    interrupt_item=fields.get(INTERRUPT_ITEM_FIELD) or None,
                    steer_rpc_id=request_id or None,
                    **({"images": images} if images else {}),
                    **({"readmit": readmit} if readmit else {}),
                    **({"user_authored": True} if fields.get(USER_AUTHORED_FIELD) == "1" else {}),
                    **({"join": fields[JOIN_FIELD]} if fields.get(JOIN_FIELD) else {}),
                    **({"next_frame": fields[NEXT_FRAME_FIELD]} if fields.get(NEXT_FRAME_FIELD) else {}),
                    **({"spoken": True} if fields.get(SPOKEN_FIELD) == "1" else {}),
                ) or {}
                detail = "steered"
            # A steer adds a separate user message to this run; it does not
            # change the originating turn's trigger. All run events (including
            # tools and terminal usage) retain that canonical owner.
            logger.info(
                "chat.steer accepted: session=%s active_request=%s priority=%s chars=%d",
                session_key,
                active_request_id or "?",
                priority,
                len(message),
            )
            if request_id:
                self._publisher.publish_rpc_result(
                    request_id,
                    {
                        "ok": True,
                        "detail": detail,
                        "active_request_id": active_request_id or None,
                        "can_escalate": (
                            not escalate and not cancel
                            and "interrupt_cancel_queued_v1" in getattr(active_run, "_cli_capabilities", set())
                        ),
                        "can_cancel": not escalate and not cancel and hasattr(active_run, "cancel_queued"),
                        **admission,
                    },
                )
        except Exception as exc:
            logger.warning(
                "chat.steer failed: session=%s request=%s error=%s",
                session_key,
                request_id,
                exc,
            )
            if request_id:
                self._publisher.publish_rpc_result(
                    request_id,
                    {"ok": False, "error": str(exc)},
                )
        finally:
            await self._ack(async_redis, msg_id)

    async def _handle_tool_result(
        self, fields: dict, msg_id: str, async_redis,
    ) -> None:
        """Resolve a live AskUserQuestion without taking the session send lock."""
        tool_use_id = (fields.get("tool_use_id") or "").strip()
        entry = self._pending_question_futures.get(tool_use_id)
        if entry:
            session_key, future = entry
            if fields.get("session_key") == session_key and not future.done():
                # dict = native answers (allow); str = deny text (dismissal).
                answers = None
                if fields.get("answers_json"):
                    try:
                        answers = json.loads(fields["answers_json"])
                    except (TypeError, ValueError):
                        logger.warning("Invalid answers_json for tool_use_id=%s", tool_use_id)
                future.set_result(
                    answers if isinstance(answers, dict) and answers
                    else fields.get("result", "")
                )
        await self._ack(async_redis, msg_id)

    async def _abort_request(self, session_key: str, target_request_id: str) -> tuple[AbortState, str]:
        """Cancel exactly ``target_request_id``; :func:`answer_abort` replies.

        TASK-1232 P4: the abort never disconnects the client itself. The
        cancelled send owns one bounded teardown (``run_teardown``); the reply
        waits for its outcome, up to ``ABORT_TEARDOWN_BOUND_S``, and carries it
        in ``detail`` so the app's ``user_stop`` audit records whether the CLI
        is confirmed gone.
        """
        # Look up this request's teardown before yielding; a successor may own
        # the session by the time the teardown finishes. The cancel itself is
        # by request id, so the stop sweep's await below cannot retarget it.
        teardown = self._run_teardowns.get(target_request_id)
        self.proxy.cancel(target_request_id)
        # TASK-3406: withdraw this run's queued user steers first, so one the
        # CLI proves never started runs as the next turn, not "uncertain".
        run = self._session_queue.get_active_client(session_key)
        sweep = getattr(run, "sweep_for_stop", None)
        if sweep is not None and getattr(run, "request_id", None) == target_request_id:
            try:
                await asyncio.wait_for(sweep(), STOP_SWEEP_BOUND_S)
            except Exception:
                logger.exception("stop sweep failed: session=%s request=%s", session_key, target_request_id)
        cancelled = self._session_queue.stop_request(session_key, target_request_id)
        if not cancelled:
            self.proxy.clear_cancel(target_request_id)
            detail = "no_active_task"
        elif teardown is None:
            # Cancelled before the SDK client existed: nothing to tear down.
            detail = "task_cancelled"
        else:
            outcome = await teardown.wait(ABORT_TEARDOWN_BOUND_S)
            detail = "task_cancelled," + (
                outcome.detail() if outcome is not None else "teardown:pending"
            )
        logger.info("chat.abort: session=%s detail=%s", session_key, detail)
        if not cancelled:
            return AbortState.TOMBSTONED, detail
        return AbortState.CANCELLED, detail
