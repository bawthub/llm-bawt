"""The Claude bridge's ``chat.send``: queue the turn, run it, report its end."""

from __future__ import annotations

import asyncio
import logging

from claude_agent_sdk import ClaudeSDKClient

from agent_bridge.abort_contract import HOST_SHUTDOWN
from agent_bridge.events import AgentEventKind
from agent_bridge.private_home import files_root
from agent_bridge.run_contract import UNATTEMPTED
from agent_bridge.turn_files import prepare_turn_files, with_note

from .run_terminal import RunTerminalLatch
from .send_admission import ClaudeSendAdmissionMixin
from .send_preflight import SendPreflight
from .send_result import ClaudeResultMixin
from .send_retry import TurnRetry
from .send_stream import ClaudeStreamMixin
from .send_turn import SendTurn
from .send_usage import ClaudeUsageMixin

logger = logging.getLogger("claude_code_bridge.bridge")


class ClaudeSendMixin(
    ClaudeSendAdmissionMixin, ClaudeStreamMixin, ClaudeUsageMixin, ClaudeResultMixin,
):
    """Claude agent send-path (TASK-555 quarantine; see TASK-622-style follow-up).

    Split out of ``ClaudeCodeBridge`` (TASK-555); composed back via
    inheritance so ``self.*`` state and sibling-mixin methods resolve
    on the assembled instance.
    """

    async def _run_send(
        self, preflight: SendPreflight, msg_id: str, async_redis,
        terminal: RunTerminalLatch,
    ) -> None:
        """Run one admitted, preflighted send (``_handle_send`` admits it).

        ``_handle_send`` publishes the run's ``done`` through ``terminal``
        after this returns; this records each SDK client's teardown on it, and
        publishes early only for a host shutdown (TASK-1233).
        """
        req = preflight.request
        request_id, session_key = req.request_id, req.session_key

        turn: SendTurn | None = None
        queue_seq = 0
        early_cancel_published = False

        async def _publish_early_cancel() -> None:
            nonlocal early_cancel_published
            if early_cancel_published or (turn is not None and turn.terminal_published):
                return
            early_cancel_published = True
            await self._publish_request_cancelled(
                request_id, session_key, queue_seq + 1, msg_id, async_redis,
            )

        def _publish_queue_heartbeat() -> None:
            nonlocal queue_seq
            queue_seq += 1
            self._publish_event(
                request_id,
                session_key,
                queue_seq,
                kind=AgentEventKind.SYSTEM_NOTE,
                extra_raw={"turn_health": {"phase": "queued"}},
            )

        if self._session_queue.is_busy(session_key):
            logger.info(
                "Session %s busy — queuing send request_id=%s",
                session_key, request_id,
            )

        async with self._session_queue.active(
            session_key,
            on_wait=_publish_queue_heartbeat,
            on_cancel=_publish_early_cancel,
            request_id=request_id,
        ):
            logger.info(
                "Handling send: request_id=%s session=%s model=%s system_prompt=%s msg=%d chars",
                request_id, session_key, req.model,
                f"{len(req.system_prompt)} chars" if req.system_prompt else "none",
                len(preflight.message),
            )
            # TASK-3368: every attachment is saved for the agent's file tools;
            # only images go to the model inline, the rest is just a path.
            attachments, files_note = await prepare_turn_files(
                req.attachments, request_id,
                files_root("claude", req.bot_slug, req.private_session))
            turn = SendTurn(self, req, with_note(preflight.message, files_note), attachments)
            try:
                await turn.open(reset=preflight.reset_requested)
                aborted = await self._run_attempts(turn, terminal)
                logger.info(
                    "Send %s: request_id=%s session=%s",
                    "aborted via chat.abort" if aborted else "completed",
                    request_id, session_key,
                )
            except asyncio.CancelledError:
                # Also cover cancellation during setup, before the SDK loop exists.
                await _publish_early_cancel()
                raise
            except Exception as e:
                logger.exception("Send failed: request_id=%s", request_id)
                turn.publish_failure(e)
            finally:
                await self._ack(async_redis, msg_id)

    async def _run_attempts(self, turn: SendTurn, terminal: RunTerminalLatch) -> bool:
        """Run the CLI until an attempt ends the turn; True if it was stopped."""
        retry = TurnRetry(turn)
        while True:
            attempt = await retry.next_attempt()
            try:
                await retry.checkpoint(attempt)
                await attempt.run(ClaudeSDKClient(options=attempt.options))
                return attempt.aborted
            except asyncio.CancelledError:
                logger.info(
                    "Send cancelled via task.cancel: request_id=%s session=%s",
                    turn.request_id, turn.session_key,
                )
                try:
                    attempt.publish_aborted()
                except Exception:
                    logger.debug("Failed to publish ASSISTANT_DONE on cancel", exc_info=True)
                turn.terminal_published = True
                if self._session_queue.cancel_cause(
                    turn.session_key, turn.request_id,
                ) == HOST_SHUTDOWN:
                    # Publish before the teardown below: the bridge's
                    # stop must fit its grace (run_terminal.py).
                    terminal.publish(UNATTEMPTED)
                raise
            except Exception as e:
                if turn.cancelled:
                    logger.info(
                        "Abort teardown surfaced %r; treating as abort: session=%s",
                        e, turn.session_key,
                    )
                    attempt.publish_aborted()
                    return True
                turn.interrupted_usage = attempt.interrupted_usage()
                if not await retry.allows(e, attempt):
                    raise
            finally:
                await attempt.close(terminal)
