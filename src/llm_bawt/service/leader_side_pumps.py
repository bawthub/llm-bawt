"""Leader-only side work driven by each dispatcher sweep (TASK-1327 step 0).

The delivery dispatcher's job is claiming and running deliveries. Everything
else its leader does on the same cadence lives here: new-session receipts and
their outbox, Nextcloud Talk replies, the quiesce control producer and the
cancelled-delivery sender notices (TASK-1327) and the approver notices
(TASK-1661). A sweep calls
``start_pass`` and never waits for it; ``stop`` tears the work down before leadership is released.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

Emit = Callable[[Any], Awaitable[None]]

# Never later than the dispatcher's own sweep would come round anyway.
CONTROL_RECHECK_CAP_SECONDS = 15.0

# Of the app's 8 s to shut down; claims are still released after this wait.
BRIDGE_PASS_STOP_SECONDS = 3.0


class LeaderSidePumps:
    """Single owner of the dispatcher leader's non-claim pumps."""

    def __init__(self, service: Any, store: Any, *, talk_replies: Any = None,
                 quiesce_control: Any = None, cancel_notices: Any = None,
                 approver_notices: Any = None, quiesce_escalation: Any = None,
                 failure_notices: Any = None, quiesce_aborts: Any = None) -> None:
        self.service = service
        self.quiesce_aborts = quiesce_aborts
        self.store = store
        self.talk_replies = talk_replies
        self.quiesce_control = quiesce_control
        self.quiesce_escalation = quiesce_escalation
        self.cancel_notices = cancel_notices
        self.failure_notices = failure_notices
        self.approver_notices = approver_notices
        self.pass_task: asyncio.Task | None = None
        self._pass_again = False
        self.talk_reply_task: asyncio.Task | None = None
        self.quiesce_bridge_task: asyncio.Task | None = None
        self._new_session_outbox = None
        self._control_recheck: asyncio.TimerHandle | None = None

    @classmethod
    def build(cls, service: Any, store: Any) -> "LeaderSidePumps":
        from .approval_fanout import ApprovalFanoutPump
        from ..delivery.cancel_notice import CancelNoticePump
        from ..delivery.failure_notice import FailureNoticePump
        from .quiesce_control import build_producer
        from .quiesce_escalation import build_aborter, build_escalator
        from .talk_reply_outbox import TalkReplyOutbox

        engine = store.engine
        return cls(
            service, store,
            talk_replies=TalkReplyOutbox(engine) if engine is not None else None,
            # TASK-1431 S3: link each quiesce-held running run to its control row.
            quiesce_control=build_producer(store),
            # TASK-1748: interrupt a held run whose control sat behind a long tool.
            quiesce_escalation=build_escalator(store),
            # TASK-3045: stop a holdout that never drains, so the op goes ahead.
            quiesce_aborts=build_aborter(store),
            cancel_notices=CancelNoticePump(store) if engine is not None else None,
            failure_notices=FailureNoticePump(store) if engine is not None else None,
            approver_notices=ApprovalFanoutPump(store) if engine is not None else None,
        )

    def start_pass(self, emit: Emit) -> None:
        """Run one sweep's side work beside the sweep, so claims never wait for it.

        A sweep that comes while a pass runs gets one more pass after it.
        """
        self._pass_again = True
        if self.pass_task is None or self.pass_task.done():
            self.pass_task = asyncio.create_task(self._passes(emit), name="leader-side-pass")

    async def _passes(self, emit: Emit) -> None:
        while self._pass_again:
            self._pass_again = False
            try:
                await self.run_pass(emit)
            except Exception:  # the next sweep, at most one interval away, retries
                logger.exception("Leader side pass failed")

    async def run_pass(self, emit: Emit) -> None:
        """One pass over every pump."""
        if getattr(self.store, "engine", None) is not None:
            try:
                await self._settle_session_receipts(emit)
            except Exception:  # retained in the DB; the next pass retries
                logger.exception("Session receipt pass failed")
        if self.talk_replies is not None and (self.talk_reply_task is None or self.talk_reply_task.done()):
            self.talk_reply_task = asyncio.create_task(
                self.talk_replies.drain(self.store, self.service._turn_log_store),
                name="talk-reply-drain",
            )
            self.talk_reply_task.add_done_callback(_talk_reply_done)
        if self.quiesce_control is not None:
            await self._produce_controls()
        if ((self.quiesce_escalation is not None or self.quiesce_aborts is not None)
                and (self.quiesce_bridge_task is None or self.quiesce_bridge_task.done())):
            # Its own task: a slow or dead bridge takes seconds per bot to
            # answer, and the sweep must stay free to claim everyone's messages.
            self.quiesce_bridge_task = asyncio.create_task(self._press_held_runs(), name="quiesce-bridge-pass")
        if self.cancel_notices is not None:
            await self._send_notices(emit, self.cancel_notices)
        if self.failure_notices is not None:
            try:
                await self._send_notices(emit, self.failure_notices)
            except Exception:  # retained canonical state is retried on the next sweep
                logger.warning("Failure notice pass deferred")
        if getattr(self.store, "engine", None) is not None:
            # TASK-2836: redo a quota follow-up enqueue or digest write that a
            # crash after the terminal commit lost, or whose exit proof was late.
            from .quota_fallback_reconcile import QuotaFallbackReconcile

            try:
                await asyncio.to_thread(QuotaFallbackReconcile(self.service).run_pass)
            except Exception:
                logger.warning("Quota fallback reconcile pass deferred")
        if self.approver_notices is not None:
            try:
                await self._send_notices(emit, self.approver_notices)
            except Exception:  # new pump (TASK-1661): never fails the sweep
                logger.exception("Approver notice pass failed")

    async def _produce_controls(self) -> None:
        """Link held runs to control rows; wake the dispatcher for what needs it.

        A new row is claimed at once. An unpinned member, or a control row
        backing off, gets one timed wake (never later than the sweep), so a
        retry keeps its own cadence without a task of its own. A failed pass
        is logged and retried on the next sweep; it never skips the pumps
        after it.
        """
        try:
            result = await asyncio.to_thread(self.quiesce_control.run_pass)
        except Exception:
            logger.exception("Quiesce control producer pass failed")
            return
        dispatcher = getattr(self.service, "_inter_bot_dispatcher", None)
        if dispatcher is None:
            return
        if result.enqueued:
            dispatcher.wake()
        if result.retry_in is not None:
            self._cancel_control_recheck()
            delay = min(max(result.retry_in, 0.5), CONTROL_RECHECK_CAP_SECONDS)
            self._control_recheck = asyncio.get_running_loop().call_later(delay, dispatcher.wake)

    async def _press_held_runs(self) -> None:
        """Interrupt held runs behind a stuck control, then stop the holdouts.
        A failed pass is logged and retried on a later sweep."""
        if self.quiesce_escalation is not None:
            from ..agent_backends.agent_bridge import get_agent_subscriber

            try:
                await self.quiesce_escalation.run_pass(get_agent_subscriber())
            except Exception:
                logger.exception("Quiesce escalation pass failed")
        if self.quiesce_aborts is not None:
            try:
                await self.quiesce_aborts.run_pass(self.service)
            except Exception:
                logger.exception("Quiesce holdout abort pass failed")

    def _cancel_control_recheck(self) -> None:
        handle, self._control_recheck = self._control_recheck, None
        if handle is not None:
            handle.cancel()

    async def _send_notices(self, emit: Emit, pump: Any) -> None:
        """Run one notice pump and announce the deliveries it enqueued."""
        notices = (await asyncio.to_thread(pump.run_pass)).notified
        for notice in notices:
            await emit(notice)
        dispatcher = getattr(self.service, "_inter_bot_dispatcher", None)
        if notices and dispatcher is not None:
            dispatcher.wake()  # claim the new notices now, not on the next interval

    async def _settle_session_receipts(self, emit: Emit) -> None:
        from .session_lifecycle.outbox import NewSessionOutbox
        from .session_lifecycle.recovery import NewSessionRecovery

        engine = self.store.engine
        for delivery in await asyncio.to_thread(NewSessionRecovery.reconcile_receipts, engine):
            await emit(delivery)
        if self._new_session_outbox is None:
            self._new_session_outbox = NewSessionOutbox(engine)
        await self._new_session_outbox.drain(getattr(self.service, "_redis_subscriber", None))

    def running_tasks(self) -> list[asyncio.Task]:
        """Tasks the dispatcher cancels with its own workers on stop."""
        return [task for task in (self.pass_task, self.talk_reply_task)
                if task is not None and not task.done()]

    async def stop(self) -> None:
        """Stop what this owns itself (the caller cancels ``running_tasks``).

        A held bot is stamped before its only Stop is sent, and a stamped bot
        is never tried again, so a pass under way gets time to send it.
        """
        self._cancel_control_recheck()
        if self.quiesce_bridge_task is not None:
            with contextlib.suppress(TimeoutError):  # it ends cancelled
                await asyncio.wait_for(self.quiesce_bridge_task, BRIDGE_PASS_STOP_SECONDS)


def _talk_reply_done(task: asyncio.Task) -> None:
    if not task.cancelled() and task.exception():
        logger.error("Talk reply sweep failed", exc_info=task.exception())
