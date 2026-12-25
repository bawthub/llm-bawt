"""Request-scope admission for one Claude bridge send (TASK-1232 P2).

A ``chat.send`` registers its task with the session queue at receipt,
synchronously and before any await, so a ``chat.abort`` for the same request
either cancels it or, if the abort was read first, leaves a tombstone that
refuses the send here. Nothing a send does (``/new`` reset, seed, the run
itself) happens outside that registration. Exactly one terminal event is
published per request:

* refused (tombstoned): the cancelled terminal, published here, with the
  ``done`` teardown from :meth:`SessionQueue.refusal_teardown`;
* Stopped during preflight: the cancelled terminal, published here, unless
  preflight already published its own terminal;
* Stopped or finished after preflight: :meth:`_run_send` owns the terminal,
  as before.

Run contract (TASK-1233): an accepted send publishes ``RUN_ACCEPTED`` here,
and its one ``done`` sentinel is published here too, through a
:class:`~claude_code_bridge.run_terminal.RunTerminalLatch`, after
:meth:`_run_send` (including its run teardown) has finished. Only a host
shutdown publishes earlier, from inside :meth:`_run_send`.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass

from agent_bridge.abort_contract import aborted_terminal_raw
from agent_bridge.events import AgentEventKind
from agent_bridge.session_queue import Admission

from .run_terminal import RunTerminalLatch
from .send_preflight import prepare_parsed_send
from agent_bridge.chat_command import ChatSendCommand

logger = logging.getLogger("claude_code_bridge.bridge")


@dataclass(slots=True)
class PreflightScope:
    """Whether preflight already published this request's terminal events."""

    terminal_published: bool = False


class ClaudeSendAdmissionMixin:
    """Owns ``_handle_send``: admission, preflight, then :meth:`_run_send`."""

    async def _handle_send(self, fields: dict, msg_id: str, async_redis) -> None:
        request = ChatSendCommand.from_fields(fields)
        if not request.request_id or not request.message:
            logger.warning("Invalid send command: missing request_id or message")
            await self._ack(async_redis, msg_id)
            return
        session_key, request_id = request.session_key, request.request_id
        # No await before accept(): see the module docstring.
        admission = self._session_queue.accept(session_key, request_id)
        if admission is Admission.TOMBSTONED:
            logger.info(
                "Refusing stopped send: request_id=%s session=%s", request_id, session_key,
            )
            if request.trigger_message_id:
                # Stamp the terminal like any other.
                self._trigger_message_ids[request_id] = request.trigger_message_id
            await self._publish_request_cancelled(
                request_id, session_key, 1, msg_id, async_redis,
            )
            if request_id not in self._run_terminals:
                # A redelivery can arrive while the stopped run is still
                # tearing down; that run forgets its own state.
                await self._forget_request(request_id)
            self._publisher.publish_run_done(
                request_id, teardown=self._session_queue.refusal_teardown(session_key, request_id),
            )
            return
        if admission is Admission.DUPLICATE:
            logger.warning(
                "Dropping duplicate send for a live request: request_id=%s session=%s",
                request_id, session_key,
            )
            await self._ack(async_redis, msg_id)
            return
        self._publisher.publish_run_accepted(request_id, session_key)
        terminal = RunTerminalLatch(
            self._publisher, request_id, owner=asyncio.current_task(),
            before_done=self._release_final_event,
        )
        self._run_terminals[request_id] = terminal
        cancelled = False
        try:
            scope = PreflightScope()
            try:
                preflight = await prepare_parsed_send(
                    self, request, msg_id, async_redis, scope=scope,
                )
            except asyncio.CancelledError:
                if not scope.terminal_published:
                    await self._publish_request_cancelled(
                        request_id, session_key, 1, msg_id, async_redis,
                    )
                raise
            except Exception as exc:
                # TASK-1255: a preflight failure (bad structured reset, failed
                # /new seed) must still leave an error event and an xack, not
                # a silent empty terminal and a stranded PEL entry.
                if scope.terminal_published:
                    raise
                logger.exception("Send preflight failed: request_id=%s", request_id)
                self._publish_event(
                    request_id, session_key, 1,
                    kind=AgentEventKind.ERROR, text=f"Claude Code bridge: {exc}",
                )
                scope.terminal_published = True
                await self._ack(async_redis, msg_id)
                return
            if preflight is None:
                return
            await self._run_send(preflight, msg_id, async_redis, terminal)
        except asyncio.CancelledError:
            cancelled = True
            raise
        finally:
            try:
                await self._forget_request(request_id)
            finally:
                report = terminal.report(
                    phase=self._session_queue.request_phase(session_key, request_id),
                    cancelled=cancelled,
                )
                self._session_queue.release(session_key, request_id)
                terminal.publish(report)
                if self._run_terminals.get(request_id) is terminal:
                    del self._run_terminals[request_id]

    async def _forget_request(self, request_id: str) -> None:
        """Drop everything the bridge keeps per request, however the send ended.

        The one cleanup list: a new request-keyed dict is added here. Returns
        once the request's queued events are out, so ``done`` follows them.
        """
        self._clear_proxy_sampling_cancel(request_id)
        for state in (
            self._trigger_message_ids,
            self._proxy_request_sessions,
            self._proxy_tool_errors,
            self._proxy_reported_costs,
            self._proxy_egress_seq,
            self._turn_phase_trackers,
        ):
            state.pop(request_id, None)
        await self._end_changed_file_request(request_id)

    async def _publish_request_cancelled(
        self, request_id: str, session_key: str, seq: int, msg_id: str, async_redis,
    ) -> None:
        """Publish the cancelled terminal event and xack.

        The ``done`` sentinel is ``_handle_send``'s (TASK-1233).
        """
        self._publish_event(
            request_id, session_key, seq,
            kind=AgentEventKind.ASSISTANT_DONE, text="",
            # TASK-1231B: a host-shutdown cancel is stamped so the app can
            # retry it; an abort/cancel keeps the historical shape.
            extra_raw=aborted_terminal_raw(
                self._session_queue.cancel_cause(session_key, request_id)
            ),
        )
        await self._ack(async_redis, msg_id)


__all__ = ["ClaudeSendAdmissionMixin", "PreflightScope"]
