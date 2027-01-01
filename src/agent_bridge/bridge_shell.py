"""The part of an agent bridge that isn't its model: reading commands from Redis.

Claude Code, Codex and the local-model bridge all run this one shell. A bridge
sets :attr:`BridgeShell.HARNESS`, writes its own ``_handle_send``, and adds any
commands or calls only it understands in ``_command_handlers`` and
``_rpc_handlers``. The shell needs ``_publisher``, ``_session_queue`` and
``_backend_name`` on the assembled bridge.
"""
from __future__ import annotations

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterable
from functools import cached_property
from pathlib import Path
from typing import Any

from . import deleted_chats
from .abort_contract import AbortState
from .abort_rpc import answer_abort, cancel_request_handler
from .consumer_group import GroupReader, ack_command
from .consumer_liveness import BACKEND_GROUPS
from .houses import HouseSlot, gate_send, house_from_env, is_recycle, open_private, start_recycle
from .logfmt import log_context
from .ping import PING_METHOD, answer_ping
from .private_home import end_from_command, reset_all, sweep_forever
from .publisher import COMMANDS_STREAM, READ_TIMEOUT_S
from .run_status import RUN_STATUS_METHOD, answer_run_status, queue_run_state
from .turn_files import sweep_all
from .user_scope import session_bot

logger = logging.getLogger(__name__)

CONSUMER_NAME = "worker-0"
STARTUP_RETRY_S = 2
STARTUP_RETRY_MAX_S = 30

CommandHandler = Callable[[dict, str, Any], Awaitable[None]]
RpcHandler = Callable[[str, dict], Awaitable[dict | None]]


async def wait_for_shutdown(bridge_task: asyncio.Task, shutdown_event: asyncio.Event) -> None:
    """A dead consumer must terminate the process, not just its background task."""
    shutdown_task = asyncio.create_task(shutdown_event.wait())
    try:
        done, _ = await asyncio.wait(
            (bridge_task, shutdown_task), return_when=asyncio.FIRST_COMPLETED,
        )
        if bridge_task in done:
            if not bridge_task.cancelled():
                bridge_task.result()
            raise RuntimeError("Bridge command supervisor exited unexpectedly")
    finally:
        shutdown_task.cancel()
        await asyncio.gather(shutdown_task, return_exceptions=True)


class BridgeShell:
    """Command listener, remote calls and lifecycle shared by every bridge."""

    #: The harness this bridge runs; names its consumer group.
    HARNESS: str
    #: Where a brand-new consumer group starts: ``"$"`` skips commands written
    #: before this bridge existed. An established group keeps its own position.
    GROUP_START_ID = "$"
    #: Holds a house lease, or publishes the mansion's versions (:mod:`.houses`).
    HOUSED = True
    #: Harness home kind for private sessions (:mod:`.private_home`).
    PRIVATE_HOME: str | None = None

    _command_task: asyncio.Task | None = None
    _command_ready = False
    #: The one shutdown in progress, for a bridge that shares it between callers.
    _stopping: asyncio.Future | None = None
    _house_slot: HouseSlot | None = None

    @cached_property
    def _forgetting_chats(self) -> asyncio.Lock:
        return asyncio.Lock()

    # ----- What a bridge adds ---------------------------------------------

    def _command_handlers(self) -> dict[str, CommandHandler]:
        """Command action -> handler. Each handler acks its own command."""
        return {"chat.send": self._handle_send, "rpc.call": self._handle_rpc}

    def _rpc_handlers(self) -> dict[str, RpcHandler]:
        """RPC method -> ``(rpc id, params)`` handler; ``None`` sends no reply."""
        return {
            "chat.abort": self._rpc_abort,
            RUN_STATUS_METHOD: self._rpc_run_status,
            PING_METHOD: self._rpc_ping,
        }

    def _on_listening(self, redis_url: str) -> None:
        """Called once the listener is reading commands."""

    def _chat_files(self) -> Iterable[tuple[str, Path]]:
        """``(harness session id, file)`` for every chat transcript this bridge keeps."""
        return ()

    def _delete_chats(self, ids: frozenset[str]) -> None:
        if count := deleted_chats.delete(self._chat_files(), ids):
            logger.info("deleted %d transcript files of deleted chats", count)

    def _chats_deleted(self, ids: frozenset[str]) -> bool:
        """Whether whoever else keeps copies for this bridge has deleted them too."""
        return True

    async def _forget_chats(self, async_redis: Any) -> None:
        """Delete the transcripts of the chats the app says were deleted, and say so (TASK-4766)."""
        if self._house_slot is not None and self._house_slot.is_house:
            return  # the mansion's bridge has the same files
        done: frozenset[str] = frozenset()
        async with self._forgetting_chats:  # one at a time, so an earlier list is never saved last
            while True:
                try:
                    # Read again every time: more may have been deleted while this waited.
                    ids = frozenset(await async_redis.smembers(deleted_chats.KEY))
                    if ids != done:
                        await asyncio.to_thread(self._delete_chats, ids)
                        done = ids
                    if not ids:
                        return
                    if self._chats_deleted(ids):
                        await async_redis.sadd(deleted_chats.deleted_key(self.HARNESS), *ids)
                        return
                    await asyncio.sleep(deleted_chats.ASK_SECONDS)
                except Exception:
                    logger.exception("A deleted chat's transcript is still here")
                    await asyncio.sleep(deleted_chats.RETRY_SECONDS)

    # ----- Lifecycle ------------------------------------------------------

    @property
    def backend_name(self) -> str:
        return self._backend_name

    @property
    def command_consumer_ready(self) -> bool:
        task = self._command_task
        return bool(
            self._command_ready
            and task is not None and not task.done()
            and self._stopping is None
        )

    async def start(self) -> None:
        self._command_ready = False
        self._command_task = asyncio.create_task(self._command_listener())
        if self.PRIVATE_HOME is not None:
            # TASK-3002: no private session's harness home survives a restart.
            reset_all(self.PRIVATE_HOME)
            self._private_sweep_task = asyncio.create_task(
                sweep_forever(self.PRIVATE_HOME, also=sweep_all))
        logger.info("%s bridge started (backend=%s)", self.HARNESS, self._backend_name)

    async def run_forever(self) -> None:
        await self.start()
        try:
            await self._command_task
            raise RuntimeError("Command listener exited unexpectedly")
        finally:
            # A cancelled listener must not strand the process either. Normal
            # shutdown cancels this supervisor and is handled by __main__.
            await self.stop()

    # ----- Command listener -----------------------------------------------

    @property
    def _command_group(self) -> str:
        return BACKEND_GROUPS[self.HARNESS]

    async def _ack(self, redis: Any, msg_id: str) -> None:
        await ack_command(redis, COMMANDS_STREAM, self._command_group, msg_id)

    async def _command_listener(self) -> None:
        import redis.asyncio as aioredis

        # Reconnect from the publisher's original URL so auth, TLS and URL
        # options survive (TASK-2379).
        redis_url = self._publisher.redis_url
        async_redis = aioredis.from_url(
            redis_url, decode_responses=True, socket_timeout=READ_TIMEOUT_S, socket_connect_timeout=5,
        )
        self._command_ready = False
        try:
            await self._consume_commands(async_redis, redis_url)
        finally:
            self._command_ready = False
            await async_redis.aclose()

    async def _consume_commands(self, async_redis: Any, redis_url: str) -> None:
        reader = GroupReader(
            async_redis, self._command_group, CONSUMER_NAME, [COMMANDS_STREAM],
            initial_id=self.GROUP_START_ID,
        )
        # Configuration errors are fatal; transient Redis initialization errors
        # recover on this same client (also used by the house heartbeat).
        if self.HOUSED and self._house_slot is None:
            self._house_slot = HouseSlot(house_from_env(), self._backend_name, self._session_queue)
        slot = self._house_slot
        delay = STARTUP_RETRY_S
        while True:
            try:
                await async_redis.ping()
                await reader.ensure(strict=True)
                if slot is not None:
                    await slot.start(async_redis)
                break
            except Exception:
                logger.exception("Command listener startup failed; retrying in %ss", delay)
                await asyncio.sleep(delay)
                delay = min(delay * 2, STARTUP_RETRY_MAX_S)
        self._redis = async_redis
        self._command_ready = True
        logger.info("Command listener started on %s (group=%s)", COMMANDS_STREAM, self._command_group)
        self._on_listening(redis_url)
        self._forget_chats_task = asyncio.create_task(self._forget_chats(async_redis))

        while True:
            try:
                results = await reader.read(count=1, block=5000)
                if slot is not None:
                    await slot.listener_ok(async_redis, reader.recreations)
                self._command_ready = True
                for _stream, messages in results:
                    for msg_id, fields in messages:
                        await self._dispatch_command(fields, msg_id, async_redis)
            except Exception:
                self._command_ready = False
                if slot is not None:
                    slot.listener_failed()
                logger.exception("Command listener error")
                await asyncio.sleep(2)

    async def _dispatch_command(self, fields: dict, msg_id: str, async_redis: Any) -> None:
        """Route one command. Every group reads every command, so anything not
        for this backend is acked and dropped here."""
        # TASK-3002: ending a private home is addressed to every bridge.
        if self.PRIVATE_HOME is not None and await end_from_command(self.PRIVATE_HOME, fields):
            await self._ack(async_redis, msg_id)
            return
        if fields.get("action") == deleted_chats.ACTION:  # also for every bridge
            await self._ack(async_redis, msg_id)  # a restart looks again by itself
            self._forget_chats_task = asyncio.create_task(self._forget_chats(async_redis))
            return
        slot = self._house_slot
        if is_recycle(slot, fields):
            # TASK-2080: drain, then exit for a fresh container.
            start_recycle(slot, fields, msg_id, async_redis, group=self._command_group)
            return
        action = fields.get("action", "")
        handler = self._command_handlers().get(action)
        if handler is None or (fields.get("backend") or "").strip() != self._backend_name:
            await self._ack(async_redis, msg_id)
            return
        session_key = fields.get("session_key", "")
        # The handler's task copies these, so every line it logs carries them.
        with log_context(
            req=fields.get("target_request_id") or fields.get("request_id"),
            bot=fields.get("bot_id") or session_bot(session_key), session=session_key,
        ):
            if action == "chat.send" and not await gate_send(
                slot, fields, msg_id, async_redis,
                group=self._command_group, publisher=self._publisher,
            ):
                return
            # TASK-4030: the answer to a private session's question.
            if action == "chat.tool_result" and not await open_private(slot, fields, msg_id, async_redis):
                await self._ack(async_redis, msg_id)
                return
            # Its own task, never under the session lock: a steer or an answer has
            # to reach the send that is holding that lock.
            asyncio.create_task(handler(fields, msg_id, async_redis))

    # ----- Remote calls ---------------------------------------------------

    async def _handle_rpc(self, fields: dict, msg_id: str, async_redis: Any) -> None:
        """Answer one ``rpc.call`` addressed to this backend.

        A call for another backend gets no answer: ``send_rpc`` takes the first
        reply, so answering would race the owner's.
        """
        if (fields.get("backend") or "").strip() != self._backend_name:
            await self._ack(async_redis, msg_id)
            return
        request_id = fields.get("request_id", "")
        method = fields.get("method", "")
        params = fields.get("params", "{}")
        try:
            params = json.loads(params) if isinstance(params, str) else params
        except json.JSONDecodeError:
            params = {}
        if not isinstance(params, dict):
            params = {}
        try:
            handler = self._rpc_handlers().get(method)
            # An unknown method fails fast so the caller doesn't hang.
            reply = (await handler(request_id, params) if handler is not None
                     else {"ok": False, "error": f"unknown method: {method}"})
            if reply is not None:
                self._publisher.publish_rpc_result(request_id, reply)
        except Exception as e:
            logger.warning("RPC %s failed: %s", method, e)
            self._publisher.publish_rpc_result(request_id, {"ok": False, "error": str(e)})
        finally:
            await self._ack(async_redis, msg_id)

    async def _rpc_abort(self, _rpc_id: str, params: dict) -> dict:
        return await answer_abort(self._backend_name, params, self._abort_request)

    async def _rpc_run_status(self, _rpc_id: str, params: dict) -> dict:
        return answer_run_status(
            self._backend_name, params,
            lambda session_key, request_id: queue_run_state(
                self._session_queue, session_key, request_id),
        )

    async def _rpc_ping(self, rpc_id: str, params: dict) -> dict | None:
        """Readiness probe (TASK-1297). Answered on this live command consumer,
        outside every session lock: it proves the consumer that receives
        chat.send is reading, nothing more."""
        return answer_ping(self._backend_name, rpc_id, params)

    async def _abort_request(self, session_key: str, request_id: str) -> tuple[AbortState, str]:
        """``chat.abort`` for one request: cancel exactly that send."""
        return await cancel_request_handler(self._session_queue)(session_key, request_id)


__all__ = ["BridgeShell", "wait_for_shutdown"]
