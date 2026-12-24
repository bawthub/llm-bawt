"""One bridge drain owner per bot; active clients, not session send locks.

The app still owns idle turns. Input requires an attached run whose app-pinned
inbox capability was explicitly carried in its send command. Durable accepted
repair inventory may also start runless actors, which never authorize input.
"""
from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from agent_bridge.bridge_token import headers
from agent_bridge.publisher import INBOX_WAKE_CHANNEL

from .inbox_input import accept_inbox_input

log = logging.getLogger(__name__)

# Answers that say this body is wrong; sending it again can't help. An auth
# failure, timeout or rate limit is not about the body and keeps retrying.
_REFUSED = frozenset({400, 404, 409, 410, 413, 422})
_MAX_REFUSALS = 3


class InboxAPI:
    def __init__(self, base_url: str):
        self.base_url = base_url.rstrip("/")

    async def __call__(self, path: str, body: dict) -> dict:
        import httpx
        from agent_bridge.shared_tls import shared_tls

        async with httpx.AsyncClient(verify=shared_tls(), timeout=10) as client:
            response = await client.post(
                f"{self.base_url}/v1/internal/inbox{path}", json=body, headers=headers(),
            )
            response.raise_for_status()
            return response.json()


@dataclass(eq=False)
class InboxRun:
    bot_id: str
    user_id: str
    backend: str
    session_key: str
    run: Any
    trigger_message_id: str
    session_id: str

    def claim_body(self, owner: str) -> dict:
        return dict(
            bot_id=self.bot_id, user_id=self.user_id, backend=self.backend,
            session_key=self.session_key, request_id=self.run.request_id, claim_owner=owner,
        )

    def matches(self, evidence: dict) -> bool:
        binding = evidence.get("binding") or {}
        return all(binding.get(key) == value for key, value in {
            "bot_id": self.bot_id, "user_id": self.user_id, "backend": self.backend,
            "session_key": self.session_key, "request_id": self.run.request_id,
            "trigger_message_id": self.trigger_message_id, "session_id": self.session_id,
        }.items())


@dataclass
class BotInbox:
    runs: list[InboxRun] = field(default_factory=list)
    # None once settled: the id alone still blocks a second invocation.
    operations: dict[str, dict | None] = field(default_factory=dict)
    receipts: deque[dict] = field(default_factory=deque)
    releases: deque[dict] = field(default_factory=deque)
    repairs: dict[str, dict] = field(default_factory=dict)
    refusals: dict[tuple[str, str], int] = field(default_factory=dict)
    wake: asyncio.Event = field(default_factory=asyncio.Event)
    task: asyncio.Task | None = None


class InboxConsumer:
    def __init__(self, api, queue, *, owner: str, fallback_seconds: float = 30, backend: str = "claude-code"):
        self.api, self.queue, self.owner = api, queue, owner
        self.fallback_seconds = fallback_seconds
        self.backend = backend
        self.bots: dict[str, BotInbox] = {}
        self._listener_task: asyncio.Task | None = None
        self._resync_task: asyncio.Task | None = None
        self._resync_event = asyncio.Event()

    def wake(self, bot_id: str, *, discover: bool = False) -> None:
        """Only durable repair inventory may create an actor without a run."""
        if not discover and bot_id not in self.bots:
            return
        inbox = self.bots.setdefault(bot_id, BotInbox())
        inbox.wake.set()
        if inbox.task is None or inbox.task.done():
            inbox.task = asyncio.create_task(self._run(bot_id), name=f"inbox:{bot_id}")

    async def resync(self) -> None:
        for bot_id in list(self.bots):
            self.wake(bot_id)
        after = ""
        while True:
            page = await self.api("/inventory", {"backend": self.backend, "after": after, "limit": 100})
            for bot_id in page["bot_ids"]:
                self.wake(bot_id, discover=True)
            following = page.get("after")
            if following is None:
                return
            # The database's collation, not Python's string ordering, owns
            # keyset progression. Reject a stuck cursor without reordering it.
            if not isinstance(following, str) or following == after:
                raise ValueError("Inbox inventory cursor did not advance")
            after = following

    def start(self, redis_url: str) -> None:
        if self._resync_task is None or self._resync_task.done():
            self._resync_task = asyncio.create_task(self._resync_loop(), name="inbox:inventory")
        if self._listener_task is None or self._listener_task.done():
            self._listener_task = asyncio.create_task(self._listen(redis_url), name="inbox:wakes")

    async def _resync_loop(self) -> None:
        delay = 2
        while True:
            await self._resync_event.wait()
            self._resync_event.clear()
            try:
                await self.resync()
                delay = 2
            except asyncio.CancelledError:
                raise
            except Exception:
                # Unknown accepted targets have no actor fallback yet. Retry
                # until inventory completes, without blocking Redis reception.
                log.warning("Inbox inventory failed; retrying", exc_info=True)
                await asyncio.sleep(delay)
                delay = min(30, delay * 2)
                self._resync_event.set()

    async def _listen(self, redis_url: str) -> None:
        import redis.asyncio as aioredis

        while True:
            client = pubsub = None
            try:
                client = aioredis.from_url(
                    redis_url, decode_responses=True, socket_timeout=None,
                    socket_connect_timeout=5, health_check_interval=30,
                )
                pubsub = client.pubsub()
                await pubsub.subscribe(INBOX_WAKE_CHANNEL)
                async for message in pubsub.listen():
                    if message.get("type") == "subscribe":
                        # Includes redis-py's automatic resubscribe after a gap.
                        # Read inventory only after the subscription is live.
                        self._resync_event.set()
                    elif message.get("type") == "message":
                        try:
                            hint = json.loads(message.get("data", ""))
                        except (TypeError, ValueError):
                            continue
                        if (isinstance(hint, dict) and hint.get("backend") == self.backend
                                and isinstance(hint.get("bot_id"), str)):
                            self.wake(hint["bot_id"])
            except asyncio.CancelledError:
                raise
            except Exception:
                log.warning("Inbox wake listener failed; reconnecting", exc_info=True)
            finally:
                for connection in (pubsub, client):
                    if connection is not None:
                        try:
                            await connection.aclose()
                        except Exception:
                            pass
            await asyncio.sleep(5)

    def owns(self, context: InboxRun) -> bool:
        run, key = context.run, context.session_key
        return bool(
            self.queue.get_active_client(key) is run
            and not self.queue.is_tombstoned(key, run.request_id)
            and not self.queue.is_stopping(key, run.request_id)
            and not run._completed.is_set() and not run._finishing and not run.maintenance
            and run.lifecycle_supported
        )

    def attach(self, context: InboxRun) -> None:
        inbox = self.bots.setdefault(context.bot_id, BotInbox())
        if context not in inbox.runs:
            inbox.runs.append(context)
        self.wake(context.bot_id)

    def detach(self, context: InboxRun) -> None:
        inbox = self.bots.get(context.bot_id)
        if inbox and context in inbox.runs:
            inbox.runs.remove(context)
            inbox.wake.set()

    def observe(self, context: InboxRun, payload: dict) -> dict:
        """Decorate the existing lifecycle stream, never add another SDK reader.

        The app settles this private evidence before projecting its existing
        public lifecycle whitelist. Claim/write tokens must not enter that view.
        """
        inbox = self.bots.get(context.bot_id)
        operation = inbox.operations.get(payload.get("message_id")) if inbox else None
        if (operation is None or payload.get("origin") != "bot"
                or payload.get("run_request_id") != context.run.request_id
                or payload.get("steer_rpc_id") != operation["steer_rpc_id"]
                or not context.matches(operation["evidence"])):
            return payload
        receipt = {
            "delivery_id": operation["delivery_id"], "evidence": operation["evidence"],
            "state": payload["state"], "proof": payload.get("proof"),
        }
        inbox.receipts.append(receipt)
        inbox.wake.set()
        return {**payload, "inbox_write": {
            "delivery_id": operation["delivery_id"], "evidence": operation["evidence"],
        }}

    async def _settle(self, inbox: BotInbox, path: str, body: dict) -> dict | None:
        """Post one report; None when the app refused it for good, so it is dropped."""
        import httpx

        key = (path, body["delivery_id"])
        try:
            result = await self.api(path, body)
        except httpx.HTTPStatusError as exc:
            if exc.response.status_code not in _REFUSED:
                raise
            # Kept once reached: a refused repair handed back is dropped at once.
            count = inbox.refusals[key] = inbox.refusals.get(key, 0) + 1
            if count < _MAX_REFUSALS:
                raise
            log.error("Inbox %s dropped after %d refusals: delivery=%s status=%d",
                      path, count, body["delivery_id"], exc.response.status_code)
            return None
        inbox.refusals.pop(key, None)
        return result

    async def _flush(self, inbox: BotInbox) -> None:
        while inbox.receipts:
            receipt = inbox.receipts[0]
            result = await self._settle(inbox, "/lifecycle", receipt) or {}
            if result.get("recorded") and receipt["state"] in {"queued", "started", "completed"}:
                command = receipt["evidence"]["command_uuid"]
                operation = inbox.operations.get(command)
                if operation:
                    inbox.repairs[operation["delivery_id"]] = operation
            elif result.get("recorded") and receipt["state"] in {"refused", "discarded", "cancelled", "uncertain"}:
                inbox.repairs.pop(receipt["delivery_id"], None)
            if result.get("recorded") and receipt["state"] in {"completed", "refused", "discarded", "cancelled"}:
                self._forget(inbox, receipt["evidence"]["command_uuid"])
            inbox.receipts.popleft()
        while inbox.releases:
            result = await self._settle(inbox, "/release", inbox.releases[0]) or {}
            if result.get("retry"):
                break
            self._forget(inbox, inbox.releases.popleft()["evidence"]["command_uuid"])
        for delivery_id, operation in list(inbox.repairs.items()):
            result = await self._settle(inbox, "/repair", {
                "delivery_id": delivery_id, "claim_token": operation["claim_token"],
            })
            if result is None or result.get("acknowledged"):
                inbox.repairs.pop(delivery_id, None)

    @staticmethod
    def _forget(inbox: BotInbox, command: str) -> None:
        """Keep a settled message's id only, not its text."""
        if command in inbox.operations:
            inbox.operations[command] = None

    async def drain(self, bot_id: str) -> bool:
        """One bounded pass, also used by deterministic provider-free tests."""
        inbox = self.bots[bot_id]
        await self._flush(inbox)
        recovered = (await self.api("/repair/claim", {
            "bot_id": bot_id, "claim_owner": self.owner,
        })).get("claim")
        if recovered:
            inbox.repairs[recovered["delivery_id"]] = recovered
            await self._flush(inbox)
        eligible = [context for context in inbox.runs if self.owns(context)]
        if len(eligible) != 1:
            return False
        context = eligible[0]
        operation = (await self.api("/claim", context.claim_body(self.owner))).get("claim")
        if operation is None:
            return False
        evidence = operation["evidence"]
        if not context.matches(evidence):
            return False  # Never prepare a response naming a different run/thread.
        command = evidence["command_uuid"]
        if command in inbox.operations:
            return False  # A logical operation is invoked at most once by this owner.
        operation = {**operation, "invocation_id": str(uuid.uuid4())}
        inbox.operations[command] = operation

        async def prepare():
            result = await self.api("/prepare", {
                "delivery_id": operation["delivery_id"], "claim_token": operation["claim_token"],
                "binding": evidence["binding"],
                "invocation_id": operation["invocation_id"],
            })
            return result.get("authorized") is True

        receipt = await accept_inbox_input(
            context.run, command_uuid=command, steer_rpc_id=operation["steer_rpc_id"],
            framed_message=operation["framed_message"], interrupt_item=operation["interrupt_item"],
            owns_run=lambda: self.owns(context), prepare_write=prepare,
            invocation_id=operation["invocation_id"],
            stop_requested=lambda: (
                self.queue.is_stopping(context.session_key, context.run.request_id)
                or self.queue.is_tombstoned(context.session_key, context.run.request_id)
            ),
        )
        if receipt.outcome == "not_written" and receipt.invocation_id is not None:
            inbox.releases.append({
                "delivery_id": operation["delivery_id"], "claim_token": operation["claim_token"],
                "evidence": evidence, "invocation_id": receipt.invocation_id,
                "stop_requested": receipt.stop_requested,
            })
        elif receipt.outcome != "not_written":
            state = receipt.acceptance if receipt.outcome == "accepted" else (
                receipt.state if receipt.outcome == "rejected" else "uncertain"
            )
            inbox.receipts.append({
                "delivery_id": operation["delivery_id"], "evidence": evidence,
                "state": state, "proof": receipt.proof,
            })
        await self._flush(inbox)
        return True

    async def _run(self, bot_id: str) -> None:
        inbox = self.bots[bot_id]
        while True:
            inbox.wake.clear()
            try:
                if await self.drain(bot_id):
                    continue
            except asyncio.CancelledError:
                raise
            except Exception:
                # A transport failure never retries SDK input. Only durable
                # evidence/history repair is retried on the next wake.
                log.exception("Inbox pass failed: bot=%s", bot_id)
            try:
                await asyncio.wait_for(inbox.wake.wait(), timeout=self.fallback_seconds)
            except asyncio.TimeoutError:
                pass

    async def stop(self) -> None:
        listeners = [task for task in (self._listener_task, self._resync_task) if task is not None]
        for task in listeners:
            task.cancel()
        await asyncio.gather(*listeners, return_exceptions=True)
        tasks = [inbox.task for inbox in self.bots.values() if inbox.task is not None]
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
