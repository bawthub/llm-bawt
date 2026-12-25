"""Startup step: queue stop-swept user steers a restart lost (TASK-3437).

On Stop the bridge withdraws a run's unstarted user steers and publishes each
as ``cancelled``/``stop_sweep`` into the run's Redis stream; the live worker
reading that stream queues it as the next turn (``stop_swept_steer``). If the
app restarts between that event and the admission commit, nothing else would
ever queue the message. The run stream outlives the restart (``publisher``
TTLs), so this step rereads the streams of turns that were stopped, errored or
left open shortly before this process started and queues any swept steer that
has no delivery yet.

Idempotent: a composer steer never has an ordinary delivery of its own, so a
delivery row under the message's UUID means it was already queued; admission
itself also resolves a replay to the same row. A stream that expired or was
trimmed is simply not read (no proof, no action).
"""
from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import Callable
from datetime import timedelta
from typing import Any

from sqlalchemy import text as sa_text

from agent_bridge.events import AgentEventKind
from agent_bridge.publisher import RUN_STREAM_PREFIX

from .base import Plan, RecoveryStep, SweepScope

logger = logging.getLogger(__name__)

# Ordinary run streams live five minutes after their terminal and delivery runs a
# week, or 15 minutes once settled (run_stream_retention); an hour covers a slow restart without reading every old stream.
LOOKBACK = timedelta(hours=1)
PAGE = 1000

# Stop ends a turn ``aborted``; a restart can also leave it open or settle it as
# an error. A completed turn was never stopped, so its stream is not read.
_CANDIDATE_TURNS = """
    SELECT id, bot_id, user_id, agent_request_id FROM turn_logs
    WHERE agent_request_id IS NOT NULL AND bot_id IS NOT NULL AND user_id IS NOT NULL
      AND created_at < :started_at AND created_at >= :oldest
      AND (ended_at IS NULL OR (ended_at >= :since AND status NOT IN ('ok', 'completed')))
    ORDER BY created_at, id
"""


def _decode(value: Any) -> Any:
    return value.decode("utf-8") if isinstance(value, bytes) else value


async def stop_swept_events(redis, request_id: str) -> list[dict[str, Any]]:
    """The run stream's stop-swept user steers, in stream order (read-only)."""
    from ..stop_swept_steer import is_stop_swept_user_steer

    key = f"{RUN_STREAM_PREFIX}{request_id}"
    found: list[dict[str, Any]] = []
    start = "-"
    while True:
        rows = await redis.xrange(key, min=start, max="+", count=PAGE)
        for entry_id, fields in rows:
            payload = _decode((fields or {}).get(b"payload", (fields or {}).get("payload")))
            if not payload:
                continue
            try:
                data = json.loads(payload)
            except ValueError:
                continue
            if data.get("kind") != AgentEventKind.STEER_LIFECYCLE.value:
                continue
            meta = data.get("raw")
            if isinstance(meta, dict) and meta.get("message_id") and is_stop_swept_user_steer(meta):
                found.append(meta)
        if len(rows) < PAGE:
            return found
        start = f"({_decode(rows[-1][0])}"


class StopSweptSteersStep(RecoveryStep):
    name = "stop_swept_steers"

    def __init__(self, *, started_at, redis: Callable[[], Any] | None = None,
                 service: Callable[[], Any] | None = None):
        self.started_at = started_at
        self._redis = redis or _subscriber_redis
        self._service = service or _service
        self._meta: dict[str, dict[str, Any]] = {}

    async def detect(self, scope: SweepScope) -> list[dict[str, Any]]:
        def read() -> list[dict[str, Any]]:
            with scope.engine.connect() as conn:
                return [dict(row) for row in conn.execute(sa_text(_CANDIDATE_TURNS), {
                    "started_at": self.started_at, "since": scope.now - LOOKBACK,
                    "oldest": scope.now - timedelta(days=1),
                }).mappings() if scope.includes(row["bot_id"])]

        turns = await asyncio.to_thread(read)
        redis = self._redis() if turns else None
        if redis is None:
            return []
        self._meta = {}
        found: list[dict[str, Any]] = []
        for turn in turns:
            try:
                events = await stop_swept_events(redis, turn["agent_request_id"])
            except Exception:
                logger.warning("stop-swept scan of %s failed", turn["agent_request_id"], exc_info=True)
                continue
            for meta in events:
                message_id = str(meta["message_id"])
                if message_id in self._meta:
                    continue
                self._meta[message_id] = meta
                found.append({"turn_id": turn["id"], "bot_id": turn["bot_id"],
                              "user_id": turn["user_id"], "message_id": message_id})
        return found

    async def plan(self, scope: SweepScope, candidate: dict[str, Any]) -> Plan:
        def queued() -> bool:
            with scope.engine.connect() as conn:
                return conn.execute(sa_text(
                    "SELECT 1 FROM inter_bot_deliveries WHERE user_message_id=:id"
                ), {"id": candidate["message_id"]}).first() is not None

        if await asyncio.to_thread(queued):
            return Plan(None)  # the live worker queued it before the restart
        return Plan("queue_next_turn", carry=self._meta[candidate["message_id"]])

    async def apply(self, scope: SweepScope, candidate: dict[str, Any], plan: Plan) -> dict[str, Any] | None:
        from ..stop_swept_steer import PROOF_STOP_READMIT_FAILED, readmit_stop_swept_steer

        bot_id, user_id = candidate["bot_id"], candidate["user_id"]
        meta = plan.carry
        try:
            decision = await asyncio.to_thread(
                readmit_stop_swept_steer, self._service(), meta, bot_id=bot_id, user_id=user_id)
            state, proof, outcome = meta["state"], meta["proof"], {"delivery_id": decision.delivery_id}
        except Exception as exc:
            logger.exception("Could not queue stop-swept steer %s at startup", candidate["message_id"])
            state, proof = "uncertain", PROOF_STOP_READMIT_FAILED
            outcome = {"result": "uncertain", "error": type(exc).__name__}
        await _publish(bot_id, user_id, {
            "message_id": candidate["message_id"], "state": state, "origin": "user", "proof": proof,
            "run_request_id": meta.get("run_request_id"), "steer_rpc_id": meta.get("steer_rpc_id"),
        })
        return outcome


def _subscriber_redis():
    from ...agent_backends.agent_bridge import get_agent_subscriber

    subscriber = get_agent_subscriber()
    return getattr(subscriber, "_redis", None) if subscriber is not None else None


def _service():
    from ..dependencies import get_service

    return get_service()


async def _publish(bot_id: str, user_id: str, lifecycle: dict[str, Any]) -> None:
    """The same user-stream lifecycle the live worker would have published."""
    from ...agent_backends.agent_bridge import get_agent_subscriber

    subscriber = get_agent_subscriber()
    if subscriber is None:
        return
    try:
        await subscriber.publish_tool_event(bot_id, user_id, {
            **lifecycle, "_type": "steer_lifecycle", "bot_id": bot_id, "user_id": user_id, "ts": time.time(),
        })
    except Exception:
        logger.warning("Could not publish stop-swept steer lifecycle", exc_info=True)
