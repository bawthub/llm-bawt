"""API-owned bounded terminal recovery pump.

Per-turn database leases, not process leadership, own work across replicas.
The caller supplies the shutdown Event and owns the loop's task lifetime.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
import logging

from agent_bridge.abort_contract import ABORT_RPC_TIMEOUT_S
from .turn_execution import TurnExecutionDetached
from .turn_terminal_observe import OBSERVATION_SECONDS
from .turn_terminal_protocol import FollowerFenceLost
from .turn_terminal_recovery import TERMINAL_READ_SECONDS, recover_terminal_turn

log = logging.getLogger(__name__)
RECOVERY_INTERVAL_SECONDS = 15.0
RECOVERY_BATCH_SIZE = 16
RECOVERY_CONCURRENCY = 4
# Covers observation, liveness probe, bounded abort, both terminal-hash reads
# and DB/projection overhead. A timeout cancels observation, never inference.
RECOVERY_ATTEMPT_SECONDS = OBSERVATION_SECONDS + ABORT_RPC_TIMEOUT_S + 2 * TERMINAL_READ_SECONDS + 30


@dataclass(frozen=True)
class RecoveryPass:
    candidates: tuple[str, ...]
    attempted: int
    errors: int


async def terminal_recovery_pass(protocol, subscriber, *,
                                 subscriber_factory=None, resume=None) -> RecoveryPass:
    ids = await asyncio.to_thread(protocol.recoverable_ids, limit=RECOVERY_BATCH_SIZE)
    if not ids:
        return RecoveryPass(tuple(ids), 0, 0)
    owned_subscriber = None
    if subscriber is None and subscriber_factory is not None:
        # Redis clients connect lazily on commands. Failed startup must not
        # disable recovery for this API's entire lifetime. Retry each pass;
        # private fallback pools never become inference/tool-drain subscribers.
        subscriber = owned_subscriber = subscriber_factory()
    sem = asyncio.Semaphore(RECOVERY_CONCURRENCY)
    extra = {"resume": resume} if resume is not None else {}

    async def recover(turn_id):
        async with sem:
            try:
                async with asyncio.timeout(RECOVERY_ATTEMPT_SECONDS):
                    await recover_terminal_turn(protocol, turn_id, subscriber, **extra)
                return 0
            except (FollowerFenceLost, TurnExecutionDetached):
                # Another worker/Stop owns the outcome. No mutable fallback.
                return 0
            except Exception:
                # Claim/renewal leaves a DB-time lease before any expensive work.
                # Failure cannot hot-loop on this row in the next 15 s sweep.
                log.exception("Terminal recovery attempt failed for turn %s", turn_id)
                return 1

    try:
        errors = await asyncio.gather(*(recover(turn_id) for turn_id in ids))
        return RecoveryPass(tuple(ids), len(ids), sum(errors))
    finally:
        if owned_subscriber is not None:
            await owned_subscriber.close()


async def run_terminal_recovery_pump(protocol, subscriber, stop: asyncio.Event, *,
                                     subscriber_factory=None, resume=None):
    """One loop per API lifespan, with or without a Redis to publish to.

    ``resume(turn_id)`` follows a confirmed-live run again (TASK-3745).
    """
    from ..utils.background_loops import this_loop

    health = this_loop()
    while not stop.is_set():
        try:
            result = await terminal_recovery_pass(
                protocol, subscriber, subscriber_factory=subscriber_factory, resume=resume)
            if result.candidates:
                log.info("Terminal recovery: candidates=%s attempted=%s errors=%s",
                         len(result.candidates), result.attempted, result.errors)
            health.succeeded()
        except Exception as exc:
            health.failed(exc)
        try:
            await asyncio.wait_for(stop.wait(), timeout=RECOVERY_INTERVAL_SECONDS)
        except TimeoutError:
            pass
    return "shutting down"
