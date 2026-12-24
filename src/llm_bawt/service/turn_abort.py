"""Request-scoped abort orchestration; the turn audit owns terminal truth.

TASK-1232 P4, the user: "stop should stop. no questions." A user Stop always ends
the turn through the shared settle (``turn_termination.settle_open_turn``).
The bridge's answer decides only what the ``user_stop`` audit records
(``bridge_state``, ``confirmed``), never whether the row closes. This replaces,
for user Stop only, the TASK-1015 rule that refused to finalize without an ack;
automatic sweeps still leave ambiguous rows alone.
"""
from __future__ import annotations

import asyncio
import time
import uuid

from sqlalchemy import text

from ..default_user import request_user_id
from ..utils.bot_partition import sanitize_table_name
from .logging import get_service_logger
from .turn_admission import MAIN_LANE, SIDE_LANE
from .turn_termination import TurnAbortCoordinator

log = get_service_logger(__name__)

# A signalled in-process worker normally finalizes within moments, committing
# its own partial reply (TASK-286). Past this bound Stop settles without it;
# a later finalize cannot reopen the row (update_turn is terminal-monotonic).
WORKER_FINALIZE_GRACE_SECONDS = 5.0
_WORKER_POLL_SECONDS = 0.02

# bridge_state values that mean execution itself confirmed it stopped.
CONFIRMED_STATES = frozenset({"cancelled", "worker_finalized"})

_PROVENANCE_INPUTS = frozenset({"pointer", "keyboard"})
_PROVENANCE_POINTERS = frozenset({"touch", "mouse", "pen"})
_PROVENANCE_MAX_MS = 7 * 24 * 3600 * 1000


def stop_provenance(raw: object) -> dict | None:
    """How the Stop was pressed (TASK-2681), reduced to known values.

    Audit-only: a client's description of its own gesture. Unknown or malformed
    fields are dropped rather than refused, so provenance can never make a
    Stop fail.
    """
    if not isinstance(raw, dict):
        return None

    def ms(value: object) -> int | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return int(value) if 0 <= value <= _PROVENANCE_MAX_MS else None

    input_kind = raw.get("input")
    pointer_type = raw.get("pointer_type")
    clean = {
        "input": input_kind if input_kind in _PROVENANCE_INPUTS else "unknown",
        "pointer_type": pointer_type if pointer_type in _PROVENANCE_POINTERS else None,
        "chat_open_ms": ms(raw.get("chat_open_ms")),
        "visible_ms": ms(raw.get("visible_ms")),
        "resumed_ms": ms(raw.get("resumed_ms")),
    }
    return clean


async def abort_turn(
    service, turn, *, source: str, peer: str | None, provenance: dict | None = None,
) -> str:
    """Stop ``turn`` and return ``aborted:<bridge_state>``, ``already_completed``
    or ``contended`` (a reservation whose producer kept changing: nothing
    written, so a retried Stop takes the revoke path again; TASK-1259)."""
    store = service._turn_log_store
    current = await asyncio.to_thread(store.get_turn, turn.id)
    if current is not None and current.status == "reserved" and current.ended_at is None:
        stopped = await _stop_reservation(service, turn, source=source, peer=peer, provenance=provenance)
        if stopped is not None:
            return stopped
        # Consumed between our read and the target lock (review B1): it is a
        # started turn now, so stop it as one instead of reporting completion.
        current = await asyncio.to_thread(store.get_turn, turn.id)
        if current is None or current.ended_at is not None:
            return "already_completed"
        turn.agent_session_key = current.agent_session_key
        turn.agent_request_id = current.agent_request_id
    # Hold the bot's queue before the stop releases admission, so the backlog
    # cannot claim the freed slot first (TASK-1327). Kept if the turn turns
    # out to have completed already: the user asked the bot to stop.
    # The queue belongs to the main conversation: stopping a side chat leaves
    # it alone (TASK-3887).
    if getattr(turn, "lane", MAIN_LANE) != SIDE_LANE:
        await _hold_queue(service, turn.bot_id, source)
    coordinator = TurnAbortCoordinator(store)
    # This transaction is the cancellation linearization point. It must happen
    # BEFORE an RPC can close the SDK stream and deliver EOF/ResultMessage.
    if not await asyncio.to_thread(
        coordinator.request, turn.id, source=source, peer=peer, provenance=provenance,
    ):
        return "already_completed"
    # TASK-3190: a stopped turn's open question form expires, so it can't be
    # answered into a dead turn or sit beside the bot's re-ask. Every window
    # drops it live; reload hydration no longer lists it.
    question_store = getattr(service, "_pending_question_store", None)
    if question_store is not None:
        for question_id in await asyncio.to_thread(question_store.abandon_for_turn, turn.id):
            await _publish_question_abandoned(turn, question_id)

    from .turn_execution import turn_executions
    execution = turn_executions.get(turn.id)
    if execution is not None and not execution.request_cancel():
        # The native worker (or pre-dispatch agent worker) owns teardown and
        # commits its own terminal. Wait for it, bounded; never forever.
        finalized = await _await_terminal(store, turn.id, WORKER_FINALIZE_GRACE_SECONDS)
        stop = {"bridge_state": "worker_finalized" if finalized else "worker_unfinalized"}
    else:
        if execution is not None:
            # Refresh from the request-local handle, not a stale route DB snapshot.
            turn.agent_session_key = execution.session_key
            turn.agent_request_id = execution.request_id
        try:
            stop = await _abort_bridge_run(service, turn, execution)
        except Exception as exc:  # Stop always stops; an unknown answer is recorded
            log.exception("Abort RPC path failed for turn %s", turn.id)
            stop = {"bridge_state": "rpc_unconfirmed", "detail": type(exc).__name__}
    stop["confirmed"] = stop["bridge_state"] in CONFIRMED_STATES
    if not stop["confirmed"]:
        # The settle releases admission while the old run may still be live,
        # so the next turn can overlap it on the same session (review S1).
        stop["admission_released_unconfirmed"] = True
    stop["source"] = source
    def record_and_settle():
        coordinator.record_outcome(turn.id, stop["bridge_state"])
        coordinator.settle(turn.id, stop)

    await asyncio.to_thread(record_and_settle)
    if question_store is not None:
        # A question the run emitted while the stop was in flight lands after
        # the first sweep; expire it now that the run is gone (review r2).
        for question_id in await asyncio.to_thread(question_store.abandon_for_turn, turn.id):
            await _publish_question_abandoned(turn, question_id)
    _wake_dispatcher(service)
    await publish_abort_snapshot(service, turn.id)
    return f"aborted:{stop['bridge_state']}"


async def _stop_reservation(
    service, turn, *, source: str, peer: str | None, provenance: dict | None = None,
) -> str | None:
    """A reserved row has no run: revoke its producer, then settle it.

    None (nothing written) when the row is no longer an open reservation.
    A user Stop opens the queue hold in the revoke's own transaction, so the
    cancel and the hold commit together (TASK-1327).
    """
    from .turn_admission import ReservationContended, revoke_reservation
    from .user_stop_hold import hold_quietly, stop_hold_ttl

    engine = service._turn_log_store.engine
    audit = {"bridge_state": "reserved", "confirmed": False, "source": source, "peer": peer}
    if provenance is not None:
        audit["provenance"] = provenance

    def revoke_and_hold():
        ttl = stop_hold_ttl(engine, getattr(service, "config", None), source)
        with engine.begin() as conn:
            producer = revoke_reservation(engine, turn.id, disposition="user_stop", audit=audit, connection=conn)
            if producer is not None:
                hold_quietly(conn, turn.bot_id, ttl)
            return producer

    try:
        producer = await asyncio.to_thread(revoke_and_hold)
    except ReservationContended:
        log.warning("Stop on turn %s contended: reservation left open, nothing written", turn.id)
        return "contended"
    if producer is None:
        return None
    _wake_dispatcher(service)
    await publish_abort_snapshot(service, turn.id)
    return "aborted:reserved"


async def _hold_queue(service, bot_id: str | None, source: str) -> None:
    """Open or extend ``bot_id``'s user-Stop queue hold; never fails the Stop."""
    from .user_stop_hold import hold_quietly, stop_hold_ttl

    engine = service._turn_log_store.engine

    def hold():
        ttl = stop_hold_ttl(engine, getattr(service, "config", None), source)
        if not bot_id or ttl is None:
            return
        with engine.begin() as conn:
            hold_quietly(conn, bot_id, ttl)

    try:
        await asyncio.to_thread(hold)
    except Exception:
        log.exception("user-Stop queue hold failed for %s; Stop proceeds without it", bot_id)


async def _await_terminal(store, turn_id: str, bound_seconds: float) -> bool:
    deadline = time.monotonic() + max(0.0, bound_seconds)
    while True:
        row = await asyncio.to_thread(store.get_turn, turn_id)
        if row is None or row.ended_at is not None:
            return True
        if time.monotonic() >= deadline:
            return False
        await asyncio.sleep(_WORKER_POLL_SECONDS)


async def _publish_question_abandoned(turn, question_id: str) -> None:
    """Tell every open window the stopped turn's question form has expired."""
    import json

    from ..agent_backends.agent_bridge import get_agent_subscriber

    try:
        subscriber = get_agent_subscriber()
        if subscriber is not None:
            await subscriber.publish_user_event(turn.bot_id, turn.user_id, json.dumps({
                "_type": "tool_await_resolved", "bot_id": turn.bot_id, "user_id": turn.user_id,
                "tool_use_id": question_id, "turn_id": turn.id, "status": "abandoned",
                "ts": time.time(),
            }))
    except Exception:
        log.debug("failed to publish abandoned question %s", question_id, exc_info=True)


async def _abort_bridge_run(service, turn, execution) -> dict:
    """Ask the bridge to abort the exact request; describe what it said."""
    if not turn.agent_session_key:
        return {"bridge_state": "unbound"}
    if not turn.agent_request_id:
        return {"bridge_state": "missing_request_id"}
    from ..agent_backends.agent_bridge import get_agent_subscriber

    backend = execution.backend if execution is not None else _bot_backend(service, turn.bot_id)
    subscriber = get_agent_subscriber()
    if subscriber is None or not backend:
        return {"bridge_state": "bridge_unreachable", "backend": backend}
    try:
        # The RPC outlives the bridge's teardown bound, so the reply that
        # carries the teardown outcome lands before the app gives up (review S3).
        from agent_bridge.abort_contract import ABORT_RPC_TIMEOUT_S, AbortReply, AbortReplyError

        result = await subscriber.send_rpc(
            "chat.abort",
            {"sessionKey": turn.agent_session_key, "requestId": turn.agent_request_id},
            f"abort_{uuid.uuid4().hex}",
            timeout_s=ABORT_RPC_TIMEOUT_S, backend=backend, bot_id=turn.bot_id,
        )
    except Exception as exc:
        log.warning("Abort acknowledgement unavailable for turn %s: %s", turn.id, exc)
        return {"bridge_state": "rpc_unconfirmed", "backend": backend, "detail": type(exc).__name__}
    try:
        reply = AbortReply.from_wire(result, backend=backend)
    except AbortReplyError as exc:
        return {"bridge_state": "error", "backend": backend, "detail": f"malformed reply: {exc}"}
    return {"bridge_state": reply.state.value, "backend": reply.backend, "boot_id": reply.boot_id,
            "contract": reply.contract, "detail": reply.detail}


def _never_published(error: BaseException | None) -> bool:
    """TASK-2705: the turn was refused before any command reached a bridge."""
    from agent_bridge.consumer_liveness import BridgeUnavailable

    seen = 0
    while error is not None and seen < 8:
        if isinstance(error, BridgeUnavailable):
            return True
        error = error.__cause__ or error.__context__
        seen += 1
    return False


def abort_bridge_run_before_app_error(service, turn_id: str, execution, loop, error=None) -> str:
    """TASK-1385: before the app marks a turn errored, abort its bridge run.

    Called from the stream worker thread when an app-side exception ends the
    turn. Uses the Stop path's exact (session, request) abort, so it can only
    hit this turn's own run; the bridge replies not-active if that run is gone.
    Best-effort: returns the bridge state for the error record and never raises.
    A turn refused because no bridge runs its harness has no run to abort, and
    nothing would answer the RPC, so it ends at once (TASK-2705).
    """
    if _never_published(error):
        log.info("Turn %s refused before publish (no bridge); no abort needed", turn_id)
        return "not_published"
    try:
        turn = service._turn_log_store.get_turn(turn_id)
        if turn is None:
            return "no_turn_row"
        from agent_bridge.abort_contract import ABORT_RPC_TIMEOUT_S

        future = asyncio.run_coroutine_threadsafe(_abort_bridge_run(service, turn, execution), loop)
        outcome = future.result(timeout=ABORT_RPC_TIMEOUT_S + 5)
        state = str(outcome.get("bridge_state") or "unknown")
    except Exception as exc:
        state = f"abort_failed:{type(exc).__name__}"
    log.warning("Turn %s ending on app-side error; bridge abort -> %s", turn_id, state)
    return state


def _bot_backend(service, bot_id: str | None) -> str | None:
    from ..bots import BotManager

    bot = BotManager(service.config).get_bot(bot_id) if bot_id else None
    return getattr(bot, "agent_backend", None) if bot else None


def _wake_dispatcher(service) -> None:
    # A settled row releases admission; let queued deliveries drain now.
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    if dispatcher is not None:
        dispatcher.wake()


async def publish_abort_snapshot(service, turn_id: str) -> None:
    try:
        await _publish_abort_snapshot(service, turn_id)
    except Exception:
        # The durable terminal row remains authoritative; a Redis outage must
        # not turn an acknowledged Stop into HTTP 500. History repairs replay.
        log.exception("Abort snapshot publish failed for turn %s", turn_id)


def _abort_snapshot_reads(store, row) -> tuple:
    """The snapshot's DB reads, run off the shared loop (TASK-3313)."""
    session_id = None
    if row.trigger_message_id:
        with store.engine.connect() as conn:
            session_id = conn.execute(text(
                "SELECT session_id FROM messages WHERE bot_id=:bot AND id=:id"
            ), {"bot": sanitize_table_name(row.bot_id or ""), "id": row.trigger_message_id}).scalar()
    try:
        changed_files = store.changed_files_summary(row.id)
    except Exception:
        changed_files = None
    from .usage.balance import balance_update_for_turn
    balance_update = balance_update_for_turn(store.engine, row.token_usage_json)
    # TASK-3198: carry the list row like the protocol terminal does.
    from sqlmodel import Session as _Session
    from .turn_terminal_protocol import _turn_log_summary
    with _Session(store.engine) as summary_session:
        turn_log = _turn_log_summary(summary_session, row)
    return session_id, changed_files, balance_update, turn_log


async def _publish_abort_snapshot(service, turn_id: str) -> None:
    store = service._turn_log_store
    row = await asyncio.to_thread(store.get_turn, turn_id)
    subscriber = getattr(service, "_redis_subscriber", None)
    if row is None or not row.bot_id:
        return
    if row.terminal_protocol_state is not None:
        # Stop can beat the worker's finalizer, including during unbound setup.
        # Never emit a mutable direct completion ahead of immutable history,
        # which is saved even when there is no Redis to publish to.
        from .turn_terminal_finalize import project_execution_terminal
        from .turn_terminal_protocol import TurnTerminalProtocol

        await project_execution_terminal(TurnTerminalProtocol(store), turn_id, subscriber)
        return
    if subscriber is None:
        return
    session_id, changed_files, balance_update, turn_log = await asyncio.to_thread(
        _abort_snapshot_reads, store, row)
    await subscriber.publish_tool_event(row.bot_id, await request_user_id(None, row.user_id), {
        "_type": "turn_complete", "turn_id": row.id, "lane": row.lane,
        "trigger_message_id": row.trigger_message_id,
        "assistant_message_id": row.assistant_message_id,
        "session_id": str(session_id) if session_id else None,
        "bot_id": row.bot_id, "user_id": row.user_id,
        # The row's own terminal (abort-class rows are aborted/aborted, A1).
        "status": {"aborted": "cancelled", "ok": "completed"}.get(row.status, row.status),
        "end_reason": row.end_reason or "aborted",
        "response_text": row.response_text, "changed_files": changed_files,
        "balance_update": balance_update, "turn_log": turn_log, "ts": time.time(),
    })
    # TASK-3207: an aborted turn may still have edited or committed files.
    from .changed_files_events import after_turn
    after_turn({"bot_id": row.bot_id, "user_id": row.user_id,
                "session_id": str(session_id) if session_id else None})
