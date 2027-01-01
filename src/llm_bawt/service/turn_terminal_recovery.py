"""One fenced recovery attempt: durable evidence → observe → commit → project.

Never starts a model run or replays the live pipeline. Losing a lease detaches without granting fallback authority.
"""
from __future__ import annotations

import asyncio
import logging
from dataclasses import replace
from threading import Event

from redis.exceptions import RedisError

from agent_bridge.run_contract import RunContractError, RunTerminal, run_terminal_key
from agent_bridge.terminal_replay import read_retained_run
from ..delivery.reply_ending import ending_of_turn
from .recovery.run_probe import BridgeRunProbe
from .turn_execution import TurnExecution, turn_executions
from .turn_terminal_evidence import load_recovery_evidence, recovery_candidate
from .recovery.run_failure import read_run_failure
from .turn_terminal_fold import IncompleteReplay, fold_retained_run, stopped_mid_reply
from .turn_terminal_follower import TerminalFollower
from .turn_terminal_observe import observe_bound_run
from .turn_terminal_projection import project_committed_terminal
from ..sessions.tool_call_store import reconcile_finished_tool_safely

log = logging.getLogger(__name__)
TERMINAL_READ_SECONDS = 5.0


async def retained_terminal(redis, row, boot_id):
    """The compact terminal hash can outlive a missing/expired run stream."""
    if redis is None or not row.agent_request_id or not row.agent_backend:
        return None
    try:
        async with asyncio.timeout(TERMINAL_READ_SECONDS):
            fields = await redis.hgetall(run_terminal_key(row.agent_request_id))
        fields = {(key.decode() if isinstance(key, bytes) else key):
                  (value.decode() if isinstance(value, bytes) else value) for key, value in fields.items()}
        if not fields:
            return None
        terminal = RunTerminal.from_fields(fields)
        if terminal is None or terminal.request_id != row.agent_request_id or terminal.backend != row.agent_backend:
            return None
        if boot_id is not None and terminal.boot_id != boot_id:
            return None
        return terminal
    except (RedisError, TimeoutError, RunContractError, UnicodeError):
        # Unknown is not exit proof, and never invents a successful response.
        return None


async def reply_cut_off(redis, row, boot_id, *, stop_state) -> bool:
    """Whether the saved partial provably stops short of the reply (TASK-4646).

    Read after the stop, so an answer finished during it is seen. A run that may
    still be going, or whose events can't all be read, proves nothing. Nor does a
    turn this app generated itself: its full text can be out before its ending is.
    """
    try:
        async with asyncio.timeout(TERMINAL_READ_SECONDS):
            replay = await read_retained_run(
                redis, request_id=row.agent_request_id, session_key=row.agent_session_key,
                backend=row.agent_backend, boot_id=boot_id,
            )
    except (RedisError, TimeoutError):
        return False
    over = replay.terminal is not None or stop_state in {"not_needed", "cancelled", "not_found", "tombstoned"}
    return over and stopped_mid_reply(replay.events)


def settle_reset_reply(engine, row, content):
    """Finish what the lost worker owed a reset the bridge already completed.

    Records the retained acknowledgement (a no-op if the worker got that far)
    and gives a bare reset the app's own confirmation. Never resets again.
    """
    from .session_lifecycle.receipt import NewSessionReceipt

    NewSessionReceipt.record_provider_ack(
        engine, request_id=row.agent_request_id, bot_id=row.bot_id, event=content.reset_ack,
    )
    confirmation = NewSessionReceipt.frozen_text(engine, turn_id=row.id)
    return content if confirmation is None else replace(content, response_text=confirmation, app_wrote=True)


async def recover_terminal_turn(protocol, turn_id, subscriber, *, rows_for_bot=None, resume=None):
    """Recover only an expired protocol owner, or finish an existing projection.

    ``resume(turn_id)`` is called, with the lease already released, when the run
    is confirmed still going, so its live activity can be followed again.

    Blocking database/heartbeat work stays off the API loop. The follower is
    private to this attempt; it never replaces a real worker's registry handle
    or pretends that worker returned. Existing execution-exit gates stay intact.
    """
    # An install without Redis has neither: its turns ran in this app, so there
    # is no bridge run to read back and nothing to publish.
    redis = subscriber._redis if subscriber is not None else None
    publisher = subscriber._pub_redis if subscriber is not None else None
    lease = await asyncio.to_thread(protocol.claim, turn_id)
    if lease is None:
        return await project_committed_terminal(
            protocol, turn_id, publisher, rows_for_bot=rows_for_bot,
        )
    execution = TurnExecution(turn_id, Event(), is_agent=True, store=protocol.turn_store)
    follower = TerminalFollower(protocol, lease, execution)
    still_running = False
    try:
        await asyncio.to_thread(follower.start)
        old = turn_executions.get(turn_id)
        if old is not None:
            old.detach()
            if not old.is_agent:
                old.request_cancel()
        evidence = await asyncio.to_thread(load_recovery_evidence, protocol, follower.lease)
        row = evidence.row
        content = None
        terminal = None
        run_events = ()
        incomplete = "recovery_no_resumable_run"
        bound = bool(row.agent_request_id and row.agent_session_key and row.agent_backend)

        async def confirmed_live():
            # Only a current backend/request/boot-matched positive liveness
            # answer defers; missing/trimmed/transport failures still fall back.
            probe = BridgeRunProbe(lambda: subscriber, timeout_seconds=5.0)
            reply = await probe.status(backend=row.agent_backend, session_key=row.agent_session_key,
                                       request_id=row.agent_request_id, label=turn_id)
            follower.check()
            return (reply is not None and reply.request_id == row.agent_request_id
                    and reply.backend == row.agent_backend
                    and (evidence.boot_id is None or reply.boot_id == evidence.boot_id)
                    and reply.state.value in {"running", "queued", "preflight"})

        may_defer = row.status != "cancelling"
        if bound and redis is not None and row.terminal_protocol_state == "open":
            observation = await observe_bound_run(
                follower, redis, request_id=row.agent_request_id,
                session_key=row.agent_session_key, backend=row.agent_backend,
                boot_id=evidence.boot_id, confirmed_live=confirmed_live if may_defer else None,
            )
            incomplete = observation.incomplete_reason
            if observation.replay is not None:
                terminal = observation.replay.terminal
                if incomplete is None:
                    run_events = observation.replay.events
                    try:
                        content = fold_retained_run(
                            observation.replay, await asyncio.to_thread(ending_of_turn, protocol.engine, turn_id))
                    except IncompleteReplay:
                        incomplete = "recovery_aggregate_unavailable"
        follower.check()
        # The 60 s budget bounds one pass, not a healthy run's lifetime; nor does
        # a stream too big to read back in one pass mean the run has ended.
        still_running = incomplete == "recovery_run_live" or (
            bound and may_defer and incomplete in {
                "recovery_run_not_terminal", "recovery_observation_timeout",
                "run_stream_entry_limit", "run_stream_payload_limit",
            } and await confirmed_live()
        )
        if still_running:
            # Leave its observation row intact; ``resume`` follows the run again,
            # and otherwise the recurring recovery pump revisits on its next
            # pass. No inference is restarted.
            return None
        # A missing stream may be a silent live tool whose 900 s TTL elapsed.
        # Use retained exit evidence, otherwise bounded exact-request abort.
        if terminal is None or not terminal.proves_exit:
            terminal = await retained_terminal(redis, row, evidence.boot_id)
        follower.check()
        stop_state = "not_needed" if terminal is not None and terminal.proves_exit else "unconfirmed"
        if bound and stop_state != "not_needed":
            # Validate durable authority immediately before a remote side effect,
            # not merely the heartbeat's last in-memory observation.
            await asyncio.to_thread(protocol.renew, follower.lease)
            follower.check()
            probe = BridgeRunProbe(lambda: subscriber)
            reply = await probe.abort(backend=row.agent_backend, session_key=row.agent_session_key,
                                      request_id=row.agent_request_id)
            follower.check()
            stop_state = reply.state.value if reply is not None else "unconfirmed"
            terminal = await retained_terminal(redis, row, evidence.boot_id)
        follower.check()
        if terminal is not None:
            # Existing request/backend validation preserves truthful independent
            # execution-exit evidence; this is not a terminal-content rewrite.
            await asyncio.to_thread(execution.record_exit, terminal.to_dict())
        if content is not None and content.reset_ack is not None and not content.cancelled:
            content = await asyncio.to_thread(settle_reset_reply, protocol.engine, row, content)
            follower.check()
        # Re-read canonical partial/interaction/tool state after the bounded
        # waits. A competing Stop/commit causes fence loss instead of overwrite.
        evidence = await asyncio.to_thread(load_recovery_evidence, protocol, follower.lease)
        failed = None
        if may_defer and run_events:
            failed = await asyncio.to_thread(
                read_run_failure, getattr(protocol.turn_store, "config", None), evidence.row, run_events)
            follower.check()
        if failed is not None and failed.error_code:
            try:
                await asyncio.to_thread(protocol.turn_store.set_error_code, turn_id, failed.error_code)
            except Exception:
                log.warning("error_code record failed for %s", turn_id)
        # Only these two reasons leave a run whose events can be read.
        cut_off = failed is None and may_defer and incomplete in {
            "recovery_run_not_terminal", "recovery_aggregate_unavailable",
        } and await reply_cut_off(redis, evidence.row, evidence.boot_id, stop_state=stop_state)
        candidate = recovery_candidate(evidence, content, incomplete_reason=incomplete, cut_off=cut_off,
                                       failed=failed)
        candidate["audit"].update(
            bridge_stop=stop_state,
            execution_exit_confirmed=bool(terminal and terminal.proves_exit),
        )
        try:
            candidate["completion_fields"]["changed_files"] = await asyncio.to_thread(
                protocol.turn_store.changed_files_summary, turn_id,
            )
        except Exception:
            candidate["completion_fields"]["changed_files"] = None
        follower.check()
        result = await asyncio.to_thread(protocol.commit, follower.lease, **candidate)
        await asyncio.to_thread(reconcile_finished_tool_safely, protocol.engine, turn_id=turn_id)
    finally:
        await asyncio.to_thread(follower.close)
        if still_running:
            await asyncio.to_thread(follower.release)
            if resume is not None:
                resume(turn_id)
    # A committed winner is replayed from its own bytes, including when Stop
    # won the final race. History and publication are separately idempotent.
    await project_committed_terminal(protocol, turn_id, publisher, rows_for_bot=rows_for_bot)
    return result
