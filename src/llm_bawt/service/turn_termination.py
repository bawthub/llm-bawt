"""Transactional terminal-state helpers shared by abort and normal finalization.

An unresolved tool ending with its parent has no known execution result. We
record the observation's end time and result_complete=False, not synthetic
success/error output. A later canonical result can still replace that unknown.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

from sqlalchemy import update
from sqlmodel import Session, select

from .tool_call_store import ToolCallRecord
from ..delivery.turn_gates import EXECUTION_EXIT_KEY
from ..statuses import TURN_RUNNING


def interrupt_unresolved_tools(session: Session, turn_id: str, ended_at: datetime) -> None:
    session.execute(
        update(ToolCallRecord)
        .where(ToolCallRecord.turn_id == turn_id)
        .where(ToolCallRecord.ended_at.is_(None))
        .where(ToolCallRecord.result_text.is_(None))
        .values(ended_at=ended_at.timestamp(), result_complete=False)
    )


def reconcile_finished_tool(engine, *, turn_id: str, record_id: int | None = None) -> None:
    """Finish a start that raced its parent without locking the parent row.

    A start commits before reading the terminal state; a terminal writer sweeps
    again after its own commit. Whichever commits last observes the other. A
    real result always wins over this provisional interrupted marker.
    """
    from .turn_logs import TurnLog

    with Session(engine) as session:
        ended_at = session.exec(select(TurnLog.ended_at).where(TurnLog.id == turn_id)).first()
        if ended_at is None:
            return
        statement = (
            update(ToolCallRecord)
            .where(ToolCallRecord.turn_id == turn_id)
            .where(ToolCallRecord.ended_at.is_(None))
            .where(ToolCallRecord.result_text.is_(None))
            .values(ended_at=ended_at.timestamp(), result_complete=False)
        )
        if record_id is not None:
            statement = statement.where(ToolCallRecord.id == record_id)
        session.execute(statement)
        session.commit()


def reconcile_finished_tool_safely(engine, *, turn_id: str) -> None:
    """Reconcile after the terminal commit; never relabel that commit as failed."""
    try:
        reconcile_finished_tool(engine, turn_id=turn_id)
    except Exception:
        logging.getLogger(__name__).exception("post-commit tool reconciliation failed for turn=%s", turn_id)


# TASK-1232 r2-M1: the ONE list of request_json keys a rewrite must preserve.
# AUDIT_KEYS survive every rewrite of a turn row's request_json, including the
# delivery re-arm writes that start a new attempt (write_reservation,
# save_turn's reserved UPDATE). ATTEMPT_KEYS describe a single attempt: they
# survive late writes within it but never carry into the next.
# TASK-1318: "system_prompt_pin" is written only by SystemPromptPinStore; on
# the pin turn it carries the pinned prompt bytes other turns point at.
AUDIT_KEYS = (
    "abort_request", "ordinary_request_digest", "user_stop", "recovery", "manual_settle",
    "system_prompt_pin",
)
# Delivery membership belongs to this admitted attempt: keep it during message
# enrichment/finalization, but use the newly claimed membership on a re-arm.
# TASK-3736: ``{"request_id", "state"}`` of a leased turn's bridge command.
# "unsent" is written with the binding and "sending" just before publication,
# so "unsent" proves it was never published; no record proves nothing.
BRIDGE_COMMAND_KEY = "bridge_command"
# TASK-3826: ``{"state"}`` of a leased turn's generation inside the app: "unstarted"
# is written at admission and "started" just before generating. Such a turn never
# gets a bridge request ID, so only "unstarted" proves that a turn without one
# did nothing; turns admitted before this record existed have none.
IN_PROCESS_RUN_KEY = "in_process_run"
ATTEMPT_KEYS = (
    "abort_cause", EXECUTION_EXIT_KEY, "inter_bot_delivery_id", "inter_bot_delivery_ids", BRIDGE_COMMAND_KEY,
    IN_PROCESS_RUN_KEY,
)


def with_unstarted_run(payload: dict | None) -> dict:
    """``payload`` for a newly leased turn, recording that nothing has run yet."""
    return {**(payload or {}), IN_PROCESS_RUN_KEY: {"state": "unstarted"}}


def turn_payload(request_json: str | None) -> dict:
    """A turn row's ``request_json`` as a dict; unreadable or non-object → {}.

    Callers then write the dict back, replacing the row's original text, so a
    non-empty value that isn't a JSON object leaves a warning (TASK-1259).
    """
    if not request_json:
        return {}
    try:
        payload = json.loads(request_json)
    except (TypeError, ValueError):
        payload = None
    if isinstance(payload, dict):
        return payload
    logging.getLogger(__name__).warning(
        "turn request_json is not a JSON object; treating it as empty: %.80r", request_json)
    return {}


def dump_payload(payload: dict) -> str:
    return json.dumps(payload, ensure_ascii=False, default=str)


def _preserved_payload(previous: str | None, payload: dict, *, rearm: bool) -> dict:
    # A preserved key from ``previous`` wins over the same key in ``payload``:
    # audits are written only by their own writers, never by a request body.
    previous_payload = turn_payload(previous)
    merged = dict(payload)
    for key in AUDIT_KEYS if rearm else AUDIT_KEYS + ATTEMPT_KEYS:
        if key in previous_payload:
            merged[key] = previous_payload[key]
    return merged


def request_payload_with_audit(previous: str | None, payload: dict | None, *, rearm: bool = False) -> str | None:
    """``payload`` with the preserved keys of ``previous`` carried over.

    ``rearm`` marks a write that starts a new attempt: per-attempt keys drop.
    A ``None`` payload keeps only the preserved keys (``None`` if there are none).
    """
    merged = _preserved_payload(previous, payload or {}, rearm=rearm)
    if payload is None and not merged:
        return None
    return dump_payload(merged)


def merge_audit(request_json: str | None, key: str, values: dict) -> str:
    """``request_json`` with ``values`` merged into the ``key`` audit dict."""
    payload = turn_payload(request_json)
    existing = payload.get(key)
    payload[key] = {**(existing if isinstance(existing, dict) else {}), **values}
    return dump_payload(payload)


def stamp_abort_cause(row, cause: str | None) -> None:
    """TASK-1231B: record why the bridge itself cancelled this attempt.

    ``end_reason`` stays ``aborted`` (clients switch on it); the cause is the
    per-attempt ``abort_cause`` key (ATTEMPT_KEYS). A user Stop owns rows
    already ``cancelling``, and an ended row's outcome is never rewritten.
    """
    if not cause or row.ended_at is not None or row.status == "cancelling":
        return
    payload = turn_payload(row.request_json)
    payload["abort_cause"] = {"cause": cause, "at": datetime.now(timezone.utc).isoformat()}
    row.request_json = dump_payload(payload)


class TurnAbortCoordinator:
    """Claim cancellation before bridge teardown; keep provenance in turn audit."""

    def __init__(self, store):
        self.store = store

    def request(self, turn_id: str, *, source: str, peer: str | None, provenance: dict | None = None) -> bool:
        from .turn_logs import TurnLog

        with Session(self.store.engine) as session:
            row = session.exec(select(TurnLog).where(TurnLog.id == turn_id).with_for_update(key_share=True)).first()
            if row is None or row.ended_at is not None or row.status not in TURN_RUNNING | {"cancelling"}:
                return False
            if row.status == "cancelling":
                return True  # exact request-scoped retries are idempotent
            now = datetime.now(timezone.utc)
            payload = turn_payload(row.request_json)
            payload["abort_request"] = {
                "source": source, "peer": peer,
                # Namespace is known; the authenticated human actor is not.
                "actor": None, "user_id": row.user_id,
                "turn_id": row.id, "request_id": row.agent_request_id,
                "requested_at": now.isoformat(), "outcome": "requested",
            }
            if provenance is not None:
                # How the Stop was pressed, for attributing an unexpected Stop (TASK-2681).
                payload["abort_request"]["provenance"] = provenance
            row.request_json = dump_payload(payload)
            # Intent is durable, but execution has not acknowledged termination.
            # The finalizer or successful abort RPC will stamp the terminal state.
            row.status = "cancelling"
            session.add(row)
            session.commit()
            return True

    def settle(self, turn_id: str, audit: dict) -> bool:
        """User Stop always stops (TASK-1232 P4): settle the open row now.

        False when another writer (the worker's own finalize) ended it first.
        """
        from .turn_logs import TurnLog

        from .turn_terminal_protocol import TurnTerminalProtocol
        result = TurnTerminalProtocol(self.store).interrupt(
            turn_id, status="aborted", end_reason="aborted", audit_key="user_stop", audit=audit,
        )
        if result.won:
            reconcile_finished_tool_safely(self.store.engine, turn_id=turn_id)
            return True
        # The worker's terminal stands; still record what the bridge said.
        with Session(self.store.engine) as session:
            row = session.exec(select(TurnLog).where(TurnLog.id == turn_id).with_for_update(key_share=True)).first()
            if row is not None:
                row.request_json = merge_audit(row.request_json, "user_stop", {
                    **audit, "settled": False, "recorded_at": datetime.now(timezone.utc).isoformat()})
                session.add(row)
                session.commit()
        return False

    def record_outcome(self, turn_id: str, outcome: str) -> None:
        from .turn_logs import TurnLog

        with Session(self.store.engine) as session:
            row = session.exec(select(TurnLog).where(TurnLog.id == turn_id).with_for_update(key_share=True)).first()
            if row is None:
                return
            payload = turn_payload(row.request_json)
            audit = payload.get("abort_request")
            if not isinstance(audit, dict):
                return
            audit.update(outcome=outcome, acknowledged_at=datetime.now(timezone.utc).isoformat())
            row.request_json = dump_payload(payload)
            session.add(row)
            session.commit()
