"""The one way a queued message reaches a finished state (TASK-3991).

``DELIVERED``, ``FAILED`` and ``CANCELLED`` are written only here. Settling
always releases the claim and lease, clears the retry time, stamps
``delivered_at`` on a delivery and stages the transition receipt, so no caller
can forget one of them. The caller holds the target lock and names the states
it settles from; a row that moved on is left alone and comes back as ``None``.

The one exception is the database trigger in ``inter_bot_batch``, which moves a
batch head's followers in the same statement as the head.
"""
from __future__ import annotations

import json
from collections.abc import Mapping
from typing import Any

from sqlalchemy import text as sa_text

from ..inter_bot_delivery_ledger import DeliveryTransitionEvents

QUEUED = "QUEUED"
STEERING = "STEERING"
DISPATCHING = "DISPATCHING"
CLAIMED = (STEERING, DISPATCHING)
DELIVERED = "DELIVERED"
FAILED = "FAILED"
CANCELLED = "CANCELLED"
FINISHED = frozenset({DELIVERED, FAILED, CANCELLED})

MAX_ERROR_CHARS = 4000
#: An argument the caller did not give, where ``None`` means something.
UNSET: Any = object()

# Columns a caller may set beside the ones every settlement writes.
_EXTRA_COLUMNS = frozenset({
    "outcome", "delivery_mode", "kind", "delivered_at", "response_model", "response_chars",
    "idempotency_key",
})


def settle_where(
    conn, status: str, where: str, params: Mapping[str, Any] | None = None, *,
    error: str | None = UNSET, reason_code: str | None = None,
    metadata: Mapping[str, Any] | None = None, **columns: Any,
) -> list[Mapping[str, Any]]:
    """Settle every row ``where`` selects (the table is aliased ``d``).

    ``error`` replaces ``last_error``; leave it out to keep the stored one.
    ``metadata`` is merged into the row's metadata in the same statement.
    """
    if status not in FINISHED:
        raise ValueError(f"{status} is not a finished delivery state")
    if unknown := set(columns) - _EXTRA_COLUMNS:
        raise ValueError(f"a settlement does not write {sorted(unknown)}")
    values: dict[str, Any] = {"settle_status": status}
    sets = ["status=:settle_status", "claim_token=NULL", "claim_owner=NULL",
            "lease_expires_at=NULL", "next_retry_at=NULL", "updated_at=CURRENT_TIMESTAMP"]
    if status == DELIVERED:
        sets.append("delivered_at=COALESCE(delivered_at, CURRENT_TIMESTAMP)")
    if error is not UNSET:
        columns["last_error"] = error[:MAX_ERROR_CHARS] if error else error
    for name, value in columns.items():
        sets.append(f"{name}=:settle_{name}")
        values[f"settle_{name}"] = value
    if metadata:
        sets.append("metadata_json=COALESCE(metadata_json, '{}'::jsonb) || CAST(:settle_metadata AS jsonb)")
        values["settle_metadata"] = json.dumps(dict(metadata))
    rows = conn.execute(sa_text(
        f"UPDATE inter_bot_deliveries AS d SET {', '.join(sets)} WHERE {where} RETURNING *"
    ), {**(params or {}), **values}).mappings().all()
    DeliveryTransitionEvents.stage(conn, *rows, reason_code=reason_code)
    return rows


def settle(
    conn, delivery_id: str, status: str, *, expect: str | tuple[str, ...] | None,
    claim_token: str | None = UNSET, unaccepted: bool = False, **fields: Any,
) -> Mapping[str, Any] | None:
    """Settle one delivery; None when it is no longer in an ``expect`` state.

    ``expect=None`` is for a caller that read the row under its row lock and
    settles it whatever its state. ``claim_token`` fences a claimed row: a
    claim that was taken over settles nothing. ``unaccepted`` also requires
    that the target never accepted the message.
    """
    where, params = ["d.id=:settle_id"], {"settle_id": delivery_id}
    if expect is not None:
        states = (expect,) if isinstance(expect, str) else expect
        where.append(f"d.status IN ({', '.join(repr(state) for state in states)})")
    if claim_token is not UNSET:
        where.append("d.claim_token=:settle_claim")
        params["settle_claim"] = claim_token
    if unaccepted:
        where.append("d.transport_accepted_at IS NULL")
    rows = settle_where(conn, status, " AND ".join(where), params, **fields)
    return rows[0] if rows else None


def settle_stopped(
    conn, delivery_id: str, turn_id: str, *, expect: str | tuple[str, ...] | None,
    claim_token: str | None = UNSET,
) -> Mapping[str, Any] | None:
    """Settle a delivery whose own turn the user stopped.

    A started run was delivered, even when the user stopped it mid-work.
    Transport acceptance alone is not evidence of a run: it is stamped before
    the stream generator starts. A bound agent request or saved response proves
    the target actually began work; an unstarted reservation remains
    cancellable with the original notice semantics.
    """
    started = conn.execute(sa_text("""
        SELECT agent_request_id IS NOT NULL OR NULLIF(response_text, '') IS NOT NULL
        FROM turn_logs WHERE id=:turn_id
    """), {"turn_id": turn_id}).scalar_one_or_none()
    if started:
        return settle(conn, delivery_id, DELIVERED, expect=expect, claim_token=claim_token,
                      error="Stopped by user after it ran", metadata={"stopped_after_start": True},
                      reason_code="user_stop_after_start")
    return settle(conn, delivery_id, CANCELLED, expect=expect, claim_token=claim_token,
                  error="Stopped by user", reason_code="user_stop")


__all__ = [
    "CANCELLED", "CLAIMED", "DELIVERED", "DISPATCHING", "FAILED", "FINISHED", "QUEUED", "STEERING",
    "settle", "settle_stopped", "settle_where",
]
