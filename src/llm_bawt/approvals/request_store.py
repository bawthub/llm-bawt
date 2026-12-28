"""Durable approval request lifecycle and harness audit persistence."""

from __future__ import annotations

import json
from hashlib import sha256
from typing import Any

from sqlalchemy import func, inspect, update
from sqlalchemy.exc import IntegrityError
from sqlmodel import Session, select

from .events import append_approval_transition
from .ops_revision import invalidate_request
from ..utils.commit_wake import OPS_WAKE_CHANNEL, notify_in_transaction
from ..utils.database_store import StorePart
from ..utils.db import read_session
from .models import (
    ApprovalPersistError,
    ApprovalStoreUnavailable,
    CONT_DISPATCHING,
    CONT_NOT_NEEDED,
    CONT_PENDING,
    KIND_HARNESS,
    KIND_ORCHESTRATION,
    REQ_APPROVED,
    REQ_CANCELLED,
    REQ_DENIED,
    REQ_EXPIRED,
    REQ_PENDING,
    REQ_RESPONDED,
    REQ_SUPERSEDED,
    RESOLVED_VIA_BOT_GRANT,
    RESOLVED_VIA_REQUESTER,
    RESOLVED_VIA_SYSTEM,
    RESOLVED_VIA_USER,
    ToolApprovalRequest,
    _utcnow,
    is_approved_ops_run,
)


def _continuation_id(request_id):
    return "approval-cont-" + sha256(request_id.encode()).hexdigest()[:32]


class ApprovalRequests(StorePart):
    """Every kind of request: reading, resolving, and the ones a harness or the server records."""

    def record_request(
        self,
        *,
        request_id: str,
        bot_id: str,
        user_id: str,
        turn_id: str,
        backend: str,
        tool_name: str,
        tool_arguments: dict[str, Any],
        subject: str,
        grant_key: str,
        policy_id: str | None,
        severity: str,
        prompt: str,
        trigger_message_id: str | None = None,
        session_key: str | None = None,
        session_id: str | None = None,
    ) -> ToolApprovalRequest:
        """Persist a new pending approval. Idempotent on request_id.

        Returns the committed (or pre-existing) row. Raises
        ``ApprovalPersistError`` if the request cannot be durably committed —
        no DB engine, or the insert/commit failed. TASK-306 Section A: the
        single caller treats a raise as a hard, agent-visible failure and must
        NOT swallow it.
        """
        if self.engine is None:
            raise ApprovalPersistError(
                f"approval store has no DB engine; cannot persist request {request_id}"
            )
        try:
            with Session(self.engine) as session:
                existing = session.get(ToolApprovalRequest, request_id)
                if existing is not None:
                    # A decided request from another turn is a reused id, not a
                    # redelivery: nobody would be asked, so say it failed.
                    if existing.status != REQ_PENDING and existing.turn_id != turn_id:
                        raise ApprovalPersistError(
                            f"approval request {request_id} was already decided in another turn"
                        )
                    return existing
                row = ToolApprovalRequest(
                    id=request_id,
                    bot_id=(bot_id or "unknown").strip() or "unknown",
                    user_id=(user_id or "unknown").strip() or "unknown",
                    turn_id=(turn_id or "unknown").strip() or "unknown",
                    trigger_message_id=trigger_message_id or None,
                    session_key=session_key or None,
                    caller_context_json=json.dumps({"session_id": session_id})
                    if session_id
                    else None,
                    backend=backend or "claude-code",
                    tool_name=tool_name or "",
                    tool_arguments_json=json.dumps(
                        tool_arguments
                        if isinstance(tool_arguments, dict)
                        else {"value": tool_arguments},
                        ensure_ascii=False,
                        default=str,
                    ),
                    subject=subject or "",
                    grant_key=grant_key or "",
                    policy_id=policy_id,
                    severity=severity or "medium",
                    prompt=prompt or "",
                    status=REQ_PENDING,
                )
                session.add(row)
                session.flush()
                append_approval_transition(self.events, session.connection(), row)
                session.commit()
                session.refresh(row)
                return row
        except ApprovalPersistError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ApprovalPersistError.for_insert("approval request", request_id, exc) from None

    def record_orchestration_request(
        self,
        *,
        request_id: str,
        bot_id: str,
        user_id: str,
        turn_id: str,
        backend: str,
        tool_name: str,
        tool_arguments: dict[str, Any],
        subject: str,
        grant_key: str,
        severity: str,
        prompt: str,
        operations_snapshot: dict[str, Any] | None = None,
        caller_context: dict[str, Any] | None = None,
        session_key: str | None = None,
    ) -> tuple[ToolApprovalRequest, bool]:
        """Record a decision the server itself asks for (TASK-1030).

        Returns ``(row, created)``; an existing id is returned unchanged.

        The request grants nothing and continues no agent turn, so its
        ``grant_state`` is ``not_applicable`` and nobody owns a continuation.
        The coordinator reads the decision and acts on it.

        The stored row is authoritative: a coordinator that crashed after the
        insert and recomputed its arguments must act on what the operator saw,
        not on the recomputation. Raises ``ApprovalPersistError`` when the
        request cannot be durably committed.
        """
        if self.engine is None:
            raise ApprovalPersistError(
                f"approval store has no DB engine; cannot persist request {request_id}"
            )
        try:
            with Session(self.engine) as session:
                existing = session.get(ToolApprovalRequest, request_id)
                if existing is not None:
                    return existing, False
                row = ToolApprovalRequest(
                    id=request_id,
                    bot_id=bot_id,
                    user_id=user_id,
                    turn_id=turn_id,
                    session_key=session_key or None,
                    backend=backend,
                    tool_name=tool_name,
                    tool_arguments_json=json.dumps(
                        tool_arguments, ensure_ascii=False, sort_keys=True, default=str
                    ),
                    subject=subject,
                    grant_key=grant_key,
                    policy_id=None,
                    severity=severity,
                    prompt=prompt,
                    status=REQ_PENDING,
                    request_kind=KIND_ORCHESTRATION,
                    continuation_owner="none",
                    grant_state="not_applicable",
                    operations_snapshot_json=json.dumps(
                        operations_snapshot, ensure_ascii=False, sort_keys=True, default=str
                    )
                    if operations_snapshot is not None
                    else None,
                    caller_context_json=json.dumps(caller_context, sort_keys=True, default=str)
                    if caller_context
                    else None,
                )
                session.add(row)
                session.flush()
                append_approval_transition(self.events, session.connection(), row)
                session.commit()
                session.refresh(row)
                return row, True
        except IntegrityError:
            # A concurrent recorder won the insert; theirs is authoritative.
            with Session(self.engine) as session:
                existing = session.get(ToolApprovalRequest, request_id)
            if existing is None:
                raise ApprovalPersistError(
                    f"orchestration request {request_id} conflicted but is missing"
                ) from None
            return existing, False
        except ApprovalPersistError:
            raise
        except Exception as exc:  # noqa: BLE001
            raise ApprovalPersistError.for_insert("orchestration request", request_id, exc) from None

    def get_request(self, request_id: str, *, connection=None) -> ToolApprovalRequest | None:
        """One request, read on the database ``connection`` when the caller holds one."""
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with read_session(self.engine, connection) as session:
            return session.get(ToolApprovalRequest, request_id)

    def bot_resolutions(self, request_ids) -> dict[str, tuple[str, str]]:
        """``{request_id: (bot, reason)}`` for the requests a grant-holding bot resolved (TASK-1609)."""
        ids = sorted(set(request_ids))
        if not ids:
            return {}
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with Session(self.engine) as session:
            rows = session.exec(
                select(ToolApprovalRequest).where(
                    ToolApprovalRequest.id.in_(ids),
                    ToolApprovalRequest.resolved_via == RESOLVED_VIA_BOT_GRANT,
                )
            ).all()
        return {row.id: (row.resolved_by_bot, row.resolution_message or "")
                for row in rows if row.resolved_by_bot}

    def resolve_request(
        self,
        request_id: str,
        *,
        status: str,
        resolved_by: str | None = None,
        resolved_turn_id: str | None = None,
        message: str = "",
        continuation_owner: str | None = None,
        resolved_via: str = RESOLVED_VIA_USER,
    ) -> ToolApprovalRequest | None:
        """First terminal decision wins, including message and dispatch ownership.

        ``resolved_via`` is written in the same compare-and-set as the decision,
        so a losing resolver's provenance never lands on the winner's row.
        """
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        if status not in (
            REQ_APPROVED,
            REQ_DENIED,
            REQ_CANCELLED,
            REQ_RESPONDED,
            REQ_EXPIRED,
            REQ_SUPERSEDED,
        ):
            raise ValueError("Invalid approval resolution status")
        if resolved_via not in (RESOLVED_VIA_USER, RESOLVED_VIA_BOT_GRANT, RESOLVED_VIA_REQUESTER, RESOLVED_VIA_SYSTEM):
            raise ValueError("Invalid approval resolver kind")
        if resolved_via in (RESOLVED_VIA_REQUESTER, RESOLVED_VIA_SYSTEM) and status != REQ_CANCELLED:
            raise ValueError("Only the user or a grant holder may decide; anyone else may only cancel")
        with Session(self.engine) as session:
            if status == REQ_APPROVED:
                row = session.get(ToolApprovalRequest, request_id)
                # A standalone approval store need not contain an ops catalog.
                # Admission still validates the snapshot before any job is created.
                if (row is not None and row.status == REQ_PENDING and row.tool_name == "ops_run"
                        and inspect(session.connection()).has_table("ops_operations")):
                    from ..ops.models import OpsOperation

                    try:
                        slug = json.loads(row.operations_snapshot_json or "null")["operation"]["slug"]
                    except (TypeError, ValueError, KeyError):
                        pass  # malformed snapshots are refused by admission
                    else:
                        operation = session.exec(select(OpsOperation).where(
                            OpsOperation.slug == slug,
                        ).with_for_update()).first()
                        invalidate_request(session, row, operation, self.events)
            values = dict(
                status=status,
                resolved_at=_utcnow(),
                resolved_by=resolved_by,
                resolved_turn_id=resolved_turn_id,
                resolution_message=message,
                resolved_via=resolved_via,
            )
            if continuation_owner is not None:
                if continuation_owner not in ("server", "client", "none"):
                    raise ValueError("Invalid continuation owner")
                values["continuation_owner"] = continuation_owner
            changed = session.exec(
                update(ToolApprovalRequest)
                .where(
                    ToolApprovalRequest.id == request_id,
                    ToolApprovalRequest.status == REQ_PENDING,
                )
                .values(**values)
            )
            if changed.rowcount == 1:
                row = session.get(ToolApprovalRequest, request_id)
                append_approval_transition(self.events, session.connection(), row)
                if is_approved_ops_run(row):
                    # The ops reconciler admits approved ops_run rows: wake it on commit.
                    notify_in_transaction(session.connection(), f"approval:{request_id}",
                                          channel=OPS_WAKE_CHANNEL)
            session.commit()
            return session.get(ToolApprovalRequest, request_id)

    def list_requests(
        self,
        *,
        status: str | None = None,
        bot_id: str | None = None,
        user_id: str | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> list[ToolApprovalRequest]:
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with Session(self.engine) as session:
            stmt = select(ToolApprovalRequest)
            if status:
                stmt = stmt.where(ToolApprovalRequest.status == status)
            if bot_id:
                stmt = stmt.where(ToolApprovalRequest.bot_id == bot_id)
            if user_id is not None:
                stmt = stmt.where(ToolApprovalRequest.user_id == user_id)
            stmt = (
                stmt.order_by(
                    ToolApprovalRequest.created_at.desc(), ToolApprovalRequest.id
                )
                .offset(max(0, offset))
                .limit(min(max(1, limit), 200))
            )
            return list(session.exec(stmt).all())

    def count_requests(self, *, status=None, bot_id=None, user_id=None):
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with Session(self.engine) as session:
            stmt = select(func.count()).select_from(ToolApprovalRequest)
            if status:
                stmt = stmt.where(ToolApprovalRequest.status == status)
            if bot_id:
                stmt = stmt.where(ToolApprovalRequest.bot_id == bot_id)
            if user_id is not None:
                stmt = stmt.where(ToolApprovalRequest.user_id == user_id)
            return session.exec(stmt).one()

    def prepare_harness_continuation(self, request_id):
        """Durably enqueue server-owned continuation without a fire-and-forget gap."""
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with Session(self.engine) as session:
            session.exec(
                update(ToolApprovalRequest)
                .where(
                    ToolApprovalRequest.id == request_id,
                    ToolApprovalRequest.request_kind == KIND_HARNESS,
                    ToolApprovalRequest.status.in_(
                        [REQ_APPROVED, REQ_DENIED, REQ_RESPONDED]
                    ),
                    ToolApprovalRequest.continuation_owner == "server",
                    ToolApprovalRequest.continuation_state == CONT_NOT_NEEDED,
                )
                .values(
                    continuation_state=CONT_PENDING,
                    continuation_next_attempt_at=_utcnow(),
                    continuation_id=_continuation_id(request_id),
                )
            )
            notify_in_transaction(session.connection(), "continuation")  # TASK-2108
            session.commit()
            return session.get(ToolApprovalRequest, request_id)

    def set_grant_state(self, request_id, state, error=None):
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with Session(self.engine) as session:
            allowed_prior = (
                ["pending", "failed"] if state == "failed" else ["dispatching"]
            )
            session.exec(
                update(ToolApprovalRequest)
                .where(
                    ToolApprovalRequest.id == request_id,
                    ToolApprovalRequest.grant_state.in_(allowed_prior),
                )
                .values(grant_state=state, grant_error=error)
            )
            session.commit()

    def claim_client_grant(self, request_id, *, continuation_claim_token=None):
        """One publisher; an interrupted send is uncertain, never silently re-granted.

        Server-owned continuations pass their outbox claim token: the grant is
        then claimed only while that exact claim still holds DISPATCHING, in
        the same UPDATE, so a superseded worker can never publish a grant.
        """
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        fence = []
        if continuation_claim_token is not None:
            fence = [
                ToolApprovalRequest.continuation_state == CONT_DISPATCHING,
                ToolApprovalRequest.continuation_claim_token == continuation_claim_token,
            ]
        with Session(self.engine) as session:
            result = session.exec(
                update(ToolApprovalRequest)
                .where(
                    ToolApprovalRequest.id == request_id,
                    ToolApprovalRequest.grant_state.in_(["pending", "failed"]),
                    *fence,
                )
                .values(grant_state="dispatching", grant_error=None)
            )
            session.commit()
            return int(result.rowcount or 0) == 1

    def find_stranded_harness_continuations(self, *, limit=20):
        if self.engine is None:
            raise ApprovalStoreUnavailable("Approval database unavailable")
        with Session(self.engine) as session:
            return list(
                session.exec(
                    select(ToolApprovalRequest)
                    .where(
                        ToolApprovalRequest.request_kind == KIND_HARNESS,
                        ToolApprovalRequest.continuation_owner == "server",
                        ToolApprovalRequest.continuation_state == CONT_NOT_NEEDED,
                        ToolApprovalRequest.status.in_(
                            [REQ_APPROVED, REQ_DENIED, REQ_RESPONDED]
                        ),
                    )
                    .limit(limit)
                ).all()
            )


def pending_counts_by_bot(conn, bot_ids) -> dict[str, int]:
    """Open (``pending``) approval requests per bot, in one grouped query.

    TASK-1400 readout; bots with none are absent.
    """
    bots = list(dict.fromkeys(bot_ids))
    if not bots:
        return {}
    rows = conn.execute(
        select(ToolApprovalRequest.bot_id, func.count())
        .where(ToolApprovalRequest.bot_id.in_(bots), ToolApprovalRequest.status == REQ_PENDING)
        .group_by(ToolApprovalRequest.bot_id)
    ).all()
    return {bot: int(count) for bot, count in rows}
