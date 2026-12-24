"""What a private session leaves in the database, and blanking it at the end.

TASK-4030. An approval and a question must be answerable from any window, so
both are saved while a private session is open. Once it has ended, ``sweep``
removes their words: arguments, prompt, result, answer and error text. The row
keeps what was called, how it was decided and when.

Something still open can no longer be answered, so it is closed: a pending
approval expires and an open question is abandoned. An approved action that is
still running keeps its row until it finishes; its result goes to no reply.

It runs with the Redis sweep (``private_streams``) and, like it, blanks a late
write at the next pass.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Callable

from sqlalchemy import and_, column, or_, table, union
from sqlmodel import Session, select

logger = logging.getLogger(__name__)

RESOLVED_BY = "system:private-session-ended"
#: What a result becomes. Not NULL: that would read as "has not run yet".
NOT_SAVED = json.dumps({"status": "not_saved", "message": "This private conversation has ended."})

#: Every column that can hold conversation text -> what is left of it.
APPROVAL_TEXT = {
    "tool_arguments_json": "{}", "subject": "", "prompt": "", "resolution_message": "",
    "result_json": NOT_SAVED, "operations_snapshot_json": None,
    "execution_error": None, "continuation_last_error": None, "grant_error": None,
}
QUESTION_TEXT = {"arguments_json": "{}", "answer": None, "answer_json": None}


def _has_text(model: Any, text: dict[str, str | None]) -> Any:
    return or_(*(
        and_(getattr(model, name).is_not(None), getattr(model, name) != blank)
        if blank is not None else getattr(model, name).is_not(None)
        for name, blank in text.items()
    ))


def _blank(row: Any, text: dict[str, str | None]) -> None:
    for name, blank in text.items():
        if getattr(row, name) is not None:
            setattr(row, name, blank)


def _engine() -> Any:
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    return get_shared_engine(Config())


def sweep(engine: Any = None, *, holds: Callable[[str, str | None], bool] | None = None,
          publish: Callable[[str, str, dict[str, Any]], None] | None = None) -> int:
    """Blank the approvals and questions of every private turn that has ended.

    Returns how many rows changed. Raises on a database failure; the rows still
    hold text, so the next sweep finds them again.
    """
    if holds is None:
        from .persistence import PRIVATE_HISTORY

        holds = PRIVATE_HISTORY.holds
    engine = engine if engine is not None else _engine()
    if engine is None:
        return 0
    with Session(engine) as session:
        approvals, approval_events = _sweep_approvals(session, holds)
        questions, question_events = _sweep_questions(session, holds)
        session.commit()
    if approvals or questions:
        logger.info("Blanked %d approvals and %d questions of ended private sessions", approvals, questions)
    for event in (*approval_events, *question_events):
        (publish or _publish)(event["bot_id"], event["user_id"], event)
    return approvals + questions


def _private_turns() -> tuple[Any, Any]:
    from ..service.turn_log_schema import TurnLog

    return TurnLog, table("sessions", column("id"), column("is_private"))


def _sweep_approvals(session: Session, holds: Callable[[str, str | None], bool]) -> tuple[int, list[dict]]:
    from ..approval_events import append_approval_transition
    from ..approval_models import (
        CONT_NOT_NEEDED, CONT_PENDING, CONT_SUPPRESSED, EXEC_NOT_APPLICABLE, EXEC_SKIPPED,
        KIND_HARNESS, REQ_APPROVED, REQ_EXPIRED, REQ_PENDING, ToolApprovalRequest as Row, _utcnow,
    )
    from ..service.approval_events import approval_resolved_event
    from ..system_events import SystemEventEmitter

    turn, private = _private_turns()
    # An approved action reads its stored arguments when it runs.
    done = or_(Row.status != REQ_APPROVED, Row.request_kind == KIND_HARNESS, Row.result_json.is_not(None))
    wanted = and_(private.c.is_private, _has_text(Row, APPROVAL_TEXT), done)
    # By the session the turn is bound to; a turn that never bound one is
    # matched on the session its caller named.
    found = session.execute(union(
        select(Row.id, Row.turn_id, private.c.id.label("session_id"))
        .join(turn, turn.id == Row.turn_id).join(private, private.c.id == turn.history_session_id)
        .where(wanted),
        select(Row.id, Row.turn_id, private.c.id.label("session_id"))
        .join(turn, turn.id == Row.turn_id, isouter=True)
        .join(private, Row.caller_context_json.contains(private.c.id))
        .where(wanted, turn.history_session_id.is_(None)),
    )).all()
    ids = [row_id for row_id, turn_id, session_id in found if not holds(session_id, turn_id)]
    if not ids:
        return 0, []
    emitter = (SystemEventEmitter(session.get_bind(), bootstrap=False)
               if SystemEventEmitter.table_exists(session.connection()) else None)
    now, events = _utcnow(), []
    rows = session.exec(select(Row).where(Row.id.in_(ids), done).order_by(Row.id).with_for_update()).all()
    for row in rows:
        expired = row.status == REQ_PENDING
        if expired:
            row.status, row.resolved_at, row.resolved_by = REQ_EXPIRED, now, RESOLVED_BY
            if row.execution_state != EXEC_NOT_APPLICABLE:
                row.execution_state = EXEC_SKIPPED
        # The reply it would continue is gone. One already dispatching is
        # refused there and comes back as pending.
        if row.continuation_state == CONT_PENDING or (
                row.continuation_capable and row.continuation_state == CONT_NOT_NEEDED):
            row.continuation_state, row.continuation_claim_token = CONT_SUPPRESSED, None
            row.continuation_next_attempt_at = None
        _blank(row, APPROVAL_TEXT)
        session.add(row)
        if expired:
            session.flush()
            append_approval_transition(emitter, session.connection(), row)
            events.append(approval_resolved_event(
                row.bot_id, row.user_id, row.id, row.turn_id, row.status, tool_use_id=row.tool_use_id,
                execution_state=row.execution_state, resolver=row))
    return len(rows), events


def _sweep_questions(session: Session, holds: Callable[[str, str | None], bool]) -> tuple[int, list[dict]]:
    from ..approval_models import _utcnow
    from ..service.chat_pending_questions import PendingQuestion as Row

    turn, private = _private_turns()
    found = session.execute(
        select(Row.tool_use_id, Row.turn_id, private.c.id)
        .join(turn, turn.id == Row.turn_id).join(private, private.c.id == turn.history_session_id)
        .where(private.c.is_private, _has_text(Row, QUESTION_TEXT))
    ).all()
    ids = [row_id for row_id, turn_id, session_id in found if not holds(session_id, turn_id)]
    if not ids:
        return 0, []
    events = []
    rows = session.exec(
        select(Row).where(Row.tool_use_id.in_(ids)).order_by(Row.tool_use_id).with_for_update()).all()
    for row in rows:
        if row.status in ("awaiting", "awaiting_live"):
            row.status, row.answered_at, row.live_deadline = "abandoned", _utcnow(), None
            events.append({"_type": "question_answered", "bot_id": row.bot_id, "user_id": row.user_id,
                           "question_id": row.tool_use_id, "turn_id": row.turn_id, "answer": "",
                           "ts": time.time()})
        _blank(row, QUESTION_TEXT)
        session.add(row)
    return len(rows), events


def _publish(bot_id: str, user_id: str, event: dict[str, Any]) -> None:
    """Close the card in open windows. Best-effort: the row is already closed."""
    from agent_bridge.user_events import publish_user_event

    from .private_streams import _connect

    try:
        client = _connect()
        if client is not None:
            with client:
                publish_user_event(client, bot_id, user_id, json.dumps(event, default=str))
    except Exception:  # noqa: BLE001
        logger.warning("could not publish %s for an ended private session", event["_type"], exc_info=True)
