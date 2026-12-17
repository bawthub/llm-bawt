"""Run a queued user steer that Stop swept as the bot's next turn (TASK-3406).

When the user stops a run, the bridge first withdraws the run's queued user
steers. One the CLI proved never started arrives here as ``cancelled`` with
:data:`PROOF_STOP_SWEEP`. Its history row already exists under the same UUID,
so it is admitted through ordinary admission with that UUID: dispatch upserts
the same row instead of adding one, and a replayed event resolves to the same
delivery. A user's own Cancel carries a different proof and never comes here.
"""
from __future__ import annotations

import logging
from typing import Any

from sqlalchemy import text

from agent_bridge.steer_contract import PROOF_STOP_SWEEP

logger = logging.getLogger(__name__)


def is_stop_swept_user_steer(meta: dict[str, Any]) -> bool:
    return (meta.get("origin") == "user" and meta.get("state") == "cancelled"
            and meta.get("proof") == PROOF_STOP_SWEEP)


def readmit_stop_swept_steer(service: Any, *, message_id: str, bot_id: str, user_id: str):
    """Queue the swept message as an ordinary turn; returns the decision or None.

    Blocking (PostgreSQL): call it off the event loop, in lifecycle order, so
    several swept messages queue oldest first.
    """
    from .ordinary_turn_queue import admit_agent_request
    from .schemas import ChatCompletionRequest

    engine = getattr(getattr(service, "_turn_log_store", None), "engine", None)
    if engine is None:
        logger.warning("stop-swept steer %s: no admission database", message_id)
        return None
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT content, session_id, attachments FROM messages
            WHERE bot_id=:bot AND id=:id AND role='user'
        """), {"bot": bot_id, "id": message_id}).mappings().first()
    if row is None:
        # The steer route saves history after the bridge accepts it; without
        # that row there is nothing the user can see to answer.
        logger.warning("stop-swept steer %s has no history row; not re-queued", message_id)
        return None
    asset_ids = [ref["asset_id"] for ref in (row["attachments"] or [])
                 if isinstance(ref, dict) and ref.get("asset_id")]
    message: dict[str, Any] = {"role": "user", "content": row["content"] or ""}
    if asset_ids:
        message["attachment_ids"] = asset_ids
    request = ChatCompletionRequest(
        messages=[message], bot_id=bot_id, user=user_id, stream=True,
        user_message_id=message_id,
        session_id=str(row["session_id"]) if row["session_id"] else None,
    )
    decision = admit_agent_request(
        service, request, bot_id=bot_id, user_id=user_id, user_prompt=row["content"] or "",
    )
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    if dispatcher is not None and decision.delivery_id:
        record = dispatcher.store.get(decision.delivery_id)
        if record is not None and record.status == "QUEUED":
            dispatcher.announce_admitted(record)
        else:
            dispatcher.wake(bot_id)
    logger.info("stop-swept steer %s queued as delivery %s", message_id, decision.delivery_id)
    return decision


__all__ = ["is_stop_swept_user_steer", "readmit_stop_swept_steer"]
