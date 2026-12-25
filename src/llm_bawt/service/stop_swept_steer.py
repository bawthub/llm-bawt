"""Run a queued user steer that Stop swept as the bot's next turn (TASK-3406).

When the user stops a run, the bridge first withdraws the run's queued user
steers. One the CLI proved never started arrives here as ``cancelled`` with
:data:`PROOF_STOP_SWEEP`, carrying the ``readmit`` JSON the steer route sent
with it (content, session, attachment IDs). It is admitted through ordinary
admission under the same UUID, so it never depends on the route's history
write having committed: both that write and dispatch upsert the one row by
ID, and a replayed event resolves to the same delivery. A user's own Cancel
carries a different proof and never comes here.
"""
from __future__ import annotations

import json
import logging
from typing import Any

from sqlalchemy import text

from agent_bridge.steer_contract import PROOF_STOP_SWEEP

from ..utils.bot_partition import sanitize_table_name

logger = logging.getLogger(__name__)

# Published instead of ``cancelled`` when the app could not queue the message,
# so the client keeps a recovery status rather than a silent cancel.
PROOF_STOP_READMIT_FAILED = "stop_readmit_failed"


def is_stop_swept_user_steer(meta: dict[str, Any]) -> bool:
    return (meta.get("origin") == "user" and meta.get("state") == "cancelled"
            and meta.get("proof") == PROOF_STOP_SWEEP)


def _readmit_fields(engine, meta: dict[str, Any], *, bot_id: str, message_id: str) -> dict[str, Any]:
    raw = meta.get("readmit")
    if isinstance(raw, str) and raw.strip():
        fields = json.loads(raw)
        if isinstance(fields, dict) and isinstance(fields.get("content"), str):
            return fields
    # A bridge without the readmit field: the saved history row is the source.
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT content, session_id, attachments FROM messages
            WHERE bot_id=:bot AND id=:id AND role='user'
        """), {"bot": sanitize_table_name(bot_id), "id": message_id}).mappings().first()
    if row is None:
        raise LookupError(f"stop-swept steer {message_id} has no content to queue")
    return {
        "content": row["content"] or "",
        "session_id": str(row["session_id"]) if row["session_id"] else None,
        "attachment_ids": [ref["asset_id"] for ref in (row["attachments"] or [])
                           if isinstance(ref, dict) and ref.get("asset_id")],
    }


def readmit_stop_swept_steer(service: Any, meta: dict[str, Any], *, bot_id: str, user_id: str):
    """Queue the swept message as an ordinary next turn; raises on failure.

    Returns only after the delivery row committed. Blocking (PostgreSQL):
    call it off the event loop, in lifecycle order, so several swept
    messages queue oldest first.
    """
    from .ordinary_turn_queue import admit_agent_request
    from .schemas import ChatCompletionRequest

    message_id = str(meta["message_id"])
    engine = getattr(getattr(service, "_turn_log_store", None), "engine", None)
    if engine is None:
        raise RuntimeError("stop-swept steer: no admission database")
    fields = _readmit_fields(engine, meta, bot_id=bot_id, message_id=message_id)
    content = fields["content"]
    message: dict[str, Any] = {"role": "user", "content": content}
    asset_ids = [a for a in fields.get("attachment_ids") or [] if isinstance(a, str) and a]
    if asset_ids:
        message["attachment_ids"] = asset_ids
    request = ChatCompletionRequest(
        messages=[message], bot_id=bot_id, user=user_id, stream=True,
        user_message_id=message_id, session_id=fields.get("session_id") or None,
    )
    # Its own next turn: never steered into the stopping run (or any other).
    decision = admit_agent_request(
        service, request, bot_id=bot_id, user_id=user_id, user_prompt=content,
        allow_steer=False,
    )
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    if dispatcher is not None and decision.delivery_id:
        try:
            record = dispatcher.store.get(decision.delivery_id)
            if record is not None and record.status == "QUEUED":
                dispatcher.announce_admitted(record)
            else:
                dispatcher.wake(bot_id)
        except Exception:
            # Committed already; the dispatcher's own sweep still claims it.
            logger.warning("stop-swept steer %s: wake failed", message_id, exc_info=True)
    logger.info("stop-swept steer %s queued as delivery %s", message_id, decision.delivery_id)
    return decision


__all__ = ["PROOF_STOP_READMIT_FAILED", "is_stop_swept_user_steer", "readmit_stop_swept_steer"]
