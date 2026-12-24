"""The ``approval_resolved`` event clients finalize an approval card from.

One event for every writer that resolves a request: the decide route
(``routes/approval_policies.py``), the operator purge
(``recovery/purge_ops.py``) and the end of a private session
(``sessions/private_records.py``).
"""

from __future__ import annotations

import json
import logging
import time

log = logging.getLogger(__name__)


def approval_resolved_event(
    bot_id,
    user_id,
    request_id,
    turn_id,
    status,
    *,
    tool_use_id=None,
    result=None,
    is_error=None,
    execution_state=None,
    has_result=True,
    resolver=None,
) -> dict:
    """The resolution and, for MCP, its terminal original-call result.

    ``has_result=False`` (an approved ops_run awaiting admission) omits the
    ``result`` key entirely: a client that sees ``result: null`` would
    finalize the card as a null success (TASK-1220).

    ``resolver`` is the persisted row (TASK-1609): who resolved it, how, and
    the reason travel with the event, read from the winner, never the body.
    """
    event = {
        "_type": "approval_resolved",
        "bot_id": bot_id,
        "user_id": user_id,
        "request_id": request_id,
        "turn_id": turn_id,
        "status": status,
        "tool_use_id": tool_use_id,
        "result": result,
        "is_error": is_error,
        "execution_state": execution_state,
        "ts": time.time(),
    }
    if not has_result:
        del event["result"], event["is_error"]
    if resolver is not None:
        event.update(
            resolved_by=resolver.resolved_by,
            resolved_via=resolver.resolved_via,
            resolved_by_bot=resolver.resolved_by_bot,
            resolution_message=resolver.resolution_message,
        )
    return event


async def publish_approval_resolved(subscriber, bot_id, user_id, request_id, turn_id, status, **fields) -> None:
    """Fan out :func:`approval_resolved_event` to the user's open windows."""
    if subscriber is None:
        return
    event = approval_resolved_event(bot_id, user_id, request_id, turn_id, status, **fields)
    try:
        await subscriber.publish_user_event(
            bot_id, user_id, json.dumps(event, ensure_ascii=False, default=str),
        )
    except Exception:  # noqa: BLE001
        log.debug("failed to publish approval_resolved for %s", request_id, exc_info=True)
