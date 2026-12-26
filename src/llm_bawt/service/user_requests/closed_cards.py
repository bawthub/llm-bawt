"""Take back what a finished card still asks the user for (TASK-4520).

A tool approval, or a request for computer access, whose card was completed,
cancelled or archived after it was made is nobody's to decide any more. One
made after the card closed is new work, and stays. An orchestration approval
belongs to the server's own release steps, never to a card.
"""
from __future__ import annotations

import asyncio
import logging
from datetime import datetime
from typing import Any

from sqlalchemy import text

from ...approvals import access_requests
from ...approvals.models import KIND_HARNESS, KIND_MCP, NOT_NEEDED_BY, RESOLVED_VIA_SYSTEM
from ...turn_task import MUTATION, resolve_turn_tasks

log = logging.getLogger(__name__)

_CLOSED = ("COMPLETED", "CANCELLED")
_TIMEOUT_S = 5.0

_PENDING = text("""
    SELECT id, turn_id, created_at FROM tool_approval_requests
    WHERE status = 'pending' AND request_kind = ANY(:kinds)
""")


def _time(value: Any) -> datetime | None:
    try:
        when = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return when if when.tzinfo else None


def closed_at(task_ref: str) -> datetime | None:
    """When the card closed; None while it is open or when that can't be read."""
    import httpx

    from ...bawthub_auth import service_auth
    from ...bawthub_auth.task_api import API_PREFIX
    from ...service_urls import web_url
    from ...task_chain.wakeup_staleness import fetch_task

    card = fetch_task(task_ref)
    if card is None:
        return None
    if card.get("status") not in _CLOSED:
        return _time(card.get("archivedAt"))
    try:
        response = httpx.get(f"{web_url()}{API_PREFIX}/activity", auth=service_auth(), timeout=_TIMEOUT_S,
                             params={"taskId": card["id"], "type": "task.status_changed", "limit": 1})
        response.raise_for_status()
        [last] = response.json()["activities"]
    except Exception:  # noqa: BLE001 - unknown: leave the request for the user
        log.warning("When %s closed can't be read", task_ref, exc_info=True)
        return None
    return _time(last.get("createdAt")) if (last.get("meta") or {}).get("to") == card["status"] else None


def find(engine) -> tuple[list[str], list[dict[str, Any]]]:
    """The approval ids and access requests whose card closed after they were made."""
    with engine.connect() as conn:
        approvals = conn.execute(_PENDING, {"kinds": [KIND_HARNESS, KIND_MCP]}).mappings().all()
        access = access_requests.on_cards(conn)
        turns = list({row["turn_id"] for row in approvals if row["turn_id"]})
        # A turn that only edited a card isn't working on it.
        cards = {t.turn_id: t.task_ref for t in resolve_turn_tasks(conn, turn_ids=turns) if t.source != MUTATION}
    closed = {ref: closed_at(ref) for ref in
              {*(cards[r["turn_id"]] for r in approvals if r["turn_id"] in cards), *(r["task_ref"] for r in access)}}

    def over(ref: str | None, row) -> bool:
        when = closed.get(ref) if ref else None
        return when is not None and row["created_at"] < when

    return ([r["id"] for r in approvals if over(cards.get(r["turn_id"]), r)],
            [r for r in access if over(r["task_ref"], r)])


async def settle(service, engine) -> None:
    """One pass. Costs two small reads while nothing is waiting."""
    from ..approval_resolution import cancel_request
    from .computer_access import drop_unneeded
    from ..dependencies import get_tool_approval_policy_store

    approvals, access = await asyncio.to_thread(find, engine)
    store = get_tool_approval_policy_store(service.config) if approvals else None
    for request_id in approvals:
        row = await asyncio.to_thread(store.requests.get_request, request_id)
        if row is not None:
            await cancel_request(store, row, reason="Its task was closed.", resolved_by=NOT_NEEDED_BY,
                                 resolved_via=RESOLVED_VIA_SYSTEM)
            log.info("Approval %s taken back: its task closed", request_id)
    await drop_unneeded(access)


__all__ = ["closed_at", "find", "settle"]
