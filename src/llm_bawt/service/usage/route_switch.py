"""A turn that ran out of quota and finished on the bot's fallback route (TASK-4798).

``token_usage.route_switch`` says when it moved and holds both parts. A Claude
bot moves inside one turn, so the bridge reports what each route used. A Codex
bot's turn fails and a follow-up turn answers on the Claude fallback; that turn
points at the failed one (``from.turn_id``), which keeps its own usage.

The turn's top-level usage, and ``turn_logs.model``, are the route that finished
it. ``turn_request_totals`` stays the whole turn's.
"""
from __future__ import annotations

import json
import logging
from datetime import timezone
from typing import Any

from sqlalchemy import text

from ...model_catalog import ModelResolutionError
from ..turn_usage import access_path_snapshot, catalog_turn_cost, classify_turn_cost

log = logging.getLogger(__name__)


def _as_dict(value: Any) -> dict:
    return value if isinstance(value, dict) else {}


def route_switch(usage: Any) -> dict | None:
    found = _as_dict(usage).get("route_switch")
    return found if isinstance(found, dict) else None


def earlier_part(usage: Any) -> dict | None:
    """What this turn itself used before it moved, as a usage record of its own.

    None when it never moved, when the first route refused it before any request,
    or when the earlier part is another turn with its own record.
    """
    before = _as_dict((route_switch(usage) or {}).get("from"))
    if not before or before.get("turn_id"):
        return None
    return before if _as_dict(before.get("turn_request_totals")).get("requests") else None


def finishing_part(usage: dict) -> dict:
    """The usage record of the route that finished the turn; the whole turn if it never moved."""
    totals = _as_dict((route_switch(usage) or {}).get("to")).get("turn_request_totals")
    return {**usage, "turn_request_totals": totals} if isinstance(totals, dict) else usage


def _target_ref(catalog: Any, target: dict) -> str:
    if target.get("ref"):
        return target["ref"]
    try:
        return catalog.resolve_endpoint(target.get("endpoint_id"), harness="claude-code").ref
    except (AttributeError, ModelResolutionError):
        # Deleted while the turn ran: name what the bridge was told to use.
        log.warning("Fallback endpoint %s is not in the catalog", target.get("endpoint_id"))
        return f"{target.get('model')}@{target.get('access_path')}"


def _path_facts(catalog: Any, ref: str | None, path: Any) -> dict:
    return path if isinstance(path, dict) else access_path_snapshot(catalog, ref) or {"key": path}


def _nothing_sent(part: dict) -> bool:
    return _as_dict(part.get("turn_request_totals")).get("requests") == 0


def name_routes(usage: dict, *, model_ref: str | None, catalog: Any) -> tuple[dict, str | None]:
    """The switched turn with both routes named and its first part priced, and the finishing route.

    ``model_ref`` is the route the turn started on.
    """
    switch = route_switch(usage)
    if switch is None or not isinstance(switch.get("to"), dict):
        return usage, model_ref
    before, target = dict(_as_dict(switch.get("from"))), dict(switch["to"])
    before["ref"] = before.get("ref") or model_ref
    before["access_path"] = _path_facts(catalog, before["ref"], before.get("access_path"))
    target["ref"] = _target_ref(catalog, target)
    target["access_path"] = _path_facts(catalog, target["ref"], target.get("access_path"))
    if not before.get("turn_id"):
        if before.get("total_cost_usd") is None:
            priced = 0.0 if _nothing_sent(before) else catalog_turn_cost(before, catalog, before["ref"])
            if priced is not None:
                before.update(total_cost_usd=priced, cost_source="catalog_pricing")
        before = classify_turn_cost(before)
    if usage.get("total_cost_usd") is None and _nothing_sent(target):
        # The turn ended before its fallback run asked for anything.
        usage = {**usage, "total_cost_usd": 0.0, "cost_source": "catalog_pricing"}
    return {
        **usage, "access_path": target["access_path"],
        "route_switch": {**switch, "from": before, "to": target},
    }, target["ref"]


def finishing_ref(token_usage_json: str | None, model_ref: str | None) -> str | None:
    """The route to record as the turn's model once it ended."""
    usage = json.loads(token_usage_json) if token_usage_json else None
    target = _as_dict((route_switch(usage) or {}).get("to"))
    return target.get("ref") or model_ref


def link_follow_up(session: Any, row: Any) -> None:
    """Point a quota follow-up turn at the turn that ran out, before its usage is read."""
    from ..quota_fallback import METADATA_KEY

    if session.get_bind().dialect.name != "postgresql" or not row.token_usage_json:
        return
    failed = session.execute(text(f"""
        SELECT f.id, f.model, f.ended_at, f.token_usage_json
        FROM inter_bot_deliveries d JOIN turn_logs f ON f.id = d.metadata_json->>'{METADATA_KEY}'
        WHERE d.turn_id = :turn
    """), {"turn": row.id}).first()
    if failed is None or failed.ended_at is None:
        return
    usage = json.loads(row.token_usage_json)
    failed_usage = json.loads(failed.token_usage_json) if failed.token_usage_json else {}
    path = _as_dict(failed_usage.get("access_path")) or {"key": (failed.model or "").partition("@")[2] or None}
    ended = failed.ended_at if failed.ended_at.tzinfo else failed.ended_at.replace(tzinfo=timezone.utc)
    usage["route_switch"] = {
        "at_ms": int(ended.timestamp() * 1000),
        "from": {"turn_id": failed.id, "ref": failed.model, "access_path": path},
        "to": {"ref": row.model, "access_path": usage.get("access_path")},
    }
    row.token_usage_json = json.dumps(usage, ensure_ascii=False)
