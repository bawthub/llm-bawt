"""One ops approval as the card the app shows."""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

from pydantic import BaseModel

from ..ops.validation import display_args


class OpsApprovalCard(BaseModel):
    request_id: str
    requested_by: str
    created_at: datetime | None
    severity: str
    operation: str
    title: str | None
    risk_level: str | None
    args: Any


def ops_approval_card(row) -> OpsApprovalCard | None:
    """The listing view of one card, or None when its snapshot can't be shown safely."""
    try:
        snapshot = json.loads(row.operations_snapshot_json or "null")
        operation = snapshot["operation"]
        args = display_args(snapshot["resolved_args"], json.dumps(snapshot["schema"]))
        if isinstance(snapshot.get("sequence"), dict):
            # Reuse each step's bound, child-schema-redacted display_args.
            args = {**args, "steps": [
                {"operation": step["snapshot"]["operation"]["slug"], "args": step["display_args"]}
                for step in snapshot["sequence"]["steps"]]}
        slug = operation["slug"]
    except (TypeError, KeyError, ValueError, AttributeError):
        return None
    if not isinstance(slug, str) or not slug:
        return None
    return OpsApprovalCard(
        request_id=row.id, requested_by=row.bot_id, created_at=row.created_at,
        severity=row.severity or "medium", operation=slug, title=operation.get("title"),
        risk_level=operation.get("risk_level"), args=args)
