"""``auto`` deliveries: steer only into a turn on the same card (TASK-2773).

A bot-to-bot send that names no delivery mode is ``auto``. It is stored as a
steer row (``prefer_steer`` true) carrying :data:`AUTO_KEY`. At claim time,
under the target lock, the dispatcher decides:

* target idle: start one turn, exactly like any other row;
* target running a turn the app attributes to the same task as the row's
  ``task_id`` (``turn_task.resolve_turn_tasks``, the same attribution the
  fleet chips show as "busy TASK-N"): steer that turn;
* anything else (another card, no attributed card, an untagged message):
  the row becomes a plain wait-for-turn-end row for good, so it starts the
  target's next turn after the current one ends and keeps FIFO order with
  other waiting rows.

The conversion is permanent on purpose: once a message has been held for the
next turn, a later re-attribution of the running turn does not pull it back
in. Explicit ``steer_or_idle``, ``steer_only`` and ``when_idle`` rows never
carry the key and are untouched.
"""

from __future__ import annotations

import json
from typing import Any, Mapping

from sqlalchemy import text

AUTO = "auto"
AUTO_KEY = "steer_same_task"  # the stored payload flag


def is_auto(payload: Mapping[str, Any] | None) -> bool:
    payload = payload or {}
    return bool(payload.get(AUTO_KEY)) and payload.get("prefer_steer", True) is not False


def on_same_card(conn, active: Mapping[str, Any] | None, task_id: Any) -> bool:
    """True when the running turn is attributed to the row's task."""
    from .turn_task import normalize_task_ref, resolve_turn_tasks

    wanted = normalize_task_ref(task_id)
    if active is None or wanted is None:
        return False
    found = resolve_turn_tasks(conn, turn_ids=[str(active["id"])])
    return bool(found) and normalize_task_ref(found[0].task_ref) == wanted


def hold_for_next_turn(conn, head: Mapping[str, Any]) -> dict[str, Any] | None:
    """Turn an ``auto`` row into a wait-for-turn-end row; return the locked row."""
    payload = head.get("payload_json") or {}
    if isinstance(payload, str):
        payload = json.loads(payload)
    payload = {**payload, "prefer_steer": False, AUTO_KEY: "held"}
    row = conn.execute(text("""
        UPDATE inter_bot_deliveries SET payload_json=CAST(:payload AS jsonb),
            updated_at=CURRENT_TIMESTAMP
        WHERE id=:id AND status='QUEUED' RETURNING *
    """), {"id": head["id"], "payload": json.dumps(payload)}).mappings().first()
    return dict(row) if row is not None else None
