"""Idle inbox batching: one turn drains a target's contiguous plain backlog.

TASK-1252 S1. When a bot is idle and its FIFO head is about to start a
fallback turn, the queued rows directly behind it ride the same turn instead
of each starting their own. The head stays the turn's one owner: its turn_id,
reservation, lease, heartbeat, recovery and restart retry are unchanged.
Followers are marked ``DISPATCHING`` with ``delivery_mode='batched'`` and
``batch_head_id``, carry no lease, and never head the queue. A database
trigger (migration 0029) settles them with their head, as one unit, on every head status
change (any code path): head DELIVERED -> followers DELIVERED; head QUEUED,
or FAILED pending a restart retry -> followers released to QUEUED; any other
FAILED or CANCELLED -> followers take the same terminal status.

A user's own message heads a batch of its own kind (:mod:`.user_batch`): their
waiting messages become one message, and bots' ride along, labelled.

On by default for agent bots (TASK-4172); the ``inbox_batch`` runtime setting
turns it off per bot or globally. Only plain rows join a batch; a waited send, steer-only, reset, scheduled,
routed, approval, voice, Send-now or control row ends the batch, as does a
different user or a non-text message. The head is always admitted.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from sqlalchemy import text as sa_text

from .settle import FAILED, settle_where
from .ledger import DeliveryTransitionEvents
from .live_call_hold import PASSES_CALL_KEY
from ..bot_types import normalize_bot_type
from ..prompts.text import prompt_text
from ..setting_definitions import SETTING_DEFINITIONS

if TYPE_CHECKING:
    from .record import DeliveryRecord

SETTING_KEY = "inbox_batch"
# TASK-4172: on a busy night a quarter of batches hit the old cap of 8 and left
# about 8 more messages behind, well under MAX_CHARS.
MAX_ROWS = 20
MAX_CHARS = 24_000
# The line above each message in a combined prompt. A saved message that has one
# holds several senders' text, whoever its author is (TASK-5061).
MEMBER_LINE = re.compile(r"^--- \d+/\d+ · delivery \S+ ---$", re.MULTILINE)

# Metadata keys that mark a row as needing its own turn.
_SOLO_METADATA = (
    "ordinary_chat", "prompt_schedule", "message_route", "new_session_intent",
    "new_session_seed", "control", "send_now", "approval_request_id",
    "approval_continuation_id", "ops_resume", "original_delivery_id",
    "failed_delivery_id", "reply_ending", "whole_reply",
)
# Payload keys that mark a row as needing its own turn.
_SOLO_PAYLOAD = (
    "steer_only", "voice_input", "session_id", "inter_bot_reset_only",
    "inter_bot_session_policy", "inter_bot_seed_session_id",
)


def enabled(conn, target: str) -> bool:
    """The bot's ``inbox_batch`` runtime setting, read in the claim transaction.

    With no saved value, an agent bot gets the setting's default and any other
    bot is off. Off when the settings table doesn't exist yet (a store that never
    bootstrapped runtime settings), so the claim never fails on it.
    """
    if conn.execute(sa_text("SELECT to_regclass('runtime_settings')")).scalar() is None:
        return False
    rows = conn.execute(sa_text("""
        SELECT value_json FROM runtime_settings
        WHERE key=:key AND ((scope_type='bot' AND scope_id=:target)
                            OR (scope_type='global' AND scope_id='*'))
        ORDER BY CASE WHEN scope_type='bot' THEN 0 ELSE 1 END, id DESC
    """), {"target": target, "key": SETTING_KEY})
    for row in rows:
        try:
            value = json.loads(row[0])
        except (TypeError, ValueError):
            return False
        if value is not None:
            return value is True
    if SETTING_DEFINITIONS[SETTING_KEY].default is not True:
        return False
    profile = conn.execute(sa_text(
        "SELECT bot_type, agent_backend FROM bot_profiles WHERE slug=:bot"
    ), {"bot": target}).mappings().first()
    return profile is not None and normalize_bot_type(
        profile["bot_type"], profile["agent_backend"]) == "agent"


def _as_dict(value: Any) -> dict[str, Any]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            return {}
    return value if isinstance(value, dict) else {}


def last_text(payload: dict[str, Any]) -> str | None:
    """The row's final user message text, or None if it is not plain text."""
    messages = payload.get("messages") or []
    if not messages or not isinstance(messages[-1], dict):
        return None
    content = messages[-1].get("content")
    return content if isinstance(content, str) else None


def runs_alone(meta: dict[str, Any], *, session_policy: str | None, task_id: str | None,
               message_kind: str | None) -> bool:
    """Whether a row with these fields asks for a turn of its own."""
    from .session_choice import routes_to_card

    # Context maintenance (/compact) must reach the harness verbatim.
    # TASK-3261: a send asking for another session (task or fresh) runs alone.
    return ((session_policy or "continue") != "continue" or message_kind == "CONTEXT_MAINTENANCE"
            or bool(meta.get("context_action")) or routes_to_card(task_id, message_kind, meta)
            or any(meta.get(key) for key in _SOLO_METADATA))


def plain(row: dict[str, Any], *, user_id: str, config, connection=None) -> bool:
    """Whether ``row`` may share a turn with other rows. A caller holding a ``connection`` passes it."""
    from .user import resolve_delivery_user

    payload, meta = _as_dict(row.get("payload_json")), _as_dict(row.get("metadata_json"))
    if runs_alone(meta, session_policy=row.get("session_policy"), task_id=row.get("task_id"),
                  message_kind=row.get("message_kind")):
        return False
    if payload.get("reply_mode") == "waited" or any(payload.get(key) for key in _SOLO_PAYLOAD):
        return False
    if last_text(payload) is None:
        return False
    try:
        return resolve_delivery_user(config, payload.get("user"), connection=connection) == user_id
    except ValueError:
        return False


def take_followers(conn, head: dict[str, Any], *, user_id: str, config) -> list[dict[str, Any]]:
    """Lock and return the plain QUEUED rows directly behind ``head``.

    Caller holds the target admission lock and has decided ``head`` starts an
    idle turn. Stops at the first row that is not ready, not plain, or would
    exceed the row or character cap; the head itself is always admitted. One
    the user sent past their live call takes the rows it overtook as well, and
    leaves out only those that can't join: the call would hold the rest.
    """
    from ..service.approval_fanout import claim_fence
    from . import user_batch

    if head.get("delivery_mode") == "turn" and head.get("transport_accepted_at") is not None:
        # This claim reattaches to a run that already has its prompt. Only the
        # rows that were in it may be settled by it; a newer one never reached it.
        return [dict(row) for row in conn.execute(sa_text("""
            SELECT * FROM inter_bot_deliveries
            WHERE batch_head_id=:head AND target_bot_id=:target AND status='QUEUED'
              AND delivery_mode IS NULL AND transport_accepted_at IS NULL
            ORDER BY (author_entity_type='user' AND metadata_json->'ordinary_chat' IS NOT NULL) DESC, ordinal
            FOR UPDATE
        """), {"head": head["id"], "target": head["target_bot_id"]}).mappings()]
    if user_batch.is_user_chat(head):
        return user_batch.take_followers(conn, head, user_id=user_id, config=config, fence=claim_fence)
    head_text = last_text(_as_dict(head.get("payload_json")))
    if head_text is None or not plain(head, user_id=user_id, config=config, connection=conn):
        return []
    past_call = bool(_as_dict(head.get("metadata_json")).get(PASSES_CALL_KEY))
    rows = conn.execute(sa_text("""
        SELECT * FROM inter_bot_deliveries
        WHERE target_bot_id=:target AND lane='normal' AND id <> :head
          AND (ordinal > :ordinal OR :everything)
          AND status IN ('QUEUED','STEERING','DISPATCHING')
        ORDER BY ordinal
        FOR UPDATE
    """), {"target": head["target_bot_id"], "ordinal": head["ordinal"],
           "head": head["id"], "everything": past_call}).mappings().all()
    taken: list[dict[str, Any]] = []
    total = len(head_text)
    for row in rows:
        if len(taken) + 1 >= MAX_ROWS:
            break
        if (row["status"] != "QUEUED" or row.get("delivery_mode") is not None
                or row.get("next_retry_at") is not None or carries_files(row)
                or not plain(row, user_id=user_id, config=config, connection=conn)
                or row["available_at"] > datetime.now(timezone.utc) or claim_fence(conn, row) is not None):
            if past_call:
                continue
            break
        total += len(last_text(_as_dict(row["payload_json"])) or "")
        if total > MAX_CHARS:
            break
        taken.append(dict(row))
    return taken


def carries_files(row: Any) -> bool:
    """Whether a row brings files. A shared turn takes only its head's, so it needs its own."""
    from .images import payload_steer_attachment_ids

    return payload_steer_attachment_ids(_as_dict(row.get("payload_json"))) != []


def combined_prompt(conn, head: dict[str, Any], followers: list[dict[str, Any]]) -> str:
    """One user message carrying every batched message, oldest first."""
    rows = [head, *followers]
    parts = [
        prompt_text("inter_bot.inbox_batch", variables={"count": len(rows)}, connection=conn)
    ]
    for index, row in enumerate(rows, 1):
        text = last_text(_as_dict(row["payload_json"])) or ""
        parts.append(f"--- {index}/{len(rows)} · delivery {row['id']} ---\n{text}")
    return "\n\n".join(parts)


def attach(conn, head: dict[str, Any], followers: list[dict[str, Any]],
           payload: dict[str, Any]) -> tuple[dict[str, Any], str]:
    """Mark ``followers`` as riding ``head``'s turn; return the batch payload and prompt.

    On the user's own head the prompt is their message alone. Bots' parts are
    read from their held rows when the turn is prepared.
    """
    from . import user_batch

    if user_batch.is_user_chat(head):
        prompt = user_batch.joined_text(head, followers)
        payload = user_batch.turn_payload(payload, followers)
    else:
        prompt = combined_prompt(conn, head, followers)
    ids = [f["id"] for f in followers]
    updated = conn.execute(sa_text("""
        UPDATE inter_bot_deliveries SET status='DISPATCHING', delivery_mode='batched',
            batch_head_id=:head_id, target_turn_id=:turn_id,
            dispatch_started_at=now(), next_retry_at=NULL, last_error=NULL, updated_at=now()
        WHERE id = ANY(:ids) AND status='QUEUED'
        RETURNING *
    """), {"head_id": head["id"], "turn_id": head["turn_id"], "ids": ids}).mappings().all()
    DeliveryTransitionEvents.stage(conn, *updated, reason_code="inbox_batched")
    conn.execute(sa_text("""
        UPDATE inter_bot_deliveries SET metadata_json=COALESCE(metadata_json, '{}'::jsonb)
            || jsonb_build_object('batch_member_ids', CAST(:ids AS jsonb),
                                  'batch_prompt', CAST(:prompt AS text))
        WHERE id=:id
    """), {"id": head["id"], "ids": json.dumps(ids), "prompt": prompt})
    messages = list(payload.get("messages") or [])
    messages[-1] = {**messages[-1], "content": prompt}
    return {**payload, "messages": messages, "inter_bot_delivery_ids": [head["id"], *ids]}, prompt


def stage_followers(conn, head_id: str) -> None:
    """Stage ledger events for followers the settle trigger moved in this transaction."""
    rows = conn.execute(sa_text("""
        SELECT * FROM inter_bot_deliveries
        WHERE batch_head_id=:id AND updated_at=now()
    """), {"id": head_id}).mappings().all()
    if rows:
        DeliveryTransitionEvents.stage(conn, *rows, reason_code="inbox_batch_settled")


def followers_of(engine, head_id: str) -> list[DeliveryRecord]:
    """The rows that rode, or last rode, ``head_id``'s turn, as they stand now."""
    if engine is None:
        return []
    from .record import DeliveryRecord
    with engine.connect() as conn:
        rows = conn.execute(sa_text(
            "SELECT * FROM inter_bot_deliveries WHERE batch_head_id=:id ORDER BY created_at, id"
        ), {"id": head_id}).mappings().all()
    return [DeliveryRecord.from_mapping(row) for row in rows]


def riders(engine, head_id: str) -> list[dict[str, Any]]:
    """The rows riding ``head_id``'s turn now, whole, in the order they were sent."""
    with engine.connect() as conn:
        return _held_rows(conn, head_id)


def carried_others(engine, retry_id: str) -> list[dict[str, Any]]:
    """Bots' rows that ``retry_id`` repeats as their senders' own messages (:func:`settle_retry`)."""
    with engine.connect() as conn:
        return [dict(row) for row in conn.execute(sa_text("""
            SELECT d.* FROM inter_bot_deliveries k
            JOIN inter_bot_deliveries d ON k.metadata_json->'batch_other_ids' ? d.id
                AND d.metadata_json->>'batch_carried_by'=k.id AND d.target_bot_id=k.target_bot_id
            WHERE k.id=:id ORDER BY d.ordinal
        """), {"id": retry_id}).mappings()]


def release(engine, head_id: str, delivery_id: str) -> DeliveryRecord:
    """Put one rider of ``head_id``'s turn back in the queue: the turn goes on without it."""
    values = {"head": head_id, "id": delivery_id}
    with engine.begin() as conn:
        row = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='QUEUED', delivery_mode=NULL, batch_head_id=NULL,
                target_turn_id=NULL, available_at=now(), next_retry_at=NULL,
                metadata_json=metadata_json - 'batch_carried_by',
                last_error='released: its message could not be saved', updated_at=now()
            WHERE id=:id AND ((batch_head_id=:head AND status='DISPATCHING' AND delivery_mode='batched')
                              OR (status='FAILED' AND metadata_json->>'batch_carried_by'=:head))
            RETURNING *
        """), values).mappings().first()
        if row is None:
            raise RuntimeError(f"delivery {delivery_id} no longer rides {head_id}")
        DeliveryTransitionEvents.stage(conn, row, reason_code="inbox_batch_settled")
        for key in ("batch_member_ids", "batch_carried_ids", "batch_other_ids"):
            conn.execute(sa_text("""
                UPDATE inter_bot_deliveries
                SET metadata_json=jsonb_set(metadata_json, ARRAY[:key], (metadata_json->:key) - CAST(:id AS text))
                WHERE id=:head AND jsonb_typeof(metadata_json->:key)='array'
            """), {**values, "key": key})
    from .record import DeliveryRecord
    return DeliveryRecord.from_mapping(row)


def _held_rows(conn, head_id: str) -> list[dict[str, Any]]:
    return [dict(row) for row in conn.execute(sa_text(
        f"SELECT d.* FROM inter_bot_deliveries d WHERE {_HELD_FOLLOWERS} ORDER BY d.ordinal"
    ), {"id": head_id}).mappings()]


def hold(conn, head_id: str) -> None:
    """Keep ``head_id``'s followers held through its FAILED write in this transaction."""
    conn.execute(sa_text("SELECT set_config('llm_bawt.batch_hold', :id, true)"), {"id": head_id})


_HELD_FOLLOWERS = "d.batch_head_id=:id AND d.status='DISPATCHING' AND d.delivery_mode='batched'"


def _with_batch(text: str, head_text: str, batch: str) -> str:
    """The retry's ``text``, which ends with the head's own, carrying the whole ``batch`` there instead."""
    return f"{text[:len(text) - len(head_text)]}{batch}" if text.endswith(head_text) else f"{text}\n\n{batch}"


def settle_retry(conn, head_id: str, *, shutdown: bool, child: Any | None) -> Any | None:
    """Settle a FAILED head's held followers once its restart retry is decided.

    A retry child carries the whole ordered batch prompt, and the followers end
    FAILED pointing at it (one owner, original order). Bots' parts of a user's
    turn stay their own rows, which the child names (:func:`carried_others`). A host shutdown whose
    retry was refused or errored releases the followers to QUEUED, so nothing
    is lost; any other failure ends them with their head.
    """
    from . import user_batch

    head = conn.execute(sa_text(
        "SELECT metadata_json, last_error FROM inter_bot_deliveries WHERE id=:id"
    ), {"id": head_id}).mappings().first()
    meta = _as_dict(head["metadata_json"]) if head else {}
    if "batch_member_ids" not in meta:
        return child
    if child is not None:
        carried = conn.execute(sa_text(
            "SELECT payload_json FROM inter_bot_deliveries WHERE id=:id FOR UPDATE"
        ), {"id": child.id}).scalar_one()
        payload = _as_dict(carried)
        messages = list(payload.get("messages") or [])
        original = conn.execute(sa_text(
            "SELECT * FROM inter_bot_deliveries WHERE id=:id"), {"id": head_id}).mappings().one()
        head_text = last_text(_as_dict(original["payload_json"])) or ""
        batch = meta.get("batch_prompt") or ""
        others: list[str] = []
        if user_batch.is_user_chat(original):
            held = _held_rows(conn, head_id)
            payload = user_batch.turn_payload(payload, held)
            messages = list(payload.get("messages") or [])
            others = [row["id"] for row in held if not user_batch.is_user_chat(row)]
        if messages and isinstance(messages[-1].get("content"), str):
            messages[-1] = {**messages[-1], "content": _with_batch(messages[-1]["content"], head_text, batch)}
            payload["messages"] = messages
        from .record import DeliveryRecord
        members = list(meta["batch_member_ids"])
        # TASK-4706: a member can itself be a restart retry carrying others.
        # Point those at the new child too, so ``batch_carried_by`` always
        # names the delivery that decides their outcome.
        members += conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET last_error=:error,
                metadata_json=metadata_json || jsonb_build_object('batch_carried_by', CAST(:child AS text))
            WHERE id IN (
                SELECT jsonb_array_elements_text(m.metadata_json->'batch_carried_ids')
                FROM inter_bot_deliveries m
                WHERE m.id=ANY(:ids) AND jsonb_typeof(m.metadata_json->'batch_carried_ids')='array')
              AND status='FAILED' AND metadata_json->>'batch_carried_by'=ANY(:ids)
            RETURNING id
        """), {"error": f"carried by restart retry {child.id}", "child": child.id,
              "ids": members}).scalars().all()
        message = _with_batch(child.message or "", head_text, batch)
        updated_child = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET payload_json=CAST(:payload AS jsonb), message=:message,
                -- The head's batch keys were copied with its metadata; the child
                -- is not a batch head and its own payload is the prompt to send.
                metadata_json=(COALESCE(metadata_json, '{}'::jsonb)
                    - 'batch_member_ids' - 'batch_prompt')
                    || jsonb_build_object('batch_carried_ids', CAST(:ids AS jsonb),
                                          'batch_other_ids', CAST(:others AS jsonb))
            WHERE id=:id RETURNING *
        """), {"id": child.id, "payload": json.dumps(payload), "message": message,
              "ids": json.dumps(members), "others": json.dumps(others)}).mappings().one()
        child = DeliveryRecord.from_mapping(updated_child)
        settle_where(conn, FAILED, _HELD_FOLLOWERS, {"id": head_id},
                     error=f"carried by restart retry {child.id}",
                     metadata={"batch_carried_by": child.id}, reason_code="inbox_batch_carried")
    elif shutdown:
        rows = conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='QUEUED', delivery_mode=NULL,
                target_turn_id=NULL, available_at=now(), next_retry_at=NULL,
                last_error='released: inbox batch head was not restart-retried', updated_at=now()
            WHERE batch_head_id=:id AND status='DISPATCHING' AND delivery_mode='batched'
            RETURNING *
        """), {"id": head_id}).mappings().all()
        DeliveryTransitionEvents.stage(conn, *rows, reason_code="inbox_batch_settled")
    else:
        settle_where(conn, FAILED, _HELD_FOLLOWERS, {"id": head_id},
                     error=head["last_error"] or "inbox batch head ended",
                     reason_code="inbox_batch_settled")
    conn.execute(sa_text("""
        UPDATE inter_bot_deliveries
        SET metadata_json = metadata_json - 'batch_member_ids' - 'batch_prompt'
        WHERE id=:id
    """), {"id": head_id})
    return child
