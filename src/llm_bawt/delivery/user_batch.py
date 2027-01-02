"""The batch of a user's own message: everything waiting for the bot, in one turn.

When the row about to start a turn is the user's chat (``HEAD_ORDER`` puts it
first), their other waiting messages, typed or spoken, join it as paragraphs of
one message, and the plain bot messages that are waiting ride the same turn
(TASK-5186). Nothing a bot wrote is ever part of the user's message: it reaches
the model as a separate section that names each sender, and is saved as that
sender's own message.

:mod:`.batch` owns how followers are held and settled. This module only says
which rows join a user's head and what their turn then carries.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from copy import copy
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text as sa_text

from .images import MAX_IMAGES, payload_steer_attachment_ids
from ..prompts.text import prompt_text
from ..sessions.private_prompts import PROMPT_KEY, session_is_private

OTHERS_KEY = "inter_bot.waiting_with_user"

# Payload keys of a user's message that must keep a turn of its own.
_SOLO_PAYLOAD = (
    PROMPT_KEY, "steer_only", "send_past_freeze", "narrator_resume_heard", "answered_question_id",
    "parent_turn_id", "continuation_payload", "inter_bot_reset_only", "inter_bot_session_policy",
    "inter_bot_seed_session_id", "inter_bot_typed_follow_up",
)
# How the reply is made and heard. The turn takes them all from one message:
# the last one spoken, else the last one typed.
_REPLY_SETTINGS = (
    "tts_mode", "voice_input", "narrated", "own_narrator", "narrator_pronoun", "assistant_mode",
    "animations", "avatar_visible", "client_system_context",
)
# A moved call sends its ticket once, with the caller's first words.
_ONCE = ("call_handover", "call_handover_ticket", "call_pickup_said")


def _chat(row: Mapping[str, Any]) -> dict[str, Any] | None:
    from .batch import _as_dict

    chat = _as_dict(row.get("metadata_json")).get("ordinary_chat")
    return chat if isinstance(chat, dict) and row.get("author_entity_type") == "user" else None


def is_user_chat(row: Mapping[str, Any]) -> bool:
    """Whether the user typed or said this row to the bot."""
    return _chat(row) is not None


def shares_turn(conn, row: Mapping[str, Any]) -> bool:
    """Whether this message of the user's may share a turn with their others."""
    from .batch import _as_dict, last_text, runs_alone

    payload, meta = _as_dict(row.get("payload_json")), _as_dict(row.get("metadata_json"))
    return not (
        runs_alone({**meta, "ordinary_chat": None}, session_policy=row.get("session_policy"),
                   task_id=row.get("task_id"), message_kind=row.get("message_kind"))
        or meta.get("maintenance_user_queue") or any(payload.get(key) for key in _SOLO_PAYLOAD)
        or payload.get("reply_mode") == "waited"
        or last_text(payload) is None or (last_text(payload) or "").lstrip().startswith("/")
        or payload_steer_attachment_ids(payload) is None
        or session_is_private(conn, payload.get("session_id"))
    )


def waiting(conn, bot_id: str, head_id: str) -> list[Mapping[str, Any]]:
    """Every row but ``head_id`` still waiting for this bot, oldest first, locked."""
    return conn.execute(sa_text("""
        SELECT * FROM inter_bot_deliveries
        WHERE target_bot_id=:target AND lane='normal' AND status='QUEUED' AND id<>:head
        ORDER BY ordinal FOR UPDATE
    """), {"target": bot_id, "head": head_id}).mappings().all()


def take_followers(conn, head: Mapping[str, Any], *, user_id: str, config, fence) -> list[dict[str, Any]]:
    """The waiting rows that join the user's ``head``: their own, then bots'.

    Each group keeps its order and stops at its first row that can't join. No
    bot message from after the user's first such row joins: it stays behind
    that one, as it was sent. On a live call the bots' later ones pass one that
    can't join, since the call would hold them. ``fence(conn, row)`` names what else holds a row back.
    """
    from . import batch
    from .live_call_hold import held

    if not shares_turn(conn, head):
        return []
    author, active = head["author_entity_id"], active_session(conn, head["target_bot_id"], user_id)
    # A message that names no conversation is for the active one.
    session = _chat(head).get("session_id") or active
    head_payload = batch._as_dict(head["payload_json"])
    chars = len(batch.last_text(head_payload) or "")
    images = set(payload_steer_attachment_ids(head_payload) or [])
    now = datetime.now(timezone.utc)
    rows = waiting(conn, head["target_bot_id"], head["id"])
    taken: list[dict[str, Any]] = []

    def fits(row: Mapping[str, Any]) -> bool:
        nonlocal chars
        size = len(batch.last_text(batch._as_dict(row["payload_json"])) or "")
        if len(taken) + 2 > batch.MAX_ROWS or chars + size > batch.MAX_CHARS:
            return False
        chars += size
        return True

    stopped_at = None
    for row in rows:
        chat = _chat(row)
        if chat is None or row["author_entity_id"] != author:
            continue
        added = set(payload_steer_attachment_ids(batch._as_dict(row["payload_json"])) or [])
        # A run that refused a steer never had it. One a bridge may have
        # accepted (``steer``) is never put in a second turn here.
        if ((chat.get("session_id") or active) != session or row["available_at"] > now
                or row.get("delivery_mode") not in (None, "steer_rejected")
                or row.get("transport_accepted_at") is not None or not shares_turn(conn, row)
                or len(images | added) > MAX_IMAGES or not fits(row)):
            stopped_at = row["ordinal"]
            break
        images |= added
        taken.append(dict(row))
    if session != active:
        return taken  # bots' messages are never for a conversation the user reopened
    on_call = held(head["target_bot_id"])
    for row in rows:
        if is_user_chat(row):
            continue
        if ((stopped_at is not None and row["ordinal"] > stopped_at)
                or row.get("author_entity_type") == "user"
                or row.get("delivery_mode") is not None or row.get("next_retry_at") is not None
                or row["available_at"] > now
                or not batch.plain(dict(row), user_id=user_id, config=config, connection=conn)
                or batch.carries_files(row) or fence(conn, row) is not None
                or held_back(conn, row)):
            if on_call:
                continue
            break
        if not fits(row):
            break
        taken.append(dict(row))
    return taken


def active_session(conn, bot_id: str, user_id: str) -> str | None:
    return conn.execute(sa_text("""
        SELECT id FROM sessions WHERE bot_id=:bot AND user_id=:user AND status='active' AND ended_at IS NULL
    """), {"bot": bot_id, "user": user_id}).scalar()


def held_back(conn, row: Mapping[str, Any], *, own: bool = False) -> bool:
    """Whether a Stop or another hold keeps this row back; the user's own words pass their Stop.

    A live call doesn't: it holds bots' messages only until one message goes.
    """
    from .turn_gates import GateActor, gate_blocks
    from .user_stop_hold import hold_owner

    bot = row["target_bot_id"]
    return gate_blocks(conn, bot, GateActor("delivery_claim", row["turn_id"]),
                       exclude_owner_id=hold_owner(bot) if own else None) is not None


def joined_text(head: Mapping[str, Any], followers: Iterable[Mapping[str, Any]]) -> str:
    """The user's one message: what they typed and said, in order, and nobody else's words."""
    from .batch import _as_dict, last_text

    rows = [head, *(row for row in followers if is_user_chat(row))]
    texts = (last_text(_as_dict(row["payload_json"])) or "" for row in rows)
    return "\n\n".join(part for part in texts if part.strip())


def others_section(rows: Iterable[Mapping[str, Any]], *, bot_id: str | None, connection: Any = None) -> str | None:
    """What the bots riding the user's turn said, each part under its sender; None without any."""
    from .batch import _as_dict, last_text

    others = [row for row in rows if not is_user_chat(row)]
    if not others:
        return None
    parts = [prompt_text(OTHERS_KEY, bot_id, {"count": len(others)}, connection=connection)]
    for index, row in enumerate(others, 1):
        text = last_text(_as_dict(row["payload_json"])) or ""
        parts.append(f"--- {index}/{len(others)} · from {row['author_entity_type']} "
                     f"{row['author_entity_id']} · delivery {row['id']} ---\n{text}")
    return "\n\n".join([*parts, "--- end of messages from others ---"])


def with_others(messages: list, rows: Iterable[Mapping[str, Any]] | None, bot_id: str) -> list:
    """``messages`` with the others' section after the user's words, on the outbound copy only.

    The user's words are labelled too, so they can't read as the next sender's.
    """
    section = others_section(rows or (), bot_id=bot_id)
    if section is None:
        return messages
    index = next(i for i in range(len(messages) - 1, -1, -1) if messages[i].role == "user")
    told = copy(messages[index])
    words = f"--- from the user ---\n{told.content}\n\n--- end of the user's message ---\n\n" if told.content else ""
    told.content = f"{words}{section}"
    return [*messages[:index], told, *messages[index + 1:]]


def turn_payload(payload: dict[str, Any], followers: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """The head's request with the files and reply settings of the whole joined message."""
    from .batch import _as_dict

    members = [payload, *(_as_dict(row["payload_json"]) for row in followers if is_user_chat(row))]
    if len(members) == 1:
        return payload
    spoken = [member for member in members if member.get("voice_input")]
    settings = (spoken or members)[-1]
    merged = {key: value for key, value in payload.items()
              if key not in (*_REPLY_SETTINGS, *_ONCE)}
    merged.update({key: settings[key] for key in _REPLY_SETTINGS if key in settings})
    for member in members:
        if member.get("call_handover"):
            merged.update({key: member[key] for key in _ONCE if key in member})
    files = list(dict.fromkeys(
        asset for member in members for asset in payload_steer_attachment_ids(member) or []))
    if files:
        merged.pop("attachment_ids", None)
        messages = list(merged["messages"])
        messages[-1] = {**messages[-1], "attachment_ids": files}
        merged["messages"] = messages
    return merged


def speaking_message(engine, head_id: str) -> str | None:
    """The message whose call speaks the shared reply: the last one spoken, or None.

    Every spoken message has a call waiting for its answer. They share one
    reply, so only one of them says it.
    """
    if engine is None:
        return None
    with engine.connect() as conn:
        return conn.execute(sa_text("""
            SELECT user_message_id FROM inter_bot_deliveries
            WHERE (id=:id OR (batch_head_id=:id AND delivery_mode='batched'))
              AND author_entity_type='user' AND metadata_json->'ordinary_chat'->>'voice_input'='true'
            ORDER BY (id=:id), ordinal DESC LIMIT 1
        """), {"id": head_id}).scalar()
