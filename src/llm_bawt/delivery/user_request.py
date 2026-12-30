"""Whether the user wrote to the bot in the turn it is on (TASK-4242).

A bot may ring the user's phone only when they asked for it. This proves they
wrote, not what they asked: that reading stays the bot's, as with any request.
So a bot nobody wrote to can't ring, but one that misreads them can. It reads who
wrote what the turn was given: a message the user sent
counts, whether it started the turn or was added while it ran. Another bot, a
system notice and any wake-up don't, not even a schedule the user made by hand.
"""

from __future__ import annotations

from typing import NamedTuple

from sqlalchemy import text

from ..task_turn_context import is_approval_continuation_turn_id
from ..utils.bot_partition import sanitize_table_name

# A turn that goes on after an approval has a new id; each approval adds one.
_MAX_CONTINUATIONS = 50

_DELIVERED = text("""
    SELECT d.id, d.user_message_id, d.metadata_json FROM inter_bot_deliveries d
    WHERE (d.turn_id = :turn OR d.target_turn_id = :turn)
      AND COALESCE(d.delivery_mode, '') <> 'steer_rejected'
      AND d.author_entity_type = 'user' AND lower(d.author_entity_id) = :user
      AND d.status <> 'CANCELLED'
      AND NOT EXISTS (SELECT 1 FROM prompt_occurrences o WHERE o.delivery_id = d.id)
    ORDER BY d.created_at DESC LIMIT 1
""")
# What the user typed into a running turn is only in the turn's history. One
# that also has a delivery is judged there.
_ADDED = text("""
    SELECT m.id FROM messages m
    WHERE m.bot_id = :storage AND m.interrupt_source_message_id = :trigger AND m.role = 'user'
      AND m.author_entity_type = 'user' AND lower(m.author_entity_id) = :user
      AND NOT EXISTS (SELECT 1 FROM inter_bot_deliveries d WHERE d.user_message_id = m.id)
      AND m.timestamp > COALESCE((SELECT o.timestamp FROM messages o WHERE o.bot_id = :storage AND o.id = :after), 0)
    ORDER BY m.timestamp DESC LIMIT 1
""")
# A turn the app ran straight from the user's request has no delivery.
_TRIGGER = text("""
    SELECT t.bot_id, t.trigger_message_id,
           NOT EXISTS (SELECT 1 FROM inter_bot_deliveries d WHERE d.turn_id = t.id) AS direct
    FROM turn_logs t WHERE t.id = :turn AND t.trigger_message_id IS NOT NULL
""")
_DIRECT = text("""
    SELECT m.id FROM messages m
    WHERE m.bot_id = :storage AND m.id = :message AND m.role = 'user'
      AND m.author_entity_type = 'user' AND lower(m.author_entity_id) = :user
""")


class UserRequest(NamedTuple):
    id: str
    #: The id the window that sent it knows it by.
    message_id: str
    #: Known to be typed in a chat, not said on a call.
    typed: bool


def user_request_id(engine, turn_id: str, user_id: str) -> str | None:
    """The id of the user's latest own message in this turn, or None if it has none."""
    asked = user_request(engine, turn_id, user_id)
    return asked.id if asked else None


def user_request(engine, turn_id: str, user_id: str) -> UserRequest | None:
    """The user's latest own message in this turn, or None if it has none."""
    with engine.connect() as conn:
        for _ in range(_MAX_CONTINUATIONS):
            if not is_approval_continuation_turn_id(turn_id):
                break
            turn_id = conn.execute(text("SELECT parent_turn_id FROM turn_logs WHERE id = :turn"),
                                   {"turn": turn_id}).scalar()
        if not turn_id:
            return None
        params = {"turn": turn_id, "user": user_id.strip().lower()}
        delivered = conn.execute(_DELIVERED, params).first()
        trigger = conn.execute(_TRIGGER, {"turn": turn_id}).first()
        if trigger is not None:
            history = {"storage": sanitize_table_name(trigger.bot_id or ""), "user": params["user"]}
            if added := conn.execute(_ADDED, {**history, "trigger": trigger.trigger_message_id,
                                              "after": delivered and delivered.user_message_id}).scalar():
                return UserRequest(added, added, typed=True)
        if delivered is not None:
            meta = delivered.metadata_json
            chat = meta.get("ordinary_chat") if isinstance(meta, dict) else None
            return UserRequest(delivered.id, delivered.user_message_id,
                               typed=isinstance(chat, dict) and not chat.get("voice_input"))
        if trigger is None or not trigger.direct:
            return None
        direct = conn.execute(_DIRECT, {**history, "message": trigger.trigger_message_id}).scalar()
        return UserRequest(direct, direct, typed=False) if direct else None
