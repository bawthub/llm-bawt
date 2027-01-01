"""What BawtHub writes of a bot's reply itself: its last paragraph (TASK-5155), or all of it (TASK-5158).

For words a person has to get exactly, which a small model drops or garbles. The
notice that asks for the reply carries them in its metadata. They are ordinary
reply text, so the live chat, the saved message and the spoken reply all get them.
A reply that failed, was stopped or says nothing gets no last paragraph.

An agent keeps its own transcript, which ends where its model stopped writing, so
its next turn is told what was added. A whole reply starts no transcript: the
chat's next turn opens one from the saved messages, which have it.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from typing import Any

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..statuses import TURN_SUCCEEDED
from ..tools.cut_off_note import cut_off_ending
from ..working_memory.turn import append_to_last_user, is_maintenance_command

log = logging.getLogger(__name__)

#: Metadata of the delivery that asks for the reply. Such a delivery gets its own turn.
METADATA_KEY = "reply_ending"
#: The same, for a whole reply in the bot's name. No model is asked.
WHOLE_KEY = "whole_reply"
NOTE_KEY = "chat.reply_ending_added"
#: How many of the bot's latest turns are searched for this chat's last one.
_RECENT_TURNS = 50


def written_for(service: Any, request: Any) -> tuple[str | None, str | None]:
    """The whole reply to ``request``, and the paragraph it must end with, where BawtHub writes them. Never raises."""
    delivery_id = getattr(request, "inter_bot_delivery_id", None)
    if not delivery_id:
        return None, None
    try:
        metadata = getattr(service.dispatcher.store.get(delivery_id), "metadata", None) or {}
        return metadata.get(WHOLE_KEY), metadata.get(METADATA_KEY)
    except Exception:
        log.warning("reply words of delivery %s unreadable", delivery_id, exc_info=True)
        return None, None


def ending_of_turn(engine: Any, turn_id: str) -> str | None:
    """The same, for a turn rebuilt after a restart. Never raises."""
    try:
        with engine.connect() as conn:
            return conn.execute(text(
                "SELECT metadata_json ->> 'reply_ending' FROM inter_bot_deliveries WHERE turn_id = :id"),
                {"id": turn_id}).scalar()
    except Exception:
        log.warning("reply ending of turn %s unreadable", turn_id, exc_info=True)
        return None


def with_reply_ending(stream: Iterable[Any], ending: str, stopped: Callable[[], bool]) -> Iterator[Any]:
    """``stream``, then ``ending`` when the reply has text and wasn't stopped. A failure passes through."""
    said = ""
    try:
        for item in stream:
            if isinstance(item, str):
                said += item
            yield item
    finally:
        close = getattr(stream, "close", None)
        if close is not None:
            close()
    if not stopped() and (added := cut_off_ending(said, ending)):
        yield added


def _last_ending(engine: Any, *, bot_id: str, session_id: str, turn_id: str) -> str | None:
    """What was added to the last reply the agent gave in this chat, if anything."""
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT d.metadata_json ->> 'reply_ending'
            FROM (SELECT * FROM (
                      SELECT id, created_at, history_session_id, agent_request_id, status FROM turn_logs
                      WHERE bot_id = :bot ORDER BY created_at DESC, id DESC LIMIT :recent) recent
                  WHERE history_session_id = :session AND id <> :turn
                    AND agent_request_id IS NOT NULL AND status = ANY(:succeeded)
                  ORDER BY created_at DESC, id DESC LIMIT 1) last
            JOIN inter_bot_deliveries d ON d.turn_id = last.id
        """), {"bot": bot_id, "session": session_id, "turn": turn_id, "recent": _RECENT_TURNS,
               "succeeded": list(TURN_SUCCEEDED)}).scalar()


def tell_what_was_added(ctx: Any, messages: list) -> list:
    """``messages``, with what BawtHub added to the agent's last reply in this chat. Never raises."""
    session_id = str((ctx.thread_binding or {}).get("thread_session_id") or "").strip()
    # A conversation that starts fresh is seeded with the saved reply, which has it.
    if not session_id or ctx.inject_seed_messages is not None or is_maintenance_command(ctx.user_prompt):
        return messages
    try:
        ending = _last_ending(ctx.svc._turn_log_store.engine, bot_id=ctx.bot_id, session_id=session_id,
                              turn_id=ctx.turn_log_id)
        if not ending:
            return messages
        return append_to_last_user(messages, prompt_text(NOTE_KEY, ctx.bot_id, {"ending": ending}))
    except Exception:
        log.warning("reply ending not carried into %s", ctx.turn_log_id, exc_info=True)
        return messages
