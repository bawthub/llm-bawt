"""Calls Narrator speaks on: a live speech model, with the bot doing the work (TASK-4246).

A bot whose ``live_voice_model`` runtime setting names a model is answered on
calls by that model, in the voice ``live_voice_name`` names. It is Narrator, not
the bot (TASK-4696): it hands what the user asks to the bot as an ordinary turn
and tells them the short version of the reply. ``live_voice_answers`` says whether
it may answer what the chat already says. The voice backend runs the call; this
module gives it what to say it is and keeps the lines it spoke. The time is
charged in ``service/usage/live_voice.py``.

Such a line is stored as an ordinary message with an id starting ``lv-``, which
is how :func:`add_call_lines` finds what an agent's own transcript never saw.
The app's own Narrator speaks in the bot's voice, and its lines are kept the same way
with Narrator as their author: the short version of a reply (``service/calls/narration.py``)
has an id starting ``lv-own-``, and what the call did on screen by itself
(``calls/screen.py``) starts ``lv-app-``.
"""
from __future__ import annotations

import logging
import time
from typing import Any

from sqlalchemy import text

from ..memory.cut_off_text import as_model_reads
from ..entity_presentation import system_presentation
from ..memory.speaker_attribution import is_own_line, is_screen_line, live_voice_speaker, named_speaker
from ..message_authorship import (
    NARRATOR_AUTHOR_ID, OPENAI_NARRATOR_AUTHOR_ID, AuthorReference, is_bawthub_line, not_bawthub_sql,
)
from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name
from . import live_voices, pronouns

log = logging.getLogger(__name__)

SETTING_KEY = "live_voice_model"
VOICE_KEY = "live_voice_name"
ANSWERS_KEY = "live_voice_answers"
INSTRUCTIONS_KEY = "chat.live_voice"
ANSWERING_KEYS = {"wait": "chat.live_voice_waits", "answer": "chat.live_voice_answers"}
PRONOUN_KEY = "chat.live_voice_pronoun"
CALL_STARTS_KEY = "chat.live_voice_call_starts"
NOTICE_KEY = "agents.live_voice_notice"
SCREEN_NOTICE_KEY = "agents.call_screen_notice"
LINE_ID = r"^lv-((own|app)-[0-9a-f]{28}|[0-9a-f]{32})$"  # a message id has room for 36

HISTORY_LINES = 20
HISTORY_LINE_CHARS = 600
# The bot's latest reply is what the user asks to hear again, word for word.
LAST_REPLY_CHARS = 4000
NOTICE_LINES = 40
# A line can arrive a moment before the message it follows is saved.
ASKED_WAIT_SEC = 3.0

# Only the lines since the bot last wrote something itself.
_CALL_LINES = text(f"""
    SELECT role, content FROM (
        SELECT m.role, m.content, m.timestamp FROM messages m
        WHERE m.bot_id = :partition AND m.session_id = :session AND m.id LIKE 'lv-%' AND m.id NOT LIKE 'lv-own-%'
          AND m.id NOT LIKE 'lv-app-%'
          AND m.timestamp > COALESCE((
              SELECT max(own.timestamp) FROM messages own
              WHERE own.bot_id = :partition AND own.session_id = :session
                AND own.role = 'assistant' AND own.id NOT LIKE 'lv-%'
                AND {not_bawthub_sql('own')}), 0)
        ORDER BY m.timestamp DESC LIMIT :limit
    ) recent ORDER BY timestamp
""")

# These can be said while the bot is in a turn, whose reply is then saved after them. So
# they count from the message that turn answered, not from its reply. Words sent into a
# running turn start none.
_SCREEN_LINES = text(f"""
    SELECT role, content FROM (
        SELECT m.role, m.content, m.timestamp FROM messages m
        WHERE m.bot_id = :partition AND m.session_id = :session AND m.id LIKE 'lv-app-%'
          AND m.timestamp > COALESCE((
              SELECT max(asked.timestamp) FROM messages asked
              WHERE asked.bot_id = :partition AND asked.session_id = :session
                AND asked.role = 'user' AND asked.id NOT LIKE 'lv-%'
                AND asked.interrupt_source_message_id IS NULL
                AND asked.timestamp < (
                    SELECT max(own.timestamp) FROM messages own
                    WHERE own.bot_id = :partition AND own.session_id = :session
                      AND own.role = 'assistant' AND own.id NOT LIKE 'lv-%'
                      AND {not_bawthub_sql('own')})), 0)
        ORDER BY m.timestamp DESC LIMIT :limit
    ) recent ORDER BY timestamp
""")


def _clip(content: str, limit: int) -> str:
    content = content.strip()
    return content if len(content) <= limit else content[:limit].rstrip() + "…"


def _field(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, dict) else getattr(row, name, None)


def _of_bot(row: Any) -> bool:
    """A reply of the bot's own, not a line Narrator said or BawtHub wrote."""
    return _field(row, "role") == "assistant" and named_speaker(row) is None


def _row_id(row: Any) -> Any:
    return _field(row, "id") or _field(row, "db_id")


def recent_lines(rows: list[Any], bot_name: str) -> list[dict[str, str]]:
    """The end of the user's own conversation with the bot, for Narrator.

    Only what Narrator said itself is in its own role. The bot's replies are named
    as the bot's, or it takes them for its own and says "I" for the bot.
    """
    out: list[dict[str, str]] = []
    keep = 0
    latest = max((n for n, row in enumerate(rows) if _of_bot(row)), default=None)
    for n, row in enumerate(rows):
        role = _field(row, "role")
        content = as_model_reads(role, _field(row, "content") or "")
        author = _field(row, "author") or {}
        kind = _field(author, "entity_type") or _field(row, "author_entity_type")
        if role not in ("user", "assistant") or not content.strip() or is_own_line(_row_id(row)):
            continue
        if role == "user" and kind not in (None, "user"):
            continue  # another bot's message, not the caller's
        content = _clip(content, LAST_REPLY_CHARS if n == latest else HISTORY_LINE_CHARS)
        waiting = role == "user"
        if _of_bot(row):
            role, content = "user", f"[{bot_name} wrote in the chat] {content}"
        elif role == "assistant" and is_screen_line(_row_id(row)):
            role, content = "user", f"[The app said aloud on a call] {content}"
        elif is_bawthub_line(row):
            role, content = "user", f"[BawtHub, the app, wrote in the chat] {content}"
        out.append({"role": role, "content": content})
        keep = keep if waiting else len(out)
    # Narrator would take up a waiting message the moment the call starts. The bot itself has it.
    return out[:keep][-HISTORY_LINES:]


def call_turn(session_id: str | None) -> str:
    """What a private session's call is listed as among its turns, so the session's end removes its lines."""
    return f"live:{session_id}"


def chat_rows(service, *, bot_id: str, user_id: str, session_id: str | None,
              limit: int = HISTORY_LINES * 5) -> list[Any]:
    """The end of the chat a call is in, oldest first."""
    from ..sessions.persistence import PRIVATE_HISTORY, bind_turn_for_session, is_private_session

    if is_private_session(session_id):
        # As for a turn: lines are kept only in a session that something opened.
        bind_turn_for_session(call_turn(session_id), session_id, bot_id, user_id)
        return PRIVATE_HISTORY.owned_messages(session_id, bot_id, user_id) or []
    client = service.get_memory_client(bot_id, user_id)
    thread = session_id or client.get_short_term_manager().get_or_create_active_session()
    return client.get_messages(limit=limit, session_id=thread)


def start_info(service, *, bot_id: str, user_id: str, session_id: str | None,
               asked: bool = False, pronoun: str = "they") -> dict[str, Any] | None:
    """What Narrator needs for a call with this bot, or None when it isn't switched on.

    ``asked``: the call itself wants Narrator, on the default model if the bot names none (TASK-4732).
    ``pronoun``: what Narrator calls the bot by its own voice, which the voice backend knows; the bot's own setting goes first.
    """
    from ..bots import BotManager
    from ..runtime_settings import RuntimeSettingsResolver

    settings = RuntimeSettingsResolver(service.config, bot_id=bot_id)
    model = str(settings.resolve(SETTING_KEY) or "").strip() or (live_voices.MODEL if asked else "")
    bot = BotManager(service.config).get_bot(bot_id)
    if bot is None or not model:
        return None
    history = recent_lines(chat_rows(service, bot_id=bot_id, user_id=user_id, session_id=session_id), bot.name)
    if history:
        # A last line that was clipped or cut by a hang-up is one the voice would finish aloud.
        history.append({"role": "developer", "content": prompt_text(CALL_STARTS_KEY, bot_id)})
    pronoun = str(settings.resolve(pronouns.SETTING_KEY) or "") or pronoun
    answering = "\n\n".join((
        prompt_text(ANSWERING_KEYS[settings.resolve(ANSWERS_KEY)], bot_id, {"bot_name": bot.name}),
        prompt_text(PRONOUN_KEY, bot_id, {"bot_name": bot.name, "pronoun": pronoun}),
    ))
    return {
        "model": model,
        "voice": settings.resolve(VOICE_KEY),
        "instructions": prompt_text(INSTRUCTIONS_KEY, bot_id, {"bot_name": bot.name, "answering": answering}),
        "history": history,
    }


def _asked_at(engine, bot_id: str, message_id: str) -> float | None:
    """When the bot took this message, once it has."""
    until = time.monotonic() + ASKED_WAIT_SEC
    while True:
        with engine.connect() as conn:
            asked = conn.execute(text("SELECT timestamp FROM messages WHERE id = :id AND bot_id = :partition"),
                                 {"id": message_id, "partition": sanitize_table_name(bot_id)}).scalar()
        if asked is not None or time.monotonic() >= until:
            return None if asked is None else float(asked)
        time.sleep(0.05)


def save_line(service, *, bot_id: str, user_id: str, session_id: str | None, message_id: str,
              role: str, content: str, timestamp: float, after: str | None = None,
              tells: str | None = None, written: int | None = None,
              joins: tuple[str, int | None] | None = None) -> str:
    """Keep one line of the call that no turn saved. Repeating an id changes nothing.

    ``after`` is a message this line follows. A turn's message is timed when the
    bot takes it, which can be later than the "let me check" said meanwhile.
    ``tells`` is the message whose reply it tells, by which the chat places it, and
    ``written`` how much of that reply there was when it was said (TASK-4865).
    ``joins`` is the message whose reply was being written when the caller said this,
    and how much of it there was: the chat shows it there, as words sent into a turn.
    A private session's line needs ``writing_turn`` held around this.
    """
    from ..sessions.persistence import PRIVATE_HISTORY, persistence_for_session, private_turn_fields
    from ..sessions.session_events import publish_call_line

    client = service.get_memory_client(bot_id, user_id)
    if client is None:
        raise RuntimeError("Memory client unavailable")
    sink = persistence_for_session(session_id)
    if after and not sink.private:  # a private session's messages are not in this table
        asked = _asked_at(service._turn_log_store.engine, bot_id, after)
        timestamp = max(timestamp, asked + 0.001) if asked is not None else timestamp
    narrator = NARRATOR_AUTHOR_ID if is_own_line(message_id) or is_screen_line(message_id) else OPENAI_NARRATOR_AUTHOR_ID
    author = {"author_entity_type": "user", "author_entity_id": user_id} if role == "user" else {
        "system_author": AuthorReference.system(narrator)}
    turn = call_turn(session_id) if sink.private else None
    saved = sink.add_memory_message(
        client, role, content, session_id, timestamp, message_id, **author,
        **({"turn_id": turn} if turn else {}))
    if session_id is None:  # the chat it landed in
        with service._turn_log_store.engine.connect() as conn:
            session_id = conn.execute(text("SELECT session_id FROM messages WHERE id = :id AND bot_id = :partition"),
                                      {"id": message_id, "partition": sanitize_table_name(bot_id)}).scalar()
    source, offset = joins or (None, written if tells else None)
    if (tells or source) and sink.private:
        offset = PRIVATE_HISTORY.place(session_id, message_id, tells, source, offset)
    elif tells or source:
        with service._turn_log_store.engine.begin() as conn:
            # A repeat comes when the reply is longer; the line stays where it was.
            offset = conn.execute(
                text("UPDATE messages SET tells_message_id = :tells, interrupt_source_message_id = :source, "
                     "interrupt_content_offset = COALESCE(interrupt_content_offset, :offset) "
                     "WHERE id = :id AND bot_id = :partition RETURNING interrupt_content_offset"),
                {"tells": tells, "source": source, "offset": offset, "id": message_id,
                 "partition": sanitize_table_name(bot_id)}).scalar()
    publish_call_line(bot_id, user_id, {"id": message_id, "role": role, "content": content,
                                        "timestamp": timestamp, "session_id": session_id,
                                        "tells_message_id": tells,
                                        "interrupt_source_message_id": source, "interrupt_content_offset": offset,
                                        **({} if role == "user" else {"author": system_presentation(narrator)})},
                      **({"line_turn_id": turn, **private_turn_fields(turn)} if turn else {}))
    return saved


def told_replies(engine, bot_id: str, message_ids: list[str]) -> dict[str, tuple[str, int | None]]:
    """The message whose reply each of these lines tells, for those that tell one,
    and how much of it there was then (None for a line from before that was kept)."""
    lines = [i for i in message_ids if live_voice_speaker(i, "assistant")]
    if engine is None or not lines:
        return {}
    with engine.connect() as conn:
        return {line: (tells, written) for line, tells, written in conn.execute(
            text("SELECT id, tells_message_id, interrupt_content_offset FROM messages WHERE bot_id = :partition AND id = ANY(:ids) "
                 "AND tells_message_id IS NOT NULL"),
            {"partition": sanitize_table_name(bot_id), "ids": lines})}


def with_narrator_checkpoint(messages, request, *, bot_id: str):
    """Model-only context for resuming heard playback, never part of the saved message."""
    import json

    from ..working_memory.turn import append_to_last_user

    heard = getattr(request, "narrator_resume_heard", None)
    if not (heard and request.voice_input and request.own_narrator):
        return messages
    return append_to_last_user(messages, prompt_text(
        "chat.narrator_resume", bot_id, {"heard": json.dumps(heard, ensure_ascii=False)}))


def add_call_lines(messages, engine, *, bot_id: str, session_id: str | None, user_prompt: str | None):
    """``messages``, with what was said on a call that the agent's own transcript never saw."""
    from ..working_memory.turn import append_to_last_user, is_maintenance_command

    if engine is None or not session_id or is_maintenance_command(user_prompt):
        return messages
    try:
        with engine.connect() as conn:
            where = {"partition": sanitize_table_name(bot_id), "session": session_id, "limit": NOTICE_LINES}
            narrated = conn.execute(_CALL_LINES, where).all()
            on_screen = conn.execute(_SCREEN_LINES, where).all()
    except Exception as error:  # noqa: BLE001 - the user's message matters more
        log.warning("Live-voice lines unavailable: %s", type(error).__name__)
        return messages
    for rows, speaker, key in ((narrated, "OpenAI Narrator", NOTICE_KEY), (on_screen, "Narrator", SCREEN_NOTICE_KEY)):
        if rows:
            lines = "\n".join(f"{'User' if role == 'user' else speaker}: {_clip(content, HISTORY_LINE_CHARS)}"
                              for role, content in rows)
            messages = append_to_last_user(messages, prompt_text(key, bot_id, {"lines": lines}))
    return messages
