"""The chat so far, as Narrator reads it before a turn (TASK-4751).

Like any chatbot's conversation: everything said in the chat, each part marked with who
it is from, the oldest dropping out once it gets too long. Rebuilt from the stored chat for
each turn, so it has what was typed too and survives a restart. It drops out a large piece
at a time: between those, the start stays the same and the model has it cached.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from agent_bridge.secret_scrub import scrub_text

from ..memory.cut_off_text import as_model_reads
from ..memory.speaker_attribution import live_voice_speaker
from ..message_authorship import is_bawthub_line
from ..narrator.core import oldest_kept, plain
from . import progress
from .live_voice import _clip, _field, _of_bot, _row_id, chat_rows

#: A bot that works with others gets many messages that are not the user's.
ROWS = 200
MAX_CHARS, KEEP_CHARS = 30_000, 15_000
BOT_CHARS, LINE_CHARS = 4000, 1500
_CHATS = 200
_LATELY = 6
_ENDED = re.compile(r"[.!?…][\"')\]]*$")
CUT_OFF = " … (cut off here: the rest was not heard)"

#: The first message each chat's Narrator still has.
_begins: dict[tuple[str, str, str | None], Any] = {}


@dataclass(frozen=True)
class ChatSoFar:
    messages: list[dict[str, str]]
    turn: Any | None = None  # the bot's, when it is still in an answer
    #: What Narrator said since the time asked for, as far as it was heard. None: nothing is saved of it.
    heard: str | None = None


def chat_so_far(service: Any, *, bot_id: str, bot_name: str, user_id: str, session_id: str | None,
                said: str, said_id: str | None = None, heard_since: float = 0.0) -> ChatSoFar:
    """The chat before what was just ``said``."""
    rows = chat_rows(service, bot_id=bot_id, user_id=user_id, session_id=session_id, limit=ROWS)
    lines = [(_row_id(row), line) for row in _before(rows, said, said_id) if (line := _line(row, bot_name))]
    chat = (bot_id, user_id, session_id)
    lines = _kept(chat, lines)
    turn = progress.running_turn(service._turn_log_store, rows, bot_id=bot_id, user_id=user_id)
    heard = [str(_field(row, "content") or "") for row in rows
             if live_voice_speaker(_row_id(row), _field(row, "role")) and float(_field(row, "timestamp") or 0) >= heard_since]
    return ChatSoFar([{"role": "user", "content": line} for _, line in lines], turn, " ".join(heard) if heard else None)


def still_writing(bot_name: str, written: str) -> list[dict[str, str]]:
    """What they know already of an answer the bot is still in."""
    text = plain(scrub_text(written)).strip()
    return [{"role": "user", "content": f"[{bot_name}, in an answer still being written] {text[-BOT_CHARS:]}"}] if text else []


def _before(rows: list[Any], said: str, said_id: str | None) -> list[Any]:
    """Without the message this turn is for: that one is new."""
    users = [n for n, row in enumerate(rows) if _field(row, "role") == "user"]
    for n in reversed(users):
        if said_id and _row_id(rows[n]) == said_id:
            return rows[:n] + rows[n + 1:]
    if users and str(_field(rows[users[-1]], "content") or "").strip() == said.strip():
        return rows[:users[-1]] + rows[users[-1] + 1:]
    return rows


def _line(row: Any, bot_name: str) -> str | None:
    role = _field(row, "role")
    if role not in ("user", "assistant"):
        return None
    author = _field(row, "author") or {}
    kind = _field(author, "entity_type") or _field(row, "author_entity_type")
    if role == "user" and kind not in (None, "user"):
        return None  # another bot's message, not the caller's
    content = plain(scrub_text(as_model_reads(role, _field(row, "content") or ""))).strip()
    if not content:
        return None
    if role == "user":
        who = "User"
    elif live_voice_speaker(_row_id(row), role):
        who = "Narrator"
    else:
        who = "BawtHub, the app" if is_bawthub_line(row) else bot_name
    line = f"[{who}] {_clip(content, BOT_CHARS if _of_bot(row) else LINE_CHARS)}"
    if who == "Narrator" and not _ENDED.search(content):
        line += CUT_OFF  # kept only as far as it was heard
    return line


def spoke_lately(chat: list[dict[str, str]]) -> bool:
    """Whether the user has just heard whom Narrator is talking about."""
    return any(message["content"].startswith("[Narrator]") for message in chat[-_LATELY:])


def _kept(chat: tuple[str, str, str | None], lines: list[tuple[Any, str]]) -> list[tuple[Any, str]]:
    begin = next((n for n, (id_, _) in enumerate(lines) if id_ == _begins.get(chat)), None)
    if begin is None or sum(len(line) for _, line in lines[begin:]) > MAX_CHARS:
        begin = oldest_kept([len(line) for _, line in lines], KEEP_CHARS)
    lines = lines[begin:]
    _begins.pop(chat, None)
    if lines:
        _begins[chat] = lines[0][0]
        while len(_begins) > _CHATS:
            _begins.pop(next(iter(_begins)))
    return lines
