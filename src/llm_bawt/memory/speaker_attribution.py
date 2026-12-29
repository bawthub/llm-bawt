"""Who actually spoke a stored message, for summarization.

Inter-bot deliveries are persisted with provider ``role="user"`` (the SDK needs
a user turn), but their durable authorship (``author_entity_type='bot'``,
written from the delivery record) says a bot wrote them. Summarization must
honor that authorship, never the role alone, and never content that merely
claims to come from a bot.

Rows with NULL authorship keep their role-based meaning: the audited backfill
already resolved every legacy row it could prove, so NULL on a user row is the
pre-existing (role-trusting) behaviour, not new inference.

A live voice that answers calls for a bot saves what it said, and what only it
heard, as ordinary assistant and user rows. Their ids start ``lv-``; nothing
else tells them from the bot's own words (TASK-4670). Ids starting ``lv-own-`` are
the short version of a reply that the bot said aloud itself (TASK-4751). With
``lv-app-`` they are what the call did on screen by itself (TASK-4746): the user's
own words to the bot, and what was said back in the bot's voice.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from ..mcp_result_envelope import is_mcp_result_envelope

USER = "user"
ASSISTANT = "assistant"
BOT = "bot"
TOOL = "tool"
SYSTEM_AUTHOR_TYPE = "system"
LIVE_VOICE_ID_PREFIX = "lv-"
OWN_LINE_ID_PREFIX = "lv-own-"
SCREEN_LINE_ID_PREFIX = "lv-app-"
#: The same for what the bot's own voice said that isn't in a reply.
OWN_LINE_SPEAKER = "assistant_aloud"
#: Who spoke a live voice's row, by its role, as the message tools and recall name it.
_LIVE_VOICE_SPEAKERS = {ASSISTANT: "live_voice", USER: "user_to_live_voice"}


def live_voice_speaker(message_id: Any, role: str | None) -> str | None:
    """Who spoke a live voice's row, or None for any other row."""
    if not str(message_id or "").startswith(LIVE_VOICE_ID_PREFIX):
        return None
    if is_screen_line(message_id):
        return OWN_LINE_SPEAKER if role == ASSISTANT else None
    if is_own_line(message_id):
        return OWN_LINE_SPEAKER
    return _LIVE_VOICE_SPEAKERS.get(role or "")


def is_own_line(message_id: Any) -> bool:
    return str(message_id or "").startswith(OWN_LINE_ID_PREFIX)


def is_screen_line(message_id: Any) -> bool:
    return str(message_id or "").startswith(SCREEN_LINE_ID_PREFIX)


def live_voice_label(message_id: Any, role: str | None, *, bot: str = "you", user: str = "User") -> str | None:
    """The same as a transcript label. ``bot`` and ``user`` are how the reader knows them."""
    if live_voice_speaker(message_id, role) is None:
        return None
    if is_screen_line(message_id):
        return f"{bot[:1].upper()}{bot[1:]}, aloud on a call"
    if is_own_line(message_id):
        return f"{bot[:1].upper()}{bot[1:]}, aloud on a call (short version of the written reply)"
    return f"OpenAI Narrator (not {bot}, on a call)" if role == ASSISTANT else f"{user} (to OpenAI Narrator on a call)"


def live_voice_sql(alias: str) -> str:
    """:func:`live_voice_speaker` for a ``messages`` row; NULL for any other row."""
    names = " ".join(f"WHEN '{role}' THEN '{name}'" for role, name in _LIVE_VOICE_SPEAKERS.items())
    return f"CASE WHEN {alias}.id LIKE '{OWN_LINE_ID_PREFIX}%' THEN '{OWN_LINE_SPEAKER}' " \
           f"WHEN {alias}.id LIKE '{SCREEN_LINE_ID_PREFIX}%' THEN CASE {alias}.role WHEN '{ASSISTANT}' " \
           f"THEN '{OWN_LINE_SPEAKER}' END " \
           f"WHEN {alias}.id LIKE '{LIVE_VOICE_ID_PREFIX}%' THEN CASE {alias}.role {names} END END"


@dataclass(frozen=True)
class Speaker:
    kind: str  # USER | ASSISTANT | BOT | the raw role for anything else
    bot_id: str | None = None

    @property
    def is_human_user(self) -> bool:
        return self.kind == USER


def _field(msg: Any, name: str) -> Any:
    if isinstance(msg, Mapping):
        return msg.get(name)
    return getattr(msg, name, None)


def speaker_of(msg: Any) -> Speaker:
    """Classify a message dict/object by role plus durable authorship."""
    role = str(_field(msg, "role") or "user").lower()
    if role == ASSISTANT:
        return Speaker(ASSISTANT)
    if role != USER:
        return Speaker(role)
    author_type, author_id = _field(msg, "author_entity_type"), _field(msg, "author_entity_id")
    author = _field(msg, "author")  # AuthorReference object or its to_dict()
    if author is not None and author_type is None:
        author_type, author_id = _field(author, "entity_type"), _field(author, "entity_id")
    if str(author_type or "").lower() == BOT:
        return Speaker(BOT, str(author_id or "").strip().lower() or "unknown")
    # TASK-1807: app-owned approval-continuation turns (tool results, harness
    # approval outcomes) are stamped with a first-party system author.
    if str(author_type or "").lower() == SYSTEM_AUTHOR_TYPE:
        return Speaker(TOOL)
    # The continuation writer historically stamped these user-role rows with
    # user authorship. Recognize its full app-owned frame so old rows are safe
    # too; ordinary content claiming to be a bot/tool remains a user turn.
    if is_mcp_result_envelope(_field(msg, "content")):
        return Speaker(TOOL)
    return Speaker(USER)


def summary_label(msg: Any) -> str:
    """Transcript label for summarization input."""
    speaker = speaker_of(msg)
    if voice := live_voice_label(_field(msg, "id"), _field(msg, "role"), bot="the assistant"):
        return voice
    if speaker.kind == USER:
        return "User"
    if speaker.kind == ASSISTANT:
        return "Assistant"
    if speaker.kind == BOT:
        return f"Bot '{speaker.bot_id}'"
    return speaker.kind
