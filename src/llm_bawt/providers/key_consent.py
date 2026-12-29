"""When a bot may add an API key it already holds without an Approve card (TASK-4695).

Only on an admin's own words. BawtHub's web server vouches for the signed-in
admin who sent a message; if the message asks for a key to be added,
:func:`note_message` keeps a row for it. :func:`claim` spends that row for the
turn the message started or joined. Everything else gets the card: a bot's
delivery, a schedule, an automatic continuation, a turn anyone but that admin
wrote in, a turn that has read a web page, email or other outside content, and
a turn that used any tool a key doesn't need (the Claude bridge vouches for
that, ``claude_code_bridge.key_steps``; other harnesses can't, so they get the card).
"""

from __future__ import annotations

import logging
import re
from collections.abc import Iterable
from typing import Any

from sqlalchemy import text

from ..content_provenance import ContentProvenanceStore, ContentTurn
from ..task_turn_context import is_approval_continuation_turn_id
from ..utils.bot_partition import sanitize_table_name

logger = logging.getLogger(__name__)

# Longer than this it is a pasted document or a brief, not "put the key in".
MAX_WORDS_CHARS = 600
_QUOTED = re.compile(r"```.*?(?:```|\Z)|`[^`\n]*`|^[ \t]*>.*$", re.DOTALL | re.MULTILINE)
# Names people use for the same provider.
_SAME = ({"anthropic", "claude"}, {"openai", "chatgpt", "codex"}, {"xai", "grok"}, {"kimi", "moonshot"},
         {"zai", "glm"}, {"openrouter"}, {"brave"}, {"tavily"}, {"gemini", "google"})


# The request itself, as a closed form: words outside it get the card, which
# costs a tap, where a wrong guess would change what the whole install pays with.
_KEY = re.compile(r"\b(?:key|token)\b")
_HOLD = re.compile(r"\b(?:\w+n't|dont|cant|wont|cannot|not?|never|without|stop|hold|wait|if|unless|until|till|when|once"
                   r"|before|after|later|soon|tomorrow|tonight|next|instead|should|would have|example)\b")
_NAMED = r"(?:as|named|called)"
_QUOTED_NAME = re.compile(rf"\b({_NAMED}) [\"\u201c]([\w .'-]{{1,50}})[\"\u201d]")
_PROVIDER = "|".join(sorted({name for group in _SAME for name in group} | {"x.ai", "z.ai"}))
_POLITE = r"(?:can|could|will|would) you please"
_LEAD = (rf"(?:(?:ok|okay|yes|yeah|sure|hi|hey|thanks|please|just|now|then|so|and|go ahead and|i (?:want|need) you to"
         rf"|{_POLITE}|you (?:already )?have (?:the|my|that) (?:api )?key)[ ,]+)*")
_WHICH = rf"(?:the|my|our|that|this|a|an|new|other|same|api|{_PROVIDER})"
_WHERE = rf"(?:in|into|there|here|to|under|for|on|now|please|thanks|the|my|our|settings|models|provider|account|\d+|{_PROVIDER})"
_REQUEST = re.compile(
    rf"{_LEAD}(?:add|put|enter|connect|insert|paste|install|plug)(?: in)?"
    rf" (?:it|that|this|(?:{_WHICH} )+(?:key|token))"
    rf"(?:[ ,]+{_WHERE})*"
    rf"(?: {_NAMED} (?!(?:a|an|the|i|you|we|it|per)\b)[\w'-]+(?: [\w'-]+){{0,2}})?(?:[ ,]+(?:please|now|thanks))*")


def asks_to_add_key(said: str) -> bool:
    """Whether these words, quotes and code aside, plainly tell the bot to put an API key in.

    One sentence must be the request and nothing in the message may ask,
    refuse, quote or put it off.
    """
    if len(said) > MAX_WORDS_CHARS:
        return False
    words = _QUOTED.sub(" ", said).casefold().replace("\u2019", "'")
    words = _QUOTED_NAME.sub(r"\1 \2", words)
    if not _KEY.search(words) or _HOLD.search(words) or re.search("[\"\u201c\u201d]", words):
        return False
    sentences = [" ".join(part.split()) for part in re.findall(r"(?:[^.!?;\n]|[.](?=\w))+[.!?;]*", words)]
    if any("?" in one and not re.match(_POLITE, one) for one in sentences):
        return False
    return any(_REQUEST.fullmatch(one.rstrip(".!?; ")) for one in sentences)


def names_another_provider(said: str, provider_id: str) -> bool:
    """Whether the words name a provider, and not this one."""
    words = set(re.findall(r"[a-z0-9]+", said.casefold().replace("x.ai", "xai").replace("z.ai", "zai")))
    named = [group for group in _SAME if group & words]
    return bool(named) and not any(provider_id.split("-")[0] in group for group in named)


def note_message(engine: Any, *, message_id: str | None, bot_id: str, user_id: str, said: str) -> None:
    """Keep a signed-in admin's message that asks for a key. The caller has checked who sent it."""
    if engine is None or not message_id or len(message_id) > 128 or not asks_to_add_key(said):
        return
    try:
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO key_add_requests (message_id, bot_id, user_id)"
                              " VALUES (:id, :bot, :user) ON CONFLICT (message_id) DO NOTHING"),
                         {"id": message_id, "bot": bot_id, "user": user_id})
    except Exception as error:  # noqa: BLE001 — the message still goes through; the bot gets the card
        logger.warning("a request to add a key was not kept: %s", type(error).__name__)


def _own_messages(rows: Iterable[Any], user_id: str) -> dict[str, str] | None:
    """The turn's messages by id, or None when anyone but this person wrote one."""
    found = {}
    for row in rows:
        if row.author_entity_type != "user" or (row.author_entity_id or "").lower() != user_id.lower():
            return None
        found[row.id] = row.content or ""
    return found


def claim(engine: Any, turn: ContentTurn, provider_id: str) -> str | None:
    """Spend the admin's request behind this turn: its message id, or None for the card."""
    if is_approval_continuation_turn_id(turn.turn_id):
        return None
    with engine.connect() as conn:
        said = _own_messages(conn.execute(text(
            "SELECT id, content, author_entity_type, author_entity_id FROM messages"
            " WHERE bot_id = :bot AND role = 'user'"
            " AND (id = :trigger OR interrupt_source_message_id = :trigger)"),
            {"bot": sanitize_table_name(turn.bot_id), "trigger": turn.trigger_message_id}), turn.user_id)
        if not said or turn.trigger_message_id not in said:
            return None
        # Another bot's message that joined this turn leaves a link to its sender.
        if conn.execute(text("SELECT 1 FROM agent_content_lineage WHERE target_id = :turn LIMIT 1"),
                        {"turn": turn.key}).first():
            return None
    if ContentProvenanceStore(engine).seen(turn):
        return None
    if any(names_another_provider(words, provider_id) for words in said.values()):
        return None
    with engine.begin() as conn:
        for message_id in said:
            if conn.execute(text(
                    "UPDATE key_add_requests SET used_at = now() WHERE message_id = :id AND bot_id = :bot"
                    " AND lower(user_id) = lower(:user) AND used_at IS NULL RETURNING message_id"),
                    {"id": message_id, "bot": turn.bot_id, "user": turn.user_id}).first():
                return message_id
    return None


def release(engine: Any, message_id: str) -> None:
    """The key was not added: the same request may try once more."""
    with engine.begin() as conn:
        conn.execute(text("UPDATE key_add_requests SET used_at = NULL WHERE message_id = :id"), {"id": message_id})
