"""Moving a live call from one bot to another (TASK-4241).

``call_switch`` signs a handover ticket and gives it to the voice server, which
sends it back with the caller's first words to the new bot. The chat route opens
the ticket once, when that message arrives, and stores the result as the request's
``call_handover``, so a message that waits behind a running turn keeps it. The
words are stored untouched; the note rides the outbound copy.

Until then the new bot isn't asked for anything: the call itself says who is on now
(:func:`pickup_line`, TASK-4754), so nobody waits for a busy bot. That line is the call's:
it is never kept as the bot's message, and the note tells the bot what was said.

A ticket made for a private bot on either side is bare: no sender and no note.
"""
from __future__ import annotations

import json
import logging
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Any

from cryptography.fernet import InvalidToken
from pydantic import BaseModel

logger = logging.getLogger(__name__)

TICKET_SECONDS = 15 * 60
MAX_NOTE = 400
PICKUP_KEY = "chat.call_pickup"
PICKUP_BUSY_KEY = "chat.call_pickup_busy"
NOTE_KEY = "chat.call_handover"


class CallHandover(BaseModel):
    """What an opened call-handover ticket says (TASK-4241)."""

    from_name: str | None = None
    note: str | None = None
    # What the call itself said when the bot came on (TASK-4754).
    pickup: str | None = None


@dataclass(frozen=True)
class HandoverTicket:
    to_bot: str
    user_id: str
    from_name: str | None = None
    note: str | None = None

    def bare(self) -> "HandoverTicket":
        return HandoverTicket(self.to_bot, self.user_id)

    def mint(self) -> str:
        from ..providers.crypto import _get_fernet

        payload = {"purpose": "call-handover", "to_bot": self.to_bot, "user_id": self.user_id,
                   "from_name": self.from_name, "note": self.note}
        return _get_fernet().encrypt(json.dumps(payload).encode()).decode("ascii")

    @classmethod
    def open(cls, token: str, *, to_bot: str, user_id: str) -> "HandoverTicket | None":
        """The ticket, or None unless it is ours, fresh and for this bot and user."""
        from ..providers.crypto import _get_fernet

        try:
            payload = json.loads(_get_fernet().decrypt(token.encode("ascii"), ttl=TICKET_SECONDS))
        except (InvalidToken, ValueError):
            return None
        if (not isinstance(payload, dict) or payload.get("purpose") != "call-handover"
                or payload.get("to_bot") != to_bot.strip().lower()
                or str(payload.get("user_id") or "").lower() != user_id.strip().lower()):
            return None
        return cls(payload["to_bot"], payload["user_id"], payload.get("from_name"), payload.get("note"))


def clean_note(note: str | None) -> str | None:
    return " ".join((note or "").split())[:MAX_NOTE].strip() or None


def _spoken(name: str) -> str:
    return re.sub(r"[\W_]+", "", name).casefold()


def match_bot(asked: str, names: Mapping[str, str | None]) -> list[str]:
    """Slugs whose slug or display name is what was asked for. Never a guess:
    only case, spaces and punctuation are ignored, and two matches stay two."""
    wanted = _spoken(asked)
    if not wanted:
        return []
    return sorted(slug for slug, name in names.items()
                  if wanted in {_spoken(slug), _spoken(name or "")})


def display_names(engine: Any, slugs: Iterable[str]) -> dict[str, str | None]:
    """Each bot's name by slug; a bot with no profile name maps to None."""
    from sqlalchemy import text

    allowed = set(slugs)
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT slug, name FROM bot_profiles")).all()
    return {slug: name for slug, name in rows if slug in allowed}


def turn_messages(engine: Any, bot_id: str, trigger: str) -> list[str]:
    """The message that started a turn, then any the user sent into it."""
    from sqlalchemy import text

    from ..utils.bot_partition import sanitize_table_name

    with engine.connect() as conn:
        rows = conn.execute(text(
            "SELECT id FROM messages WHERE bot_id=:bot AND interrupt_source_message_id=:trigger "
            "AND role='user' AND author_entity_type='user' ORDER BY timestamp"),
            {"bot": sanitize_table_name(bot_id), "trigger": trigger}).scalars().all()
    return [trigger, *map(str, rows)]


# How people ask for a move. A misheard name counts only just after one of these.
_ASKING = frozenset(
    "transfer transferred switch switched pass put hand connect patch move send take bring get give "
    "turn turned return back talk speak call want".split())
_ASKING_REACH = 5
_SOUNDS = str.maketrans({"c": "k", "q": "k", "x": "ks", "z": "s", "v": "f", "j": "g"})


def _sound(word: str) -> str:
    """A word's consonants, so "Meera" and "Mira" are alike."""
    plain = word.replace("ph", "f").replace("ck", "k").translate(_SOUNDS)
    first = "a" if plain[:1] in set("aeiou") else plain[:1]
    return re.sub(r"(.)\1+", r"\1", first + re.sub(r"[aeiouhwy]", "", plain[1:]))


def _misheard(heard: str, name: str) -> bool:
    if min(len(heard), len(name)) < 3:
        return False
    return _sound(heard) == _sound(name) or SequenceMatcher(None, heard, name).ratio() >= 0.75


def names_bot(said: str, slug: str, names: Mapping[str, str | None]) -> bool:
    """Whether the user's words name this bot, allowing for a misheard name.

    A near match needs asking words just before it, and is never a word that is
    itself another bot's name.
    """
    wanted = {_spoken(slug), _spoken(names.get(slug) or "")} - {""}
    # "Watson" is enough for "Doctor Watson".
    parts = {part for part in re.findall(r"\w+", (names.get(slug) or "").casefold()) if len(part) > 3}
    others = {_spoken(n) for other, name in names.items() if other != slug for n in (other, name or "")}
    words = [word for word in re.split(r"[\W_]+", said.casefold()) if word]
    longest = 1 + max((len(re.findall(r"[^\W_]+", n)) for n in (slug, names.get(slug) or "")), default=1)
    for start in range(len(words)):
        asked = not _ASKING.isdisjoint(words[max(0, start - _ASKING_REACH):start])
        for size in range(1, longest + 1):
            spoken = words[start:start + size]
            heard = "".join(spoken)
            if len(spoken) < size:
                break
            if heard in wanted:
                return True
            if (asked and _ASKING.isdisjoint(spoken) and others.isdisjoint({heard, *spoken})
                    and any(_misheard(heard, name) for name in wanted | parts)):
                return True
    # Languages written without spaces.
    return any(not name.isascii() and name in _spoken(said) for name in wanted)


def users_words(conn: Any, bot_id: str, trigger: str, *, user_id: str | None = None) -> list[str]:
    """What the user themselves said in this turn; with ``user_id``, only that person.

    A saved batch of queued messages is left out: it can hold another bot's text.
    """
    from sqlalchemy import text

    from ..delivery.batch import MEMBER_LINE
    from ..utils.bot_partition import sanitize_table_name

    only = " AND lower(author_entity_id)=:user" if user_id else ""
    rows = conn.execute(text(
        "SELECT content FROM messages WHERE bot_id=:bot "
        "AND (id=:trigger OR interrupt_source_message_id=:trigger) "
        f"AND role='user' AND author_entity_type='user'{only}"),
        {"bot": sanitize_table_name(bot_id), "trigger": trigger,
         **({"user": user_id.strip().lower()} if user_id else {})}).scalars()
    return [words for words in rows if words and not MEMBER_LINE.search(words)]


_NOT_UP = re.compile(r"\b(?:don't|dont|do not|never|not|without)\s+(?:\w+\s+){0,2}?(?:hang\w*|end\w*|disconnect\w*)\b")
_HANG_UP = re.compile(
    r"\bhang(?:ing)?\b(?:\s+\w+){0,3}?\s+up\b|\b(?:end|close|cut|finish|stop|drop)\s+(?:the|this|our|my)\s+(?:phone\s+)?call\b"
    r"|\bend call\b|\bdisconnect\b|\b(?:good\s?-?)?bye\b|\bgood\s?night\b|\b(?:talk|speak|see)\s+(?:to\s+)?you\s+(?:later|soon|tomorrow)\b"
    r"|\bget off the (?:phone|call|line)\b|\b(?:got to|gotta|have to|let you|let me|need to) go\b")


def says_hang_up(said: str) -> bool:
    """Whether these words ask for the call to end, or say goodbye."""
    words = said.casefold().replace("\u2019", "'")
    return bool(_HANG_UP.search(_NOT_UP.sub(" ", words)))


def user_asked_to_hang_up(engine: Any, bot_id: str, trigger: str) -> bool:
    with engine.connect() as conn:
        return any(says_hang_up(words) for words in users_words(conn, bot_id, trigger))


def user_asked_for(engine: Any, bot_id: str, trigger: str, to_bot: str) -> bool:
    """Whether the user's own words in this turn name the bot a call would move to.

    True too when no bot has that name: the tool then moves nothing and asks.
    """
    from sqlalchemy import text

    with engine.connect() as conn:
        names = {slug: name for slug, name in conn.execute(text("SELECT slug, name FROM bot_profiles"))}
        said = users_words(conn, bot_id, trigger)
    targets = match_bot(to_bot, names)
    return not targets or any(names_bot(words, slug, names) for words in said for slug in targets)


def pickup_line(bot_id: str, name: str | None, *, busy: bool) -> str:
    """What the call says about the new bot the moment it is moved there."""
    from ..prompts.text import prompt_text

    return prompt_text(PICKUP_BUSY_KEY if busy else PICKUP_KEY, bot_id, {"bot": name or bot_id}).strip()


def apply_ticket(request: Any, *, bot_id: str, user_id: str) -> None:
    """Open the request's ticket onto it. The caller's words go through without a valid one."""
    token, request.call_handover_ticket = request.call_handover_ticket, None
    said, request.call_pickup_said = request.call_pickup_said, None
    if not token:
        return
    ticket = HandoverTicket.open(token, to_bot=bot_id, user_id=user_id)
    if ticket is None:
        logger.warning("call handover ticket for %s was not valid", bot_id)
        return
    request.call_handover = CallHandover(from_name=ticket.from_name, note=ticket.note,
                                         pickup=clean_note(said))


def with_handover_note(handover: Any, bot_id: str, suffix: str | None) -> str | None:
    """Add what the new bot needs to know to an outbound-only suffix.

    ``handover`` is the request's :class:`CallHandover` or its stored payload.
    """
    if not handover:
        return suffix
    from ..prompts.text import prompt_text

    told = CallHandover.model_validate(handover)
    if not told.from_name:
        return suffix
    note = prompt_text(NOTE_KEY, bot_id, {
        "from_bot": told.from_name, "pickup": told.pickup or "(nothing yet)", "note": told.note or "(no note)"})
    return "\n\n".join(filter(None, [suffix, note]))
