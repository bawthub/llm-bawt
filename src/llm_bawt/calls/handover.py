"""Moving a live call from one bot to another (TASK-4241).

``call_switch`` signs a handover ticket and gives it to the voice server, which
sends it back with the new bot's first message. The chat route opens the ticket
once, when that message arrives, and stores the result as the request's
``call_handover``, so a message that waits behind a running turn keeps it.

Two shapes of first message:

* blank: nobody has spoken to the new bot yet. The app writes the message
  itself (:data:`CALL_HANDOVER_AUTHOR_ID`), so it never looks like the user's.
* the caller's own words: stored untouched. The note rides the outbound copy.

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

from ..message_authorship import CALL_HANDOVER_AUTHOR_ID, AuthorReference

logger = logging.getLogger(__name__)

TICKET_SECONDS = 15 * 60
MAX_NOTE = 400
OPENING_KEY = "chat.call_opening"
NOTE_KEY = "chat.call_handover"


class CallHandover(BaseModel):
    """What an opened call-handover ticket says (TASK-4241)."""

    opening: bool  # the app wrote this message; the caller hasn't spoken yet
    from_name: str | None = None
    note: str | None = None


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


def _users_words(conn: Any, bot_id: str, trigger: str) -> list[str]:
    """What the user themselves said in this turn."""
    from sqlalchemy import text

    from ..utils.bot_partition import sanitize_table_name

    return list(conn.execute(text(
        "SELECT content FROM messages WHERE bot_id=:bot "
        "AND (id=:trigger OR interrupt_source_message_id=:trigger) "
        "AND role='user' AND author_entity_type='user'"),
        {"bot": sanitize_table_name(bot_id), "trigger": trigger}).scalars())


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
        return any(says_hang_up(words) for words in _users_words(conn, bot_id, trigger))


def user_asked_for(engine: Any, bot_id: str, trigger: str, to_bot: str) -> bool:
    """Whether the user's own words in this turn name the bot a call would move to.

    True too when no bot has that name: the tool then moves nothing and asks.
    """
    from sqlalchemy import text

    with engine.connect() as conn:
        names = {slug: name for slug, name in conn.execute(text("SELECT slug, name FROM bot_profiles"))}
        said = _users_words(conn, bot_id, trigger)
    targets = match_bot(to_bot, names)
    return not targets or any(names_bot(words, slug, names) for words in said for slug in targets)


def opening_text(ticket: HandoverTicket) -> str:
    """The first message of a call that arrives before the caller has spoken."""
    if not ticket.from_name:
        return "This call was moved to you."
    return " ".join(filter(None, [f"{ticket.from_name} passed you this call.", ticket.note]))


def apply_ticket(request: Any, *, bot_id: str, user_id: str) -> bool:
    """Open the request's ticket onto it. False if a blank message has no valid one."""
    token, request.call_handover_ticket = request.call_handover_ticket, None
    if not token:
        return True
    last = request.messages[-1] if request.messages else None
    blank = (last is not None and last.role == "user" and not last.attachment_ids
             and isinstance(last.content, str) and not last.content.strip())
    ticket = HandoverTicket.open(token, to_bot=bot_id, user_id=user_id)
    if ticket is None:
        # The caller's own words still go through, without the note.
        logger.warning("call handover ticket for %s was not valid", bot_id)
        return not blank
    if blank:
        last.content = opening_text(ticket)
    request.call_handover = CallHandover(
        opening=blank, from_name=ticket.from_name, note=ticket.note)
    return True


def _field(handover: Any, name: str) -> Any:
    return handover.get(name) if isinstance(handover, Mapping) else getattr(handover, name, None)


def handover_author(handover: Any) -> AuthorReference | None:
    """The app's own authorship of an opening message; None for the caller's words."""
    return AuthorReference.system(CALL_HANDOVER_AUTHOR_ID) if handover and _field(handover, "opening") else None


def with_handover_note(handover: Any, bot_id: str, suffix: str | None) -> str | None:
    """Add what the new bot needs to know to an outbound-only suffix.

    ``handover`` is the request's :class:`CallHandover` or its stored payload.
    """
    if not handover:
        return suffix
    from ..prompts.text import prompt_text

    if _field(handover, "opening"):
        note = prompt_text(OPENING_KEY, bot_id)
    elif _field(handover, "from_name"):
        note = prompt_text(NOTE_KEY, bot_id, {
            "from_bot": _field(handover, "from_name"), "note": _field(handover, "note") or "(no note)"})
    else:
        note = None
    return "\n\n".join(filter(None, [suffix, note])) or None
