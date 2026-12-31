"""Whether a fact being saved about a person is in what they typed (TASK-5061).

A turn that has read a web page, an email or another bot's message may still save
what the person told the bot in it. The test is a word-for-word copy, not a
judgement: outside content can't put words in the person's message, so the most it
could get saved is something they said themselves. A copy that leaves out a word
that turns its meaning ("not", "hate", "my wife") is refused, and so is a key that
is neither a plain label nor in their words. The bot can always copy more.
"""
from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any

from ..profiles import AttributeCategory

_WORD = re.compile(r"[^\W_]+(?:'[^\W_]+)*")
# Where one statement ends and the next begins: "allergic to nuts and I like tea".
_BREAK = re.compile(
    r"[.!?;\n]+|(?:,|\b(?:and|but|so|or)\b)(?=\s+(?:i|i'm|im|i've|i'd|i'll|my)\b)")
# Words that turn a statement round, or make it about somebody else.
_TURNS = re.compile(
    r".+n't|dont|doesnt|didnt|isnt|arent|wasnt|cant|wont|cannot|no|not|never|none|nor|neither|without|except|unless"
    r"|if|hat(?:e|es|ed|ing)|dislik\w*|avoid\w*|allerg\w*|intoleran\w*|stop\w*|quit\w*|former\w*|used|wish\w*"
    r"|he|she|they|his|her|their|wife|husband|partner|girlfriend|boyfriend|son|daughter|kids?|child|children"
    r"|mother|mom|mum|father|dad|parents?|brother|sister|friends?|boss|colleague|neighbou?r"
    r"|nunca|jamais|nicht|kein\w*|nie|ne|pas|não|nao|не|нет")
# Labels that say what kind of fact it is, and nothing about it.
_LABELS = frozenset(
    "about address age answer answers birthday business city communication company country cuisine diet dietary "
    "employer family first food format full gender health hobbies hobby home hometown industry interest interests job "
    "language last length location middle name nickname occupation personal pet pets preferred profession pronouns "
    "region reply replies response responses role state style time timezone title tone town user work".split())
_CATEGORIES = frozenset(
    value for name, value in vars(AttributeCategory).items() if name.isupper() and isinstance(value, str))
_SAME_STEM = 5  # "allergy" and "allergic"


def _plain(said: str) -> str:
    return said.casefold().replace("\u2019", "'")


def _statements(said: str) -> list[list[str]]:
    # The joining word stays, so a copy of the whole sentence still matches.
    marked = _BREAK.sub(lambda end: f"{end.group()}\n", _plain(said))
    return [words for part in marked.split("\n") if (words := _WORD.findall(part))]


def _related(word: str, others: Iterable[str]) -> bool:
    return any(word == other or (len(word) >= _SAME_STEM and word[:_SAME_STEM] == other[:_SAME_STEM])
               for other in others)


def says_fact(said: str, key: str, value: str) -> bool:
    """Whether ``value`` is a run of the person's own words that keeps their meaning, under a fair key."""
    wanted, label = _WORD.findall(_plain(value)), _WORD.findall(_plain(key))
    if not wanted or not label:
        return False
    # Each word with the number of the statement it is in: a copy may span several.
    heard = [(word, number) for number, words in enumerate(_statements(said)) for word in words]
    for start in range(len(heard) - len(wanted) + 1):
        span = heard[start:start + len(wanted)]
        if [word for word, _ in span] != wanted:
            continue
        inside = {number for _, number in span}
        around = [word for word, number in heard if number in inside]
        left_out = list(around)
        for word in wanted:
            left_out.remove(word)
        if (all(word in _LABELS or _related(word, around) for word in label)
                and all(_related(word, label) for word in left_out if _TURNS.fullmatch(word))):
            return True
    return False


def is_users_own_fact(engine: Any, turn: Any, arguments: Mapping[str, Any]) -> bool:
    """Whether this ``profile`` call saves, on the turn's own user, something they typed in the turn."""
    from ..calls.handover import users_words

    def given(name: str) -> str:
        return str(arguments.get(name) or "").strip()

    if given("action").lower() != "set" or given("entity_type") != "user":
        return False
    if given("entity_id") and given("entity_id").casefold() != turn.user_id.casefold():
        return False
    if given("category") and given("category") not in _CATEGORIES:
        return False
    with engine.connect() as conn:
        said = users_words(conn, turn.bot_id, turn.trigger_message_id, user_id=turn.user_id)
    return any(says_fact(words, given("key"), given("value")) for words in said)
