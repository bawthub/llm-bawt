"""How message search reads a query (TASK-1323 §5.1, TASK-3992).

Every message search parses with :func:`parse` and matches with the same two
rules, so the same words find the same messages in each of them:

* An exact token (a task id, SHA, path, version, snake_case or camelCase name,
  or quoted text) matches as a case-insensitive substring, see
  :func:`literal_sql`. ``chat.py`` finds ``src/chat.py`` and ``TASK-1281``
  finds ``TASK-1281's``, not ``TASK-12810``.
* A word matches by stem against the stored ``content_tsv``.

What differs is only how matches combine: ``messages_find`` climbs the ladder
below, the ranked searches (:mod:`llm_bawt.retrieval.ranked`) take any match,
and recall adds its own tiers. Recall also searches the words inside
identifiers, see :func:`topic_terms`.
"""

from __future__ import annotations

import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

MAX_QUERY_CHARS = 512
MAX_EXACT = 6
MAX_EXACT_CHARS = 64
MAX_WORDS = 12
MAX_TOPIC_TERMS = 16

# Words that say nothing about the topic. PostgreSQL drops the plain English
# ones itself; the conversational ones it would search for.
STOP_WORDS: frozenset[str] = frozenset({
    # Standard English stop words
    'the', 'a', 'an', 'and', 'or', 'but', 'in', 'on', 'at', 'to', 'for',
    'of', 'with', 'by', 'from', 'as', 'is', 'was', 'are', 'were', 'been',
    'be', 'have', 'has', 'had', 'do', 'does', 'did', 'will', 'would',
    'could', 'should', 'may', 'might', 'must', 'shall', 'can', 'need',
    'we', 'you', 'i', 'he', 'she', 'it', 'they', 'them', 'their', 'our',
    'my', 'your', 'his', 'her', 'its', 'what', 'which', 'who', 'whom',
    'this', 'that', 'these', 'those', 'am', 'not', 'no', 'yes', 'so',
    'if', 'then', 'than', 'too', 'very', 'just', 'about', 'before', 'after',
    # Conversational meta-words (common in memory queries but not content)
    'remember', 'tell', 'told', 'said', 'say', 'know', 'think', 'thought',
    'talk', 'talked', 'talking', 'conversation', 'conversations', 'discussed',
    'discuss', 'discussion', 'mention', 'mentioned', 'anything', 'something',
    'everything', 'nothing', 'past', 'previous', 'earlier', 'last', 'time',
    'when', 'where', 'how', 'why', 'like', 'want', 'wanted', 'please',
})

# TASK-N ids, anything carrying a digit or _ . / : (paths, SHAs, versions,
# snake_case, dates), camel/Pascal humps, and email addresses.
_IDENT = re.compile(
    r"[A-Za-z]+-\d+|[\w.:/-]*[\d_./:][\w.:/-]*|[a-z]+[A-Z]\w*|[A-Z][a-z]+[A-Z]\w*"
    r"|[\w.+-]+@[\w-]+\.[\w.-]+"
)
_NAMESPACED_ID = re.compile(r"[A-Za-z]+-\d+")
_SHORT_NUMBER = re.compile(r"\d{1,3}")
# Ids and versions are complete: a further digit makes it a different one. A
# SHA or record id is often typed as a prefix, so those may continue.
_COMPLETE = re.compile(r"[A-Za-z]+-\d+|v?\d+(?:\.\d+)+", re.IGNORECASE)
_NUMBERED = re.compile(r"[A-Za-z0-9]*[0-9][A-Za-z0-9]*")
_QUOTED = re.compile(r'"([^"]*)"')
_EDGES = "'`,;()[]{}"
_OR = re.compile(r"\bOR\b")
_BOOLEAN = re.compile(r"\b(?:OR|AND)\b")
# Letters of any alphabet. Two are enough for a word outside ASCII: many
# Chinese and Japanese words are that short.
_WORD = re.compile(r"[^\W\d_]{3,}|(?=[A-Za-z]?[^\x00-\x7f])[^\W\d_]{2}")
_IDENT_PART = re.compile(r"[A-Z]?[^\W\d_A-Z]+|[A-Z]+(?![a-z])")
# A plain word as the index stores it, safe to name in a ``to_tsquery``.
LEXEME = re.compile(r"[^\W_]+")


class InvalidQuery(ValueError):
    """The query is too long or not text."""


@dataclass(frozen=True)
class ParsedQuery:
    exact: tuple[str, ...]
    words: tuple[str, ...]
    explicit_or: bool
    # Too short to match as a substring: the 12 in "PR #12", v2.
    short: tuple[str, ...] = ()

    @property
    def parts(self) -> tuple[str, ...]:
        """Words inside snake/camel/kebab/path identifiers, for the ``parts`` rungs.

        ``TASK-N``-style ids are skipped: their alphabetic half is a namespace,
        not a topic (the F1 failure that made ``TASK-1281`` mean "task").
        """
        out: list[str] = []
        for token in self.exact:
            if _NAMESPACED_ID.fullmatch(token):
                continue
            pieces = [p.lower() for p in _IDENT_PART.findall(token) if len(p) >= 3]
            if len(pieces) >= 2:
                out += [p for p in pieces if p not in out]
        return tuple(out)

    @property
    def terms(self) -> tuple[str, ...]:
        """Everything a snippet may centre on, most specific first."""
        return self.exact + self.words + self.parts or self.short


def parse(query: str | None, *, max_words: int = MAX_WORDS) -> ParsedQuery:
    if query is None:
        query = ""
    if not isinstance(query, str) or len(query) > MAX_QUERY_CHARS:
        raise InvalidQuery("invalid_query")
    exact = [q for q in _QUOTED.findall(query) if len(q.strip()) >= 3]
    rest = _QUOTED.sub(" ", query)
    kept: list[str] = []
    for raw in rest.split():
        # Sentence punctuation is not part of an identifier: "TASK-1281." is TASK-1281.
        token = raw.strip(_EDGES).rstrip(".:!?")
        if (len(token) >= 3 and _IDENT.fullmatch(token)
                and not _SHORT_NUMBER.fullmatch(token)):
            exact.append(token)
        else:
            kept.append(raw)
    rest = " ".join(kept)
    explicit_or = bool(_OR.search(rest))
    words = _WORD.findall(_BOOLEAN.sub(" ", rest))
    short = [run.lower() for run in _NUMBERED.findall(rest) if len(run) > 1]
    seen: dict[str, str] = {}
    for token in exact:
        seen.setdefault(token.lower(), token[:MAX_EXACT_CHARS])
    return ParsedQuery(tuple(seen.values())[:MAX_EXACT],
                       tuple(dict.fromkeys(words))[:max_words], explicit_or,
                       tuple(dict.fromkeys(short))[:MAX_EXACT])


def like_pattern(token: str) -> str:
    """A case-insensitive substring pattern; ``\\`` is ILIKE's default escape."""
    return "%" + token.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_") + "%"


def literal_regex(token: str) -> str:
    """``token`` as a PostgreSQL regex for itself: a backslash before any
    non-alphanumeric character always means that character."""
    escaped = "".join(char if char.isalnum() else "\\" + char for char in token)
    return escaped + (r"(?!\d)" if _COMPLETE.fullmatch(token) else "")


def literal_sql(name: str, token: str) -> str:
    """The condition for one exact token on ``m.content``; bind ``name`` to
    :func:`literal_param`. The trigram index serves both forms."""
    return f"m.content {'~*' if _COMPLETE.fullmatch(token) else 'ILIKE'} :{name}"


def literal_param(token: str) -> str:
    return literal_regex(token) if _COMPLETE.fullmatch(token) else like_pattern(token)


def topic_terms(query: str) -> list[str]:
    """Meaningful lowercase alphanumeric terms, in query order.

    Unlike :func:`parse`, identifiers are taken apart: ``maintenance_model`` and
    ``TASK-1210`` yield maintenance/model and task/1210, matching how
    PostgreSQL's english parser splits them in stored text. Recall uses this to
    find what was said about a topic, next to its exact tokens.
    """
    words = LEXEME.findall(query.lower())
    meaningful = [word for word in words if word not in STOP_WORDS
                  and (len(word) > 2 or (len(word) > 1 and (word.isdigit() or not word.isascii())))]
    if not meaningful:
        meaningful = [word for word in words if len(word) > 2][:3]
    return list(dict.fromkeys(meaningful))[:MAX_TOPIC_TERMS]


def any_of(terms: Iterable[str]) -> str | None:
    """``to_tsquery`` text matching any of the plain alphanumeric ``terms``."""
    return " | ".join(terms) or None


@dataclass(frozen=True)
class Rung:
    """One match definition.

    ``exact`` tokens are substrings (:func:`literal_sql`) joined by ``joiner``
    (``all`` or ``any``). With no exact tokens the rung is a lexeme match on
    ``content_tsv``: a row must contain at least ``need`` of ``lexemes``.
    ``lexemes`` always feed ranking (coverage, ``ts_rank``).
    """

    name: str
    exact: tuple[str, ...]
    lexemes: tuple[str, ...]
    joiner: str
    need: int


def _half(n: int) -> int:
    return max(1, math.ceil(n / 2))


def _third(n: int) -> int:
    return max(1, math.ceil(n / 3))


def ladder(parsed: ParsedQuery, word_lexemes: tuple[str, ...],
           part_lexemes: tuple[str, ...]) -> tuple[Rung, ...]:
    """Rungs in fill order. ``*_lexemes`` are the english-config lexemes of
    ``parsed.words`` and of ``parsed.parts + parsed.words`` (computed in SQL
    with the same parser as ``content_tsv``)."""
    rungs: list[Rung] = []
    if parsed.exact:
        rungs += [Rung("exact_all", parsed.exact, word_lexemes, "all", 0),
                  Rung("exact_any", parsed.exact, word_lexemes, "any", 0)]
        if part_lexemes:
            n = len(part_lexemes)
            rungs.append(Rung("parts", (), part_lexemes, "", _half(n)))
            if _third(n) < _half(n):
                rungs.append(Rung("parts_loose", (), part_lexemes, "", _third(n)))
    elif word_lexemes:
        n = len(word_lexemes)
        rungs.append(Rung("words", (), word_lexemes, "", 1 if parsed.explicit_or else _half(n)))
        if not parsed.explicit_or and _third(n) < _half(n):
            rungs.append(Rung("words_loose", (), word_lexemes, "", _third(n)))
    return tuple(rungs)
