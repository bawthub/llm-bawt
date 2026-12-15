"""Words a speaker is likely to say that a recognizer doesn't know (TASK-3252).

The voice backend primes its final speech pass with this list: the tenant's own
terms (the ``stt_vocabulary`` setting), then bot names, then the words in model
names ("Opus", "Fable"). Every entry comes from this installation's data; none
is built in.
"""
from __future__ import annotations

import re
from collections.abc import Iterable

MAX_TERMS = 80
MAX_TERM_CHARS = 40
MAX_MODEL_WORDS = 30

_SPLIT_SETTING = re.compile(r"[,;\n]+")
_MODEL_WORD = re.compile(r"[A-Za-z]{4,}")


def _setting_terms(raw: str | None) -> list[str]:
    return [" ".join(t.split()) for t in _SPLIT_SETTING.split(raw or "")]


def _model_words(aliases: Iterable[str]) -> list[str]:
    """Spoken words from model aliases: ``claude-opus-5-5@x`` gives Claude, Opus."""
    words: list[str] = []
    for alias in aliases:
        name = alias.split("@", 1)[0]
        for word in _MODEL_WORD.findall(name):
            words.append(word if any(c.isupper() for c in word) else word.capitalize())
    return words[: MAX_MODEL_WORDS * 4]


def build_vocabulary(
    setting: str | None, bot_names: Iterable[str], model_aliases: Iterable[str]
) -> list[str]:
    """Distinct terms in priority order, bounded for a recognizer prompt."""
    seen: set[str] = set()
    terms: list[str] = []
    model_words = 0
    for source, items in (
        ("setting", _setting_terms(setting)),
        ("bot", (" ".join((n or "").split()) for n in bot_names)),
        ("model", _model_words(model_aliases)),
    ):
        for term in items:
            key = term.casefold()
            if not term or len(term) > MAX_TERM_CHARS or key in seen:
                continue
            if source == "model":
                if model_words >= MAX_MODEL_WORDS:
                    break
                model_words += 1
            seen.add(key)
            terms.append(term)
            if len(terms) >= MAX_TERMS:
                return terms
    return terms
