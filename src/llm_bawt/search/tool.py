"""How the one search tool is offered, and what it refuses (TASK-4683).

Everything a bot is told is built from ``sources.SOURCES`` and what this
installation has connected, so it never offers a source that can't answer.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .factory import always_paid, connected_sources
from .sources import SOURCES, Filters

if TYPE_CHECKING:
    from ..utils.config import Config

MAX_RESULTS = 50


def listing(config: "Config") -> tuple[str, dict[str, Any]] | None:
    """The description and fields to publish now, or None when nothing can be searched.

    The same connections always give the same words: a change costs every bot its prompt cache.
    """
    if not (names := connected_sources(config)):
        return None
    description = (
        f"Search {'the web' if names == ('web', 'news') else 'everything connected here: ' + ', '.join(names)}. "
        "Leave out source to ask them all; name one for that source only. "
        "depth=deep: ask one full question; pages are read and the best exact quotes returned, in several seconds. "
        "depth=quick: plain results, for one simple fact. "
        "Set recency for any news/today/latest request. None found: say so.")
    return description, _fields(names)


def _fields(names: tuple[str, ...]) -> dict[str, Any]:
    here = {name: SOURCES[name] for name in names}
    about = [f"{name}: {', '.join(said)}" for name, source in here.items()
             if (said := [*(["paid"] if always_paid(name) else []), *([source.note] if source.note else [])])]
    fields: dict[str, Any] = {
        "query": {"type": "string"},
        "source": {"type": "string", "enum": list(names), **({"description": "; ".join(about)} if about else {})},
        "within": {"type": "string", "description": f"One {_by_word(here, 'within')}"},
        "recency": {"type": "string", "enum": _known(here, "recency")},
        "sort": {"type": "string", "enum": _known(here, "sorts")},
        "depth": {"type": "string", "enum": ["deep", "quick"]},
        "max_results": {"type": "integer"},
    }
    if any(source.popularity for source in here.values()):
        fields["min_popularity"] = {"type": "integer", "description": f"At least this many {_by_word(here, 'popularity')}"}
    if counted := [name for name, source in here.items() if source.counts]:
        fields["output"] = {"type": "string", "enum": ["results", "counts"],
                            "description": f"counts: posts over time, {', '.join(counted)} only"}
    return fields


def _by_word(here: dict[str, Any], field: str) -> str:
    """``site (web, news), subreddit (reddit)``."""
    said: dict[str, list[str]] = {}
    for name, source in here.items():
        if word := getattr(source, field):
            said.setdefault(word, []).append(name)
    return ", ".join(f"{word} ({', '.join(names)})" for word, names in said.items())


def _known(here: dict[str, Any], field: str) -> list[str]:
    return list(dict.fromkeys(value for source in here.values() for value in getattr(source, field)))


def refusal(config: "Config", filters: Filters, *, recency: str | None, counts: bool) -> str | None:
    """Why this search can't run as asked, in a sentence the bot can act on, or None."""
    name = filters.source
    if name is None:
        asked = [field for field, wanted in (("within", filters.within), ("min_popularity", filters.min_popularity),
                                             ("sort=popular", filters.sort == "popular"), ("output=counts", counts))
                 if wanted]
        return f"{asked[0]} needs a source: one of {', '.join(connected_sources(config))}." if asked else None
    available = connected_sources(config)
    if name not in available:
        return f"{name[:40]!r} can't be searched here. Available: {', '.join(available) or 'nothing'}."
    source = SOURCES[name]
    if recency and recency not in source.recency:
        return f"{name} can't go back a {recency}. Use {' or '.join(source.recency)}."
    if filters.sort and filters.sort not in source.sorts:
        return f"{name} can't be sorted by {filters.sort[:20]}. Use {' or '.join(source.sorts)}."
    if filters.min_popularity and not source.popularity:
        return f"{name} results have no popularity, so leave out min_popularity."
    if counts and not source.counts:
        return f"{name} can't be counted. Only {', '.join(n for n in available if SOURCES[n].counts) or 'nothing'} can."
    return None
