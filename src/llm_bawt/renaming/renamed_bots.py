"""Send a renamed bot's old ID to the bot (TASK-4564).

An open tab, a saved link, a script or a bot that remembers the old name still
sends it. :func:`current` turns it into the ID the bot has now. The names are
kept in memory: read with the bot access policy (``bot_access/refresh.py``) at
startup and whenever a bot changes, so a request does no database work.

Only names a rename retired count. An alias an operator added may stand for a
different bot, so it is never followed here.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Mapping
from typing import Any

from sqlalchemy import text

#: A path, query, JSON or tool argument name that carries a bot: bot, bot_id,
#: target_bot_id, bot_ids, candidate_bot_ids... BawtHub's live events spell it agentBotId.
BOT_KEY = re.compile(r"(?:^|_)bots?(?:_ids?|_slug)?$|(?:^bot|[a-z]Bot)(?:Ids?|Slug)?$")
#: A message sent to several bots may list them bare.
BOT_LISTS = frozenset({"targets"})
#: A bot's name beside the key that says it is one.
TYPED_KEYS = {"scope_id": "scope_type", "entity_id": "entity_type"}

Resolve = Callable[[str], str]

_renamed: Mapping[str, str] = {}


def load(engine) -> None:
    """Read the retired names from the database."""
    global _renamed
    with engine.connect() as conn:
        if conn.dialect.name != "postgresql":
            return
        _renamed = {old: bot for old, bot in conn.execute(text(
            "SELECT renamed_from, bot_slug FROM bot_slug_aliases WHERE renamed_from IS NOT NULL")).all()}


def names() -> Mapping[str, str]:
    """Every retired name and the bot it belongs to."""
    return _renamed


def current(bot: str) -> str:
    """``bot``, or the ID it has now when this is one it was renamed from."""
    return _renamed.get(bot.strip().lower(), bot) if _renamed else bot


def _value(value: Any, resolve: Resolve) -> Any:
    if isinstance(value, str):
        return ",".join(resolve(part) for part in value.split(",")) if "," in value else resolve(value)
    if isinstance(value, list):
        return [_value(item, resolve) if isinstance(item, str) else rewrite(item, resolve) for item in value]
    return rewrite(value, resolve)


def rewrite(fields: Any, resolve: Resolve = current) -> Any:
    """``fields`` with every retired name under a key that names a bot replaced."""
    if not _renamed:
        return fields
    if isinstance(fields, list):
        return [rewrite(item, resolve) for item in fields]
    if not isinstance(fields, Mapping):
        return fields
    out = {}
    for key, value in fields.items():
        names_bot = isinstance(key, str) and (
            BOT_KEY.search(key) or key in BOT_LISTS
            or (key in TYPED_KEYS and str(fields.get(TYPED_KEYS[key]) or "").strip().lower() == "bot"))
        out[key] = _value(value, resolve) if names_bot else rewrite(value, resolve)
    return out


__all__ = ["BOT_KEY", "BOT_LISTS", "Resolve", "current", "load", "names", "rewrite"]
