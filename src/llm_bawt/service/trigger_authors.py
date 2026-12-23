"""Who wrote the message that started each turn (TASK-3851).

Turn lists carry it so a view never credits a bot's or BawtHub's own prompt to
the person looking at it.
"""

from __future__ import annotations

from collections.abc import Iterable

from sqlalchemy import bindparam, text
from sqlalchemy.engine import Connection

from ..message_authorship import normalize_persisted_author
from ..utils.bot_partition import sanitize_table_name

_SQL = text(
    "SELECT bot_id, id, author_entity_type, author_entity_id FROM messages "
    "WHERE bot_id IN :bots AND id IN :ids"
).bindparams(bindparam("bots", expanding=True), bindparam("ids", expanding=True))


def trigger_authors(
    conn: Connection, pairs: Iterable[tuple[str | None, str | None]],
) -> dict[tuple[str, str], dict[str, str | None]]:
    """``{entity_type, entity_id}`` per (bot_id, trigger message id); unknown authors are absent."""
    stored = {(bot, mid): (sanitize_table_name(bot), mid) for bot, mid in pairs if bot and mid}
    if not stored:
        return {}
    rows = conn.execute(_SQL, {
        "bots": sorted({bot for bot, _ in stored.values()}), "ids": sorted({mid for _, mid in stored}),
    }).all()
    found: dict[tuple[str, str], dict[str, str | None]] = {}
    for bot, mid, entity_type, entity_id in rows:
        try:
            author = normalize_persisted_author(entity_type, entity_id)
        except ValueError:
            continue
        if author is not None:
            found[(bot, mid)] = {"entity_type": author.entity_type, "entity_id": author.entity_id}
    return {pair: found[key] for pair, key in stored.items() if key in found}
