"""Append stored image captions to history messages (TASK-3611).

History rows keep only ``attachments`` refs (``[{"asset_id", "kind"}]``) and
the model never sees a past image again. The caption worker
(:mod:`llm_bawt.media.captioner`) writes a one-line ``media_assets.caption``
for each image, and this helper appends it to the in-memory ``Message`` text
as ``[image: <caption>]`` so chat context, agent session seeds and summaries
carry what the image showed. Stored message content is never changed.

Best effort: any failure leaves the messages as they were.
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from sqlalchemy import text

logger = logging.getLogger(__name__)

PREFIX = "[image: "


def caption_line(caption: str) -> str:
    return f"{PREFIX}{caption.strip()}]"


def captions_for_rows(engine: Any, table: str, ids: list) -> dict[Any, list[str]]:
    """``{message_id: [caption, ...]}`` in attachment order, captioned images only."""
    if not ids:
        return {}
    sql = text(f"""
        SELECT m.id AS mid, a.caption AS caption
        FROM {table} m
        CROSS JOIN LATERAL jsonb_array_elements(
            CASE WHEN jsonb_typeof(m.attachments) = 'array' THEN m.attachments ELSE '[]'::jsonb END
        ) WITH ORDINALITY AS ref(item, ord)
        JOIN media_assets a ON a.id = ref.item->>'asset_id'
        WHERE m.id = ANY(:ids) AND a.caption IS NOT NULL AND a.caption <> ''
        ORDER BY m.id, ref.ord
    """)
    out: dict[Any, list[str]] = {}
    with engine.connect() as conn:
        for row in conn.execute(sql, {"ids": list(ids)}):
            out.setdefault(row.mid, []).append(row.caption)
    return out


def append_captions(messages: Iterable[Any], engine: Any, table: str) -> None:
    """Append caption lines to each ``Message`` whose row has captioned images."""
    msgs = [m for m in messages if getattr(m, "db_id", None) is not None
            and getattr(m, "role", None) in ("user", "assistant")]
    if not msgs:
        return
    try:
        by_id = captions_for_rows(engine, table, [m.db_id for m in msgs])
    except Exception:
        logger.warning("image captions: lookup failed; history left uncaptioned", exc_info=True)
        return
    for m in msgs:
        caps = by_id.get(m.db_id)
        if not caps:
            continue
        lines = [caption_line(c) for c in caps]
        content = m.content or ""
        if all(line in content for line in lines):
            continue
        m.content = (content + "\n" if content else "") + "\n".join(lines)
