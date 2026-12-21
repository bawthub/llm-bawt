"""Fill missing bot avatar renders after the fact (TASK-3686).

A create (first-run setup included) stores no render so it works without
egress. This pass resolves those renders later, off the request path, so a
fresh install draws the Twemoji set instead of the device's native emoji.
Offline it changes nothing: the frontend keeps the native-glyph fallback.
"""

from __future__ import annotations

import logging
from typing import Iterable

from sqlalchemy import text

from .avatar import resolve_avatar_render

log = logging.getLogger(__name__)

_MISSING = (
    "SELECT slug, avatar FROM bot_profiles "
    "WHERE avatar IS NOT NULL AND trim(avatar) <> '' "
    "AND (avatar_render IS NULL OR avatar_render = '')"
)
# Only write if the avatar is unchanged and still has no render, so a save
# that raced this pass is never overwritten.
_FILL = (
    "UPDATE bot_profiles SET avatar_render = :render "
    "WHERE slug = :slug AND avatar = :avatar "
    "AND (avatar_render IS NULL OR avatar_render = '')"
)


def fill_missing_avatar_renders(engine, slugs: Iterable[str] | None = None) -> list[str]:
    """Resolve and store renders for bots with an avatar but no render.

    Returns the slugs that got a render. Never raises.
    """
    if engine is None:
        return []
    wanted = {s.strip().lower() for s in slugs} if slugs is not None else None
    try:
        with engine.connect() as conn:
            rows = conn.execute(text(_MISSING)).all()
    except Exception as exc:  # noqa: BLE001 - background pass; retried next start
        log.warning("avatar backfill: could not list bots (%s)", type(exc).__name__)
        return []
    filled: list[str] = []
    for slug, avatar in rows:
        if wanted is not None and slug not in wanted:
            continue
        render = resolve_avatar_render(avatar, allow_remote=True)
        if not render:
            continue
        try:
            with engine.begin() as conn:
                result = conn.execute(text(_FILL), {"render": render, "slug": slug, "avatar": avatar})
            if result.rowcount:
                filled.append(slug)
        except Exception as exc:  # noqa: BLE001
            log.warning("avatar backfill: could not save %s (%s)", slug, type(exc).__name__)
    if filled:
        log.info("avatar backfill: filled renders for %s", ", ".join(filled))
    return filled
