"""Test helpers for TASK-1329 bot tags: fixture bots only, never a real slug.

``PRIVATE_MODES`` are the three ways a bot is private (BOT_TAGS.md §10.11): a
``private`` tag, only the legacy column false, or a ``private`` assignment
whose profile row is gone.
"""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import text

from llm_bawt.bot_tags import BehaviorTag
from llm_bawt.bot_tags import catalog
from llm_bawt.runtime_settings import BotProfile
from llm_bawt.utils import alembic_state

PRIVATE_MODES = ("tag", "column", "profileless")


def bots_revision():
    return alembic_state._script().get_revision("0027_bots").module


def create_bot_tables(conn) -> None:
    """Today's bot tables in the current schema: the bots revision plus the renames one (TASK-4564)."""
    script = alembic_state._script()
    script.get_revision("0027_bots").module.create_tables(conn)
    renames = script.get_revision("0062_bot_renames").module
    if not owned(conn, "bot_renames"):
        for statement in (*renames.TABLES.values(), *renames.INDEXES.values()):
            conn.execute(text(statement))
        conn.execute(text("ALTER TABLE bot_slug_aliases ADD COLUMN renamed_from VARCHAR(128)"))


def owned(conn, rel: str) -> bool:
    """Whether ``current_schema()`` itself holds relation ``rel``; to_regclass would search the whole path."""
    return conn.execute(text(
        "SELECT EXISTS (SELECT 1 FROM pg_class WHERE relnamespace = current_schema()::regnamespace"
        " AND relname = :rel)"), {"rel": rel}).scalar_one()


def create_tag_tables(conn) -> None:
    """The two tag tables next to whatever ``bot_profiles`` a rig made by hand.

    Checks the current schema only: a rig in its own schema must not pick up
    the migrated tables in ``public``.
    """
    revision = bots_revision()
    for table in ("bot_tag_catalog", "bot_profile_tags"):
        if not owned(conn, table):
            conn.execute(text(revision.TABLES[table]))
            for index in revision.INDEXES.get(table, {}).values():
                conn.execute(text(index))
    catalog.seed(conn)


def ensure_tag_tables(conn) -> None:
    """``create_tag_tables`` for a rig whose ``bot_profiles`` lacks the legacy column."""
    conn.execute(text(
        "ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS"
        " include_in_global_search BOOLEAN NOT NULL DEFAULT TRUE"))
    create_tag_tables(conn)


def insert_bot(conn, slug: str, **columns) -> None:
    """A minimal bot in the real ``bot_profiles`` table."""
    now = datetime.now(timezone.utc)
    conn.execute(BotProfile.__table__.insert().values(**{
        "slug": slug, "name": slug, "description": "", "system_prompt": "fixture",
        "created_at": now, "updated_at": now, **columns}))


def tag(conn, slug: str, *tags: str) -> None:
    catalog.assign(conn, slug, tags, "test:TASK-1329")


def make_private(conn, slug: str, mode: str) -> None:
    """Make an existing fixture bot private one of the ``PRIVATE_MODES`` ways."""
    if mode == "tag":
        tag(conn, slug, BehaviorTag.PRIVATE)
    elif mode == "column":
        updated = conn.execute(text(
            "UPDATE bot_profiles SET include_in_global_search=false WHERE slug=:slug"
        ), {"slug": slug}).rowcount
        assert updated == 1, f"fixture bot {slug!r} has no profile row"
    elif mode == "profileless":
        tag(conn, slug, BehaviorTag.PRIVATE)
        conn.execute(text("DELETE FROM bot_profiles WHERE slug=:slug"), {"slug": slug})
    else:
        raise ValueError(mode)


def clear_tags(conn, *slugs: str) -> None:
    conn.execute(text("DELETE FROM bot_profile_tags WHERE bot_slug = ANY(:slugs)"),
                 {"slugs": list(slugs)})


def static_tags(private=(), inactive=()):
    """A ``BotTags`` stand-in for unit tests with no database.

    Every bot is public unless listed; ``unavailable`` set on the returned
    class makes every bot private, like a failed snapshot.
    """
    class StaticTags:
        excluded: dict[str, str] = {
            **{slug: "inactive bot" for slug in inactive},
            **{slug: "private bot" for slug in private},
        }
        unavailable = False
        reads = 0

        def __init__(self, engine=None):
            pass

        def snapshot(self, conn=None):
            type(self).reads += 1
            return self

        def excluded_reason(self, bot):
            if self.unavailable:
                return "private bot"
            return self.excluded.get(bot.strip().lower())

    return StaticTags
