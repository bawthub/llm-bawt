"""Bots: their profiles, tags, change history, retired slugs and house reservations.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added,
so a database the previous release ran on needs no DDL. The model catalog
bootstrap still adds the harness rule and the endpoint key and trigger.

Revision ID: 0027_bots
Revises: 0026_profiles
Create Date: 2026-12-24
"""

from __future__ import annotations

import logging

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations, trigger_exists

revision = "0027_bots"
down_revision = "0026_profiles"
branch_labels = None
depends_on = None

logger = logging.getLogger("llm_bawt.migrations.bots")

# The storage name a slug maps to; the same rule as sanitize_table_name().
STORAGE_ID = "COALESCE(NULLIF(regexp_replace(lower({}), '[^a-z0-9_]', '', 'g'), ''), 'default')"

TABLES = {
    "bot_profiles": """
        CREATE TABLE bot_profiles (
            id SERIAL PRIMARY KEY,
            slug VARCHAR(128) NOT NULL,
            name VARCHAR(255) NOT NULL,
            description TEXT NOT NULL,
            system_prompt TEXT NOT NULL,
            prompt_override_id INTEGER,
            requires_memory BOOLEAN NOT NULL,
            voice_optimized BOOLEAN NOT NULL,
            tts_mode BOOLEAN NOT NULL DEFAULT false,
            include_summaries BOOLEAN NOT NULL DEFAULT true,
            include_in_global_search BOOLEAN NOT NULL DEFAULT true,
            uses_tools BOOLEAN NOT NULL,
            uses_search BOOLEAN NOT NULL,
            uses_home_assistant BOOLEAN NOT NULL,
            default_model VARCHAR(255),
            harness VARCHAR(32),
            endpoint_id BIGINT,
            secondary_endpoint_id BIGINT,
            last_session_id VARCHAR(36),
            color VARCHAR(64),
            cli_color VARCHAR(64),
            avatar VARCHAR(512),
            avatar_render TEXT,
            default_voice VARCHAR(128),
            nextcloud_config JSONB,
            bot_type VARCHAR(32),
            agent_backend VARCHAR(128),
            agent_backend_config JSONB,
            house VARCHAR(32),
            house_pinned BOOLEAN NOT NULL DEFAULT false,
            created_via VARCHAR(16),
            created_at TIMESTAMPTZ NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
    "bot_tag_catalog": """
        CREATE TABLE bot_tag_catalog (
            slug VARCHAR(64) PRIMARY KEY CHECK (slug ~ '^[a-z][a-z0-9_]{0,63}$'),
            name VARCHAR(128) NOT NULL,
            description TEXT NOT NULL DEFAULT '',
            kind VARCHAR(16) NOT NULL CHECK (kind IN ('behavior','role')),
            prompt_key VARCHAR(160) CHECK (prompt_key IS NULL OR (kind = 'role' AND prompt_key LIKE 'role.%')),
            capabilities JSONB NOT NULL DEFAULT '[]'::jsonb CHECK (jsonb_typeof(capabilities) = 'array'),
            color VARCHAR(32),
            system BOOLEAN NOT NULL DEFAULT false,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CHECK (NOT system OR kind = 'behavior')
        )
    """,
    # No key to bot_profiles: assignments outlive a deleted profile, and a
    # surviving ``private`` row still protects that bot's stored data.
    "bot_profile_tags": """
        CREATE TABLE bot_profile_tags (
            bot_slug VARCHAR(128) NOT NULL,
            tag_slug VARCHAR(64) NOT NULL REFERENCES bot_tag_catalog (slug) ON DELETE RESTRICT ON UPDATE RESTRICT,
            assigned_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            assigned_by VARCHAR(128),
            PRIMARY KEY (bot_slug, tag_slug),
            CHECK (bot_slug = lower(btrim(bot_slug)) AND bot_slug <> '')
        )
    """,
    "bot_profile_changes": """
        CREATE TABLE bot_profile_changes (
            id BIGSERIAL PRIMARY KEY,
            bot_slug VARCHAR(128) NOT NULL,
            changed_by VARCHAR(128) NOT NULL,
            change_note TEXT,
            changes JSONB NOT NULL CHECK (jsonb_typeof(changes) = 'object'),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "bot_slug_aliases": f"""
        CREATE TABLE bot_slug_aliases (
            old_slug VARCHAR(128) PRIMARY KEY CHECK (old_slug = {STORAGE_ID.format('old_slug')}),
            bot_slug VARCHAR(128) NOT NULL REFERENCES bot_profiles (slug) ON UPDATE CASCADE ON DELETE RESTRICT,
            reason TEXT,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
    "house_retirements": """
        CREATE TABLE house_retirements (
            house VARCHAR(32) PRIMARY KEY,
            reconcile_id VARCHAR(64) NOT NULL
        )
    """,
}

# Columns that came after each table's first release.
ADDED_COLUMNS = {
    "bot_profiles": {
        "color": "VARCHAR(64)",
        "cli_color": "VARCHAR(64)",
        "bot_type": "VARCHAR(32)",
        "agent_backend": "VARCHAR(128)",
        "agent_backend_config": "JSONB",
        "tts_mode": "BOOLEAN NOT NULL DEFAULT false",
        "include_summaries": "BOOLEAN NOT NULL DEFAULT true",
        "include_in_global_search": "BOOLEAN NOT NULL DEFAULT true",
        "default_voice": "VARCHAR(128)",
        "avatar": "VARCHAR(512)",
        "avatar_render": "TEXT",
        "prompt_override_id": "INTEGER",
        "harness": "VARCHAR(32)",
        "endpoint_id": "BIGINT",
        "secondary_endpoint_id": "BIGINT",
        "last_session_id": "VARCHAR(36)",
        "house": "VARCHAR(32)",
        "house_pinned": "BOOLEAN NOT NULL DEFAULT false",
        "created_via": "VARCHAR(16)",
    },
    "bot_tag_catalog": {"color": "VARCHAR(32)"},
}

INDEXES = {
    "bot_profiles": {
        "ix_bot_profiles_slug": "CREATE UNIQUE INDEX ix_bot_profiles_slug ON bot_profiles (slug)",
        "ix_bot_profiles_prompt_override_id":
            "CREATE INDEX ix_bot_profiles_prompt_override_id ON bot_profiles (prompt_override_id)",
        "ix_bot_profiles_endpoint_id": "CREATE INDEX ix_bot_profiles_endpoint_id ON bot_profiles (endpoint_id)",
    },
    "bot_profile_tags": {
        "bot_profile_tags_tag_idx": "CREATE INDEX bot_profile_tags_tag_idx ON bot_profile_tags (tag_slug)",
    },
    "bot_profile_changes": {
        "bot_profile_changes_bot_idx":
            "CREATE INDEX bot_profile_changes_bot_idx ON bot_profile_changes (bot_slug, created_at DESC)",
    },
    "bot_slug_aliases": {
        "bot_slug_aliases_bot_idx": "CREATE INDEX bot_slug_aliases_bot_idx ON bot_slug_aliases (bot_slug)",
    },
}

# One tag per prompt key: saving a tag's instructions writes that prompt.
PROMPT_KEY_INDEX = {
    "bot_tag_catalog_prompt_key_key": "CREATE UNIQUE INDEX bot_tag_catalog_prompt_key_key"
                                      " ON bot_tag_catalog (prompt_key) WHERE prompt_key IS NOT NULL",
}

# Takes the lock bot create takes, so a create and an alias insert serialize.
ALIAS_GUARD = f"""
CREATE OR REPLACE FUNCTION bot_slug_aliases_guard() RETURNS trigger
LANGUAGE plpgsql AS $$
BEGIN
  PERFORM pg_advisory_xact_lock(hashtext('bot-storage'), hashtext(NEW.old_slug));
  IF EXISTS (SELECT 1 FROM bot_profiles
             WHERE {STORAGE_ID.format('slug')} = NEW.old_slug) THEN
    RAISE EXCEPTION 'bot slug % is a live bot; an alias may only reserve a retired slug', NEW.old_slug
      USING ERRCODE = 'unique_violation';
  END IF;
  RETURN NEW;
END $$
"""


def _index_prompt_keys(conn) -> None:
    shared = list(conn.execute(text("""
        SELECT prompt_key FROM bot_tag_catalog WHERE prompt_key IS NOT NULL
        GROUP BY prompt_key HAVING count(*) > 1 ORDER BY prompt_key
    """)).scalars())
    if shared:
        # Rows older than the rule: picking a winner would lose someone's
        # instructions. The tag store refuses writes through a shared key.
        logger.warning("Bot tags: prompt keys shared by several tags, unique index not created: %s",
                       ", ".join(shared))
        return
    ensure_relations(conn, PROMPT_KEY_INDEX)


def _fill_new_tags(conn) -> None:
    """Starter roles, and the tags that replaced the old search flag.

    Only together with the assignment table: later, a role or tag that is
    missing is one the operator removed. The roles are the shipped ones of the
    release that installs, so they come from its code.
    """
    from llm_bawt.bot_tags import catalog
    from llm_bawt.seeding.bot_presets import GENERATED_CATALOG

    catalog.seed(conn)
    if not GENERATED_CATALOG.is_file():  # otherwise Setup offers its own roles
        catalog.seed_starter_roles(conn)
    migrated = catalog.migrate_legacy_flag(conn)
    if migrated:
        logger.warning("Bot tags: migrated %d legacy private assignments", migrated)


def create_tables(conn) -> None:
    """Bring the bot tables to this revision, whatever part of them exists.

    Looks at the current schema only. A tag table seen through a later
    search_path entry would read as "tags already migrated" and leave this
    schema's private bots without their tag.
    """
    search_path = conn.execute(text("SELECT current_setting('search_path')")).scalar_one()
    conn.execute(text("SELECT set_config('search_path', quote_ident(current_schema()), true)"))
    created: list[str] = []
    for table, ddl in TABLES.items():
        created += ensure_relations(conn, {table: ddl})
        if table not in created and table in ADDED_COLUMNS:
            ensure_columns(conn, table, {name: (kind, None) for name, kind in ADDED_COLUMNS[table].items()})
        ensure_relations(conn, INDEXES.get(table, {}))
    _index_prompt_keys(conn)
    conn.execute(text(ALIAS_GUARD))
    if not trigger_exists(conn, "bot_slug_aliases", "bot_slug_aliases_guard"):
        conn.execute(text("""
            CREATE TRIGGER bot_slug_aliases_guard BEFORE INSERT OR UPDATE OF old_slug ON bot_slug_aliases
            FOR EACH ROW EXECUTE FUNCTION bot_slug_aliases_guard()
        """))
    if "bot_profile_tags" in created:
        _fill_new_tags(conn)
    conn.execute(text("SELECT set_config('search_path', :path, true)"), {"path": search_path})


def link_last_session(conn) -> None:
    """Point each bot's last session at a real one.

    NOT VALID: new writes are checked, and rows an old release left behind are
    neither scanned nor able to stop the upgrade.
    """
    if not conn.execute(text("""
        SELECT 1 FROM pg_constraint
        WHERE conrelid = 'bot_profiles'::regclass AND conname = 'fk_bot_profiles_last_session'
    """)).first():
        conn.execute(text("""
            ALTER TABLE bot_profiles ADD CONSTRAINT fk_bot_profiles_last_session
            FOREIGN KEY (last_session_id) REFERENCES sessions (id) ON DELETE SET NULL NOT VALID
        """))


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0027_bots inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    create_tables(conn)
    link_last_session(conn)


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
