"""A bot's portrait, and which bot a private picture belongs to (TASK-4121).

A portrait is part of the bot's profile: it goes when the profile does.

``media_assets.private_bot_id`` is set on pictures a private bot made, so the
media library, captions and other bots leave them alone.

Revision ID: 0043_bot_portraits
Revises: 0042_first_run
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0043_bot_portraits"
down_revision = "0042_first_run"
branch_labels = None
depends_on = None

TABLES = {
    "bot_portraits": """
        CREATE TABLE bot_portraits (
            bot_id VARCHAR(128) PRIMARY KEY REFERENCES bot_profiles (slug) ON UPDATE CASCADE ON DELETE CASCADE,
            image BYTEA NOT NULL,
            sha256 VARCHAR(64) NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0043_bot_portraits inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_relations(conn, TABLES)
    ensure_columns(conn, "media_assets", {"private_bot_id": ("VARCHAR(64)", None)})


def downgrade() -> None:
    # Preserve the portraits and the privacy marks.
    pass
