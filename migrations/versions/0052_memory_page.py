"""What the Memory page shows and decides (TASK-4090).

An update records how many messages it read, which run it was part of, and,
while it is on hold, the exact changes it would make, so the user can apply or
discard those. ``companion_memory_pauses`` holds when a bot's memory was off:
what was said then is never read later. A bot whose memory is off today gets
its pause from when it was switched off. ``companion_memory_deleted`` holds
salted fingerprints of memories deleted for good, until the chats they came from
have been read. No memory is touched.

Revision ID: 0052_memory_page
Revises: 0051_ring_reminders
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0052_memory_page"
down_revision = "0051_ring_reminders"
branch_labels = None
depends_on = None

TABLES = {
    "companion_memory_pauses": """
        CREATE TABLE companion_memory_pauses (
            bot_id VARCHAR(64) NOT NULL,
            from_ts DOUBLE PRECISION NOT NULL,
            -- NULL while memory is still off.
            until_ts DOUBLE PRECISION,
            PRIMARY KEY (bot_id, from_ts)
        )
    """,
    "companion_memory_deleted": """
        CREATE TABLE companion_memory_deleted (
            -- Also the salt of its fingerprint.
            id VARCHAR(36) PRIMARY KEY,
            bot_id VARCHAR(64) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            deleted_at DOUBLE PRECISION NOT NULL,
            words JSONB NOT NULL
        )
    """,
}

COLUMNS = {
    "messages_read": ("INTEGER", None),
    "run_id": ("VARCHAR(36)", None),
    # The changes an update on hold would make, with their text. Gone once decided or read again.
    "held": ("JSONB", None),
    "discarded": ("BOOLEAN NOT NULL DEFAULT FALSE", None),
    "alerted_at": ("DOUBLE PRECISION", None),
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0052_memory_page inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_columns(conn, "companion_memory_updates", COLUMNS)
    if not ensure_relations(conn, TABLES):
        return
    op.execute("""
        CREATE UNIQUE INDEX IF NOT EXISTS uq_companion_memory_pauses_open
        ON companion_memory_pauses (bot_id) WHERE until_ts IS NULL
    """)
    op.execute("""
        CREATE INDEX IF NOT EXISTS ix_companion_memory_deleted_person
        ON companion_memory_deleted (bot_id, user_id)
    """)
    op.execute("""
        INSERT INTO companion_memory_pauses (bot_id, from_ts)
        SELECT p.slug, CASE WHEN p.requires_memory THEN EXTRACT(EPOCH FROM s.updated_at) ELSE 0 END
        FROM bot_profiles p
        LEFT JOIN runtime_settings s
          ON s.scope_type = 'bot' AND s.scope_id = p.slug AND s.key = 'companion_memory' AND s.value_json = 'false'
        WHERE p.bot_type = 'chat' AND (NOT p.requires_memory OR s.key IS NOT NULL)
        ON CONFLICT DO NOTHING
    """)


def downgrade() -> None:
    for name in TABLES:
        op.drop_table(name)
    for name in COLUMNS:
        op.drop_column("companion_memory_updates", name)
