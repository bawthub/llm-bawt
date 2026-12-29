"""An admin's own message that asks for an API key to be added (TASK-4695).

One row lets the bot that got the message add one key without an Approve card.
Written only when BawtHub vouches that a signed-in admin sent the message; no
message text and no key is kept.

Revision ID: 0063_key_add_requests
Revises: 0062_bot_renames
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_relations

revision = "0063_key_add_requests"
down_revision = "0062_bot_renames"
branch_labels = None
depends_on = None

TABLES = {
    "key_add_requests": """
        CREATE TABLE key_add_requests (
            message_id VARCHAR(128) PRIMARY KEY,
            bot_id VARCHAR(128) NOT NULL,
            user_id VARCHAR(128) NOT NULL,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            -- Set when a key was added on it: one message, one key.
            used_at TIMESTAMPTZ
        )
    """,
}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0063_key_add_requests inspects the live catalog; run it online, not with --sql")
    ensure_relations(op.get_bind(), TABLES)


def downgrade() -> None:
    # Preserve all rows.
    pass
