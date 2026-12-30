"""Say what a bot secret is for and who it came from (TASK-4735).

``purpose`` is the line a bot or a person wrote about the secret. ``asked_by`` is the bot
whose form it was saved in and ``added_by`` the person who saved it. NULL on every secret
stored before this, and on the install's own secrets.

Revision ID: 0072_secret_purpose
Revises: 0071_joined_messages
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0072_secret_purpose"
down_revision = "0071_joined_messages"
branch_labels = None
depends_on = None

COLUMNS = {"purpose": ("TEXT", None), "asked_by": ("VARCHAR(255)", None), "added_by": ("VARCHAR(255)", None)}


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0072_secret_purpose inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "bawthub_auth_secrets", COLUMNS)


def downgrade() -> None:
    for column in COLUMNS:
        op.drop_column("bawthub_auth_secrets", column)
