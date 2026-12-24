"""Media assets: ``last_used_at``, the last upload of the same bytes (TASK-3997).

The nightly media cleanup counts its grace period from it. Existing rows stay
NULL and fall back to ``created_at``. A new database gets the column from the
runtime's CREATE TABLE. Looks before altering, so a repeat run takes no table
lock; online only for that reason.

Revision ID: 0019_media_asset_last_used
Revises: 0018_schema_contracts
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

revision = "0019_media_asset_last_used"
down_revision = "0018_schema_contracts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0019_media_asset_last_used inspects the live catalog; run it online, not with --sql")
    from sqlalchemy import inspect

    catalog = inspect(op.get_bind())
    if not catalog.has_table("media_assets"):
        return
    if "last_used_at" not in {column["name"] for column in catalog.get_columns("media_assets")}:
        op.execute("ALTER TABLE media_assets ADD COLUMN IF NOT EXISTS last_used_at TIMESTAMPTZ")


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
