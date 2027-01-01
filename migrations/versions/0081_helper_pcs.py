"""Helper PCs: other computers that take this one's test runs (TASK-4948).

Revision ID: 0081_helper_pcs
Revises: 0080_media_asset_shared
Create Date: 2026-12-31
"""

from __future__ import annotations

from alembic import op

revision = "0081_helper_pcs"
down_revision = "0080_media_asset_shared"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE IF NOT EXISTS ops_helper_pcs (
            id serial PRIMARY KEY,
            slug varchar(32) NOT NULL UNIQUE,
            name varchar(64) NOT NULL UNIQUE,
            enabled boolean NOT NULL DEFAULT false,
            suites_json text NOT NULL DEFAULT '["focused"]',
            memory_limit_mb integer,
            only_when_idle boolean NOT NULL DEFAULT false,
            key_sha256 varchar(64) NOT NULL UNIQUE,
            system varchar(128),
            cpus integer,
            memory_mb integer,
            answering boolean,
            answering_since timestamptz,
            running_json text NOT NULL DEFAULT '[]',
            in_use boolean,
            created_by varchar(128),
            created_at timestamptz NOT NULL DEFAULT now(),
            updated_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE IF EXISTS ops_helper_pcs")
