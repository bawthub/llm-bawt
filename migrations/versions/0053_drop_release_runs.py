"""Drop ``ops_release_runs`` and ``ops_release_events`` (TASK-4055).

A production release is recorded on its ops job since v0.1.224. Each old
release's job, with its version and digest, stays in ``ops_jobs``.

A release from before v0.1.224 still starts after a rollback: it read these
tables only to run a production release, and nothing makes them again.

Revision ID: 0053_drop_release_runs
Revises: 0052_memory_page
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op

revision = "0053_drop_release_runs"
down_revision = "0052_memory_page"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS ops_release_events, ops_release_runs")


def downgrade() -> None:
    # Nothing reads them.
    pass
