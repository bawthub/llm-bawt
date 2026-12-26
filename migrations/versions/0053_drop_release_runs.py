"""Drop ``ops_release_runs`` and ``ops_release_events`` (TASK-4055).

A production release is recorded on its ops job since v0.1.224. Each old
release's job, with its version and digest, stays in ``ops_jobs``.

The ops schema version goes from 1 to 2, so ops images built before this refuse
to work until they are rebuilt and repinned. Fix forward if you can. To go back to
images that no longer read these tables (built from 6505de672 or later), repin
them and run:

    UPDATE schema_contracts SET version = 1 WHERE name = 'ops';

Going back further also needs both tables: create them from ``0002_ops_store``
and load the rows from a copy taken before this ran.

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
    # The rows can't come back from here; see above for the way back.
    pass
