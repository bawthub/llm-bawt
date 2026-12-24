"""``schema_contracts``: which version of a table family the database holds (TASK-3977).

The ops reconciler runs from its own pinned image, so the app may migrate the
database past the revisions that image knows. It compares the ``ops`` row here
with its own ``migrations/ops_schema_version`` instead of refusing every newer
revision. ``env.py`` writes the row whenever a revision is applied.

Revision ID: 0018_schema_contracts
Revises: 0017_ops_job_indexes
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import op

revision = "0018_schema_contracts"
down_revision = "0017_ops_job_indexes"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute(
        "CREATE TABLE IF NOT EXISTS schema_contracts ("
        "name VARCHAR(32) PRIMARY KEY, version INTEGER NOT NULL)"
    )


def downgrade() -> None:
    # Prior source ignores the table.
    pass
