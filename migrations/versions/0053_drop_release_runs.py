"""Does nothing: ``ops_release_runs`` and ``ops_release_events`` stay for now (TASK-4441).

It dropped both tables, unused since v0.1.224, and raised the ops schema version.
An update that fails puts the previous release back on the migrated database, and
that release's ops service then refused to start. No release shipped that form.
A later release drops the tables, without raising the version.

Revision ID: 0053_drop_release_runs
Revises: 0052_memory_page
Create Date: 2026-12-26
"""

from __future__ import annotations

revision = "0053_drop_release_runs"
down_revision = "0052_memory_page"
branch_labels = None
depends_on = None


def upgrade() -> None:
    pass


def downgrade() -> None:
    pass
