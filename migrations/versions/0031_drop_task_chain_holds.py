"""Drop ``task_chain_holds`` (TASK-3994).

The host test queue was the only thing that registered holds, and it is gone.

A release that still knows the table creates it again after a rollback, and finds
it empty.

Revision ID: 0031_drop_task_chain_holds
Revises: 0030_recreate_operation_names
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import op

revision = "0031_drop_task_chain_holds"
down_revision = "0030_recreate_operation_names"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DROP TABLE IF EXISTS task_chain_holds")


def downgrade() -> None:
    # Prior source creates the table itself.
    pass
