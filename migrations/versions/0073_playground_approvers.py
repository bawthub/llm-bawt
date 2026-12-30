"""Playground: who approved each revision, and when (TASK-4946).

``approval_log`` is NULL on approvals recorded before it, which have no name.

Revision ID: 0073_playground_approvers
Revises: 0072_secret_purpose
Create Date: 2026-12-30
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import inspect

from llm_bawt.utils.schema import ensure_columns

revision = "0073_playground_approvers"
down_revision = "0072_secret_purpose"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0073_playground_approvers inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    if inspect(conn).has_table("playground_artifacts"):
        ensure_columns(conn, "playground_artifacts", {"approval_log": ("TEXT", None)})


def downgrade() -> None:
    # Prior source ignores the nullable column. Preserve data.
    pass
