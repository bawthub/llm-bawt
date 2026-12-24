"""Record that a person dismissed the notice of a reminder that didn't go off (TASK-4086).

Online only: it inspects the live catalog, so a replay takes no table lock.

Revision ID: 0047_missed_dismissed
Revises: 0046_studio_links
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0047_missed_dismissed"
down_revision = "0046_studio_links"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0047_missed_dismissed inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "prompt_occurrences", {"missed_dismissed_at": ("TIMESTAMPTZ", None)})


def downgrade() -> None:
    op.drop_column("prompt_occurrences", "missed_dismissed_at")
