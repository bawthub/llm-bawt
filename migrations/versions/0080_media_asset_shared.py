"""Media assets: who besides the owner last uploaded the same bytes, and when (TASK-4766).

"Delete my account" deletes a person's files but leaves one somebody else has
just uploaded too. Uploads from before this aren't marked; once the message
that shows the file is sent, the file is found by that.

Revision ID: 0080_media_asset_shared
Revises: 0079_bug_report_drafts
Create Date: 2026-12-31
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0080_media_asset_shared"
down_revision = "0079_bug_report_drafts"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0080_media_asset_shared inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "media_assets", {"shared_by": ("TEXT", None), "shared_at": ("TIMESTAMPTZ", None)})


def downgrade() -> None:
    # Prior source ignores the nullable columns. Preserve data.
    pass
