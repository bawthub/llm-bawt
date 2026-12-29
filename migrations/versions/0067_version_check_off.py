"""Turn off the daily agent tool version check (TASK-4773).

It asks PyPI and GitHub, and only helps whoever upgrades the agent tools. It was on
because every install started with it on. One that names the bot to give the upgrade
task to was set up on purpose and stays on.

Revision ID: 0067_version_check_off
Revises: 0066_portrait_undo
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op

revision = "0067_version_check_off"
down_revision = "0066_portrait_undo"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        UPDATE scheduled_jobs SET enabled = false
        WHERE job_type::text = 'HARNESS_VERSION_CHECK' AND enabled
          AND COALESCE(NULLIF(config_json, '')::jsonb ->> 'agent_bot_id', '') = ''
    """)


def downgrade() -> None:
    """The check stays off: nothing says who had it on."""
