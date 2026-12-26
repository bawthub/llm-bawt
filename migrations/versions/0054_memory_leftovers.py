"""Clear out what the nightly memory update replaced: the profile job with nothing left to do (TASK-4135).

``companion_person_digests`` and ``companion_moment_cursors`` stay: v0.1.225 still
deletes from the first in a person's first memory update, so an install whose
update failed needs it (TASK-4441). A later release drops both.

The profile maintenance job reviewed facts nothing collects any more. The
scheduler also deletes it at each start (``scheduler.RETIRED_JOB_TYPES``), since
going back a release brings it back; here it covers installs with the scheduler off.

v0.1.224 runs without any of this.

Revision ID: 0054_memory_leftovers
Revises: 0053_drop_release_runs
Create Date: 2026-12-26
"""

from __future__ import annotations

from alembic import op

revision = "0054_memory_leftovers"
down_revision = "0053_drop_release_runs"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("DELETE FROM job_runs WHERE job_id IN"
               " (SELECT id FROM scheduled_jobs WHERE job_type::text = 'PROFILE_MAINTENANCE')")
    op.execute("DELETE FROM scheduled_jobs WHERE job_type::text = 'PROFILE_MAINTENANCE'")
    op.execute("DELETE FROM runtime_settings WHERE key = 'profile_maintenance_interval_minutes'")
    for table in ("prompt_template_versions", "prompt_templates"):
        op.execute(f"DELETE FROM {table} WHERE key = 'profile.curation'")


def downgrade() -> None:
    # The rows can't come back from here.
    pass
