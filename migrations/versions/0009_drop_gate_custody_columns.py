"""Ops jobs: drop the retired gate-custody and spawn-hold columns (TASK-2879).

The dormant batch-gate custody (TASK-1865) and process spawn holds (TASK-1169)
are deleted from source, so nothing reads or writes these columns or the
partial gate-attempt index. Idempotent (IF EXISTS, and a no-op without
ops_jobs). Online only: it inspects the catalog.

Revision ID: 0009_drop_gate_custody_columns
Revises: 0008_test_run_pin
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import op

revision = "0009_drop_gate_custody_columns"
down_revision = "0008_test_run_pin"
branch_labels = None
depends_on = None

COLUMNS = (
    "gate_plan_key",
    "gate_retired_at",
    "process_spawn_hold_at",
    "process_spawn_hold_deadline_at",
    "process_spawn_hold_target_json",
    "process_spawn_hold_quarantine_at",
    "process_spawn_hold_release_json",
)


def upgrade() -> None:
    from sqlalchemy import inspect

    conn = op.get_bind()
    if not inspect(conn).has_table("ops_jobs"):
        return
    op.execute("DROP INDEX IF EXISTS ix_ops_jobs_gate_attempt")
    for column in COLUMNS:
        op.execute(f"ALTER TABLE ops_jobs DROP COLUMN IF EXISTS {column}")


def downgrade() -> None:
    # The source that used these columns is gone; nothing to restore.
    pass
