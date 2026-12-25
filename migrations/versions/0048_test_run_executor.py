"""Ops: test runs get their own executor (TASK-4174).

``test_run`` rows move to ``executor_kind = 'test_run'``, which starts them in
the test-runner image. Their catalog version stays: what they run is unchanged.
``ops_jobs.test_run_pin_json`` goes, because the runner itself now resolves the
toolchain image and remembers passed runs. Idempotent, and a no-op without the
ops tables. Online only: it inspects the catalog.

Revision ID: 0048_test_run_executor
Revises: 0047_missed_dismissed
Create Date: 2026-12-25
"""

from __future__ import annotations

import json

import sqlalchemy as sa
from alembic import op

revision = "0048_test_run_executor"
down_revision = "0047_missed_dismissed"
branch_labels = None
depends_on = None


def _is_test_run(script: str | None) -> bool:
    try:
        spec = json.loads(script or "")
    except ValueError:
        return False
    return isinstance(spec, dict) and spec.get("action") == "test_run"


def upgrade() -> None:
    conn = op.get_bind()
    tables = sa.inspect(conn)
    if tables.has_table("ops_jobs"):
        op.execute("ALTER TABLE ops_jobs DROP COLUMN IF EXISTS test_run_pin_json")
    if tables.has_table("ops_operations"):
        rows = conn.execute(sa.text("SELECT id, command_script FROM ops_operations WHERE executor_kind = 'docker'"))
        for row_id, script in rows.all():
            if _is_test_run(script):
                conn.execute(sa.text("UPDATE ops_operations SET executor_kind = 'test_run' WHERE id = :id"),
                             {"id": row_id})


def downgrade() -> None:
    # The source that ran them through the ops worker is gone; nothing to restore.
    pass
