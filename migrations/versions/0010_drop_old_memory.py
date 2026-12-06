"""Drop the retired long-term memory system's data (TASK-2875).

The old extracted-memory system is gone from the code: its ``memories``
parent (with every ``memories_p_*`` partition), its scheduled jobs and their
run history, its runtime settings, its extraction/maintenance prompts and the
extraction-only ``messages.processed``, ``forgotten_messages.processed`` and
``prompt_schedules.extract_memory`` columns are removed here. Companion
memory, summaries, profiles, working memory and the
``memory_ownership_activations`` markers are untouched; the ``jobtype`` enum
keeps its labels.

This calls the same idempotent cleanup the runtime bootstrap runs on unstamped
databases, so the two paths cannot diverge. No backup by request; downgrade
restores nothing.

Revision ID: 0010_drop_old_memory
Revises: 0009_drop_gate_custody_columns
Create Date: 2026-12-06
"""

from __future__ import annotations

from alembic import context, op

revision = "0010_drop_old_memory"
down_revision = "0009_drop_gate_custody_columns"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0010_drop_old_memory inspects the live catalog; run it online, not with --sql")
    from llm_bawt.memory.old_memory_cleanup import drop_old_memory

    # Once 0009 owns the cleanup the runtime retry never runs, so the upgrade
    # must not commit with anything left: fail and roll back, the next start retries.
    left = drop_old_memory(op.get_bind(), lock_timeout="30s")
    if left:
        raise RuntimeError(f"0010_drop_old_memory: still present {left}; retry the upgrade")


def downgrade() -> None:
    # The dropped data is intentionally gone.
    pass
