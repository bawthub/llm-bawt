"""Keep each bot's own turn timeout, now that only the setting is read (TASK-3996).

A bot could carry ``timeout_seconds`` in ``agent_backend_config``. The resolved
"Agent turn timeout" setting replaces it, so a bot without its own row would
silently fall to the default. The old key stays in the profile for a rollback;
the next profile save drops it.

Revision ID: 0049_bot_timeouts
Revises: 0048_gate_stopped_user
Create Date: 2026-12-25
"""

from __future__ import annotations

from alembic import op

revision = "0049_bot_timeouts"
down_revision = "0048_gate_stopped_user"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.execute("""
        INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
        SELECT 'bot', slug, 'timeout_seconds', agent_backend_config->>'timeout_seconds', now()
        FROM bot_profiles
        WHERE agent_backend_config->>'timeout_seconds' ~ '^[1-9][0-9]{0,8}$'
        ON CONFLICT (scope_type, scope_id, key) DO NOTHING
    """)


def downgrade() -> None:
    # Preserve all rows.
    pass
