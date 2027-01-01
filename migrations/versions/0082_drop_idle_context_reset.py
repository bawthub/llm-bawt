"""A quiet bot starts fresh on its next message only, so the idle sweep's job goes (TASK-5143).

An install that had the sweep on keeps starting fresh: "Start fresh when the
prompt cache expires" is turned on there, unless somebody already chose. A bot
that sweep was told to leave alone gets it turned off for itself. The
three settings of the nearly full reset before a bot's message go with it.

The scheduler also deletes the job at each start (``scheduler.RETIRED_JOB_TYPES``),
since going back a release brings it back; here it covers installs with the
scheduler off.

Revision ID: 0082_drop_idle_context_reset
Revises: 0081_helper_pcs
Create Date: 2027-01-01
"""

from __future__ import annotations

import json

import sqlalchemy as sa
from alembic import op

revision = "0082_drop_idle_context_reset"
down_revision = "0081_helper_pcs"
branch_labels = None
depends_on = None


def _left_alone(config_json: str | None) -> set[str]:
    try:
        listed = json.loads(config_json or "{}").get("protected_bot_ids")
    except (ValueError, AttributeError):
        return set()
    if not isinstance(listed, list):
        return set()
    return {bot.strip().lower() for bot in listed if isinstance(bot, str)}


def _keep_bots_left_alone(conn: sa.Connection) -> None:
    """Only where the setting is about to be turned on; a choice already made stands."""
    if conn.execute(sa.text("SELECT 1 FROM runtime_settings WHERE scope_type = 'global'"
                            " AND scope_id = '*' AND key = 'agent_auto_new_cache_expired'")).first():
        return
    sweeps = conn.execute(sa.text("SELECT config_json FROM scheduled_jobs WHERE enabled AND bot_id = '*'"
                                  " AND job_type::text = 'IDLE_CONTEXT_RESET'")).scalars().all()
    for bot in sorted(set().union(*map(_left_alone, sweeps))):
        conn.execute(sa.text("""
            INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
            SELECT 'bot', slug, 'agent_auto_new_cache_expired', 'false', now()
            FROM bot_profiles WHERE lower(slug) = :bot
            ON CONFLICT (scope_type, scope_id, key) DO NOTHING
        """), {"bot": bot})


def upgrade() -> None:
    _keep_bots_left_alone(op.get_bind())
    op.execute("""
        INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)
        SELECT 'global', '*', 'agent_auto_new_cache_expired', 'true', now()
        WHERE EXISTS (SELECT 1 FROM scheduled_jobs
                      WHERE job_type::text = 'IDLE_CONTEXT_RESET' AND bot_id = '*' AND enabled)
        ON CONFLICT (scope_type, scope_id, key) DO NOTHING
    """)
    op.execute("DELETE FROM job_runs WHERE job_id IN"
               " (SELECT id FROM scheduled_jobs WHERE job_type::text = 'IDLE_CONTEXT_RESET')")
    op.execute("DELETE FROM scheduled_jobs WHERE job_type::text = 'IDLE_CONTEXT_RESET'")
    op.execute("DELETE FROM runtime_settings WHERE key IN ('agent_context_warning_percent',"
               " 'agent_context_critical_percent', 'agent_context_critical_policy')")
    # A reset the sweep had queued: nothing can run it any more.
    op.execute("""
        UPDATE inter_bot_deliveries
        SET status = 'CANCELLED', last_error = 'the idle reset job was removed', claim_token = NULL,
            claim_owner = NULL, lease_expires_at = NULL, next_retry_at = NULL, updated_at = now()
        WHERE status = 'QUEUED' AND metadata_json->'new_session_intent'->>'origin' = 'scheduler'
    """)


def downgrade() -> None:
    # The rows can't come back from here.
    pass
