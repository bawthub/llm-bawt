"""Let usage reports see that a turn moved to the bot's fallback account (TASK-4798).

``turn_usage_summary`` picks the fields a report reads out of a turn's full usage
record. It now keeps ``route_switch`` too, which splits the turn between its two
accounts. No stored summary changes: no turn from before this has that field.

Revision ID: 0068_usage_summary_switch
Revises: 0067_version_check_off
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import op
from sqlalchemy import text

revision = "0068_usage_summary_switch"
down_revision = "0067_version_check_off"
branch_labels = None
depends_on = None


def _summary(fields: str) -> str:
    # The body is 0064's; only the field list differs.
    return f"""
    CREATE OR REPLACE FUNCTION turn_usage_summary(raw text) RETURNS json
    LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE AS $fn$
BEGIN
    -- Text that is JSON can still hold escapes Postgres can't read, and an error here
    -- would fail the turn's own save.
    IF raw IS NULL OR raw IS NOT JSON OBJECT OR NOT pg_input_is_valid(raw, 'jsonb') THEN
        RETURN NULL;
    END IF;
    RETURN (SELECT row_to_json(u) FROM json_to_record(raw::json) AS u(
        {fields}));
END
$fn$
"""


FIELDS = """access_path json, turn_request_totals json, total_cost_usd json,
        output_tokens json, cost_source json, usage_status json"""


def upgrade() -> None:
    op.get_bind().execute(text(_summary(f"{FIELDS}, route_switch json")))


def downgrade() -> None:
    op.get_bind().execute(text(_summary(FIELDS)))
