"""Keep the few numbers a usage report reads beside each turn's full record (TASK-4714).

``turn_logs.token_usage_json`` is mostly context detail, stored compressed out of
line, and unpacking it for a month of turns took most of the Usage page's time. A
trigger fills ``usage_summary`` from it on every write, so any release's write keeps
the two in step. The full record is not changed.

Turns from before this keep NULL. Filling them here would hold the table's lock for
the whole rewrite, so a report unpacks those itself: see ``task_retro_read``. Online
only: it inspects the live catalog, so a replay takes no table lock.

Revision ID: 0064_turn_usage_summary
Revises: 0063_key_add_requests
Create Date: 2026-12-29
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, trigger_exists

revision = "0064_turn_usage_summary"
down_revision = "0063_key_add_requests"
branch_labels = None
depends_on = None

TRIGGER = "turn_logs_usage_summary_fill"

# The fields usage_facts() reads. Not a scalar subquery in the report: Postgres
# would not run one in its parallel workers.
SUMMARY = """
    CREATE OR REPLACE FUNCTION turn_usage_summary(raw text) RETURNS json
    LANGUAGE plpgsql IMMUTABLE PARALLEL SAFE AS $fn$
BEGIN
    -- Text that is JSON can still hold escapes Postgres can't read, and an error here
    -- would fail the turn's own save.
    IF raw IS NULL OR raw IS NOT JSON OBJECT OR NOT pg_input_is_valid(raw, 'jsonb') THEN
        RETURN NULL;
    END IF;
    RETURN (SELECT row_to_json(u) FROM json_to_record(raw::json) AS u(
        access_path json, turn_request_totals json, total_cost_usd json,
        output_tokens json, cost_source json, usage_status json));
END
$fn$
"""

FILL = f"""
    CREATE OR REPLACE FUNCTION {TRIGGER}() RETURNS trigger
    LANGUAGE plpgsql AS $fn$
BEGIN
    NEW.usage_summary := turn_usage_summary(NEW.token_usage_json);
    RETURN NEW;
END
$fn$
"""


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0064_turn_usage_summary inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    ensure_columns(conn, "turn_logs", {"usage_summary": ("JSON", None)})
    conn.execute(text(SUMMARY))
    conn.execute(text(FILL))
    if not trigger_exists(conn, "turn_logs", TRIGGER):
        conn.execute(text(
            f"CREATE TRIGGER {TRIGGER} BEFORE INSERT OR UPDATE OF token_usage_json"
            f" ON turn_logs FOR EACH ROW EXECUTE FUNCTION {TRIGGER}()"))


def downgrade() -> None:
    conn = op.get_bind()
    conn.execute(text(f"DROP TRIGGER IF EXISTS {TRIGGER} ON turn_logs"))
    conn.execute(text(f"DROP FUNCTION IF EXISTS {TRIGGER}()"))
    conn.execute(text("DROP FUNCTION IF EXISTS turn_usage_summary(text)"))
    op.drop_column("turn_logs", "usage_summary")
