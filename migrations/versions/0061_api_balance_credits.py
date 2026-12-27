"""Credits with expiry dates behind one API balance (TASK-4548).

One key can hold several grants that end on different days. ``credits`` lists
them as they stood when the balance was set: ``[{"amount_usd": "98.19",
"expires_at": 1769046300}]``, ``expires_at`` in unix seconds or null. NULL means
the balance was set as one amount with no date, as every existing row was.

Revision ID: 0061_api_balance_credits
Revises: 0060_computer_access_requests
Create Date: 2026-12-27
"""

from __future__ import annotations

from alembic import context, op

from llm_bawt.utils.schema import ensure_columns

revision = "0061_api_balance_credits"
down_revision = "0060_computer_access_requests"
branch_labels = None
depends_on = None


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0061_api_balance_credits inspects the live catalog; run it online, not with --sql")
    ensure_columns(op.get_bind(), "api_balances", {"credits": ("JSONB", None)})


def downgrade() -> None:
    # Preserve every date the user entered.
    pass
