"""Prepaid API balances: the per-provider counter and the ledger of billed calls.

Takes both tables over from the runtime bootstrap (TASK-3977). A fresh database
gets them complete. On an existing one only what is missing is added.

An install from before the ledger gets it filled from its turn logs once, and a
balance it kept in the ``anthropic_api_balance_anchor`` setting moves into the
counter. Balances set before zero was allowed keep their amount.

Revision ID: 0038_api_balances
Revises: 0037_small_stores
Create Date: 2026-12-24
"""

from __future__ import annotations

import json
from datetime import datetime
from decimal import Decimal, InvalidOperation

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import ensure_columns, ensure_relations

revision = "0038_api_balances"
down_revision = "0037_small_stores"
branch_labels = None
depends_on = None

TABLES = {
    "api_balance_ledger": """
        CREATE TABLE api_balance_ledger (
            turn_id VARCHAR(128) PRIMARY KEY,
            provider VARCHAR(64) NOT NULL,
            access_path_key VARCHAR(64) NOT NULL,
            turn_created_at TIMESTAMPTZ NOT NULL,
            cost_usd NUMERIC(18, 8),
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
    "api_balances": """
        CREATE TABLE api_balances (
            provider VARCHAR(64) PRIMARY KEY,
            anchor_usd NUMERIC(18, 8) NOT NULL
                CONSTRAINT api_balances_anchor_usd_nonnegative CHECK (anchor_usd >= 0),
            anchor_at TIMESTAMPTZ NOT NULL,
            spent_usd NUMERIC(18, 8) NOT NULL DEFAULT 0,
            unpriced_turns INTEGER NOT NULL DEFAULT 0,
            updated_at TIMESTAMPTZ NOT NULL
        )
    """,
}

# Background calls joined the ledger later; every earlier row is a chat turn.
ADDED_COLUMNS = {
    "source": ("VARCHAR(16) NOT NULL DEFAULT 'chat'", "'chat'::character varying"),
    "usage_json": ("TEXT", None),
}

INDEXES = {
    "ix_api_balance_ledger_provider_created":
        "CREATE INDEX ix_api_balance_ledger_provider_created ON api_balance_ledger (provider, turn_created_at)",
}

# The access paths billed per token, and whose balance each one draws on.
PROVIDERS = {
    "anthropic-api": "anthropic_api",
    "moonshot-anthropic": "moonshot",
    "openai-api": "openai_api",
    "openai-responses": "openai_api",
    "openrouter-anthropic": "openrouter",
    "openrouter-chat": "openrouter",
    "xai-chat": "xai",
    "xai-responses": "xai",
}
OLD_ANCHOR_SETTING = "anthropic_api_balance_anchor"
OLD_ANCHOR_PROVIDER = "anthropic_api"


def _object(raw) -> dict:
    try:
        parsed = json.loads(raw) if raw else None
    except ValueError:
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _amount(raw) -> Decimal | None:
    if raw is None or isinstance(raw, bool):
        return None
    try:
        amount = Decimal(str(raw))
    except InvalidOperation:
        return None
    return amount if amount.is_finite() else None


def _cost(usage: dict) -> Decimal | None:
    if usage.get("cost_kind") not in (None, "billed"):
        return None
    cost = _amount(usage.get("total_cost_usd"))
    if cost is None or cost < 0:
        return None
    try:
        # Half to even, as the app does; the column would round half up.
        return cost.quantize(Decimal("0.00000001"))
    except InvalidOperation:  # too large to hold
        return None


def allow_a_zero_balance(conn) -> None:
    names = set(conn.execute(text(
        "SELECT conname FROM pg_constraint WHERE conrelid = 'api_balances'::regclass AND contype = 'c'"
    )).scalars())
    if "api_balances_anchor_usd_nonnegative" not in names:
        conn.execute(text("ALTER TABLE api_balances ADD CONSTRAINT api_balances_anchor_usd_nonnegative"
                          " CHECK (anchor_usd >= 0)"))
    if "api_balances_anchor_usd_check" in names:
        conn.execute(text("ALTER TABLE api_balances DROP CONSTRAINT api_balances_anchor_usd_check"))


def fill_ledger(conn) -> None:
    """One row per finished turn on a billed path. A turn with no usable cost stays unpriced."""
    turns = conn.execute(text(
        "SELECT id, created_at, token_usage_json FROM turn_logs"
        " WHERE ended_at IS NOT NULL AND token_usage_json LIKE '%access_path%'"
    )).all()
    entries = []
    for turn_id, created_at, raw in turns:
        usage = _object(raw)
        path = usage.get("access_path")
        key = path.get("key") if isinstance(path, dict) else None
        if not isinstance(key, str) or key not in PROVIDERS:
            continue
        entries.append({"turn": turn_id, "provider": PROVIDERS[key], "path": key, "created": created_at,
                        "cost": _cost(usage)})
    if entries:
        conn.execute(text(
            "INSERT INTO api_balance_ledger"
            " (turn_id, provider, access_path_key, turn_created_at, cost_usd, updated_at)"
            " VALUES (:turn, :provider, :path, :created, :cost, now())"
        ), entries)


def move_old_anchor(conn) -> None:
    """The setting becomes the counter's row, unless there is one, and what was spent since is counted.

    An unreadable setting is dropped.
    """
    raw = conn.execute(text(
        "DELETE FROM runtime_settings WHERE scope_type = 'global' AND key = :key RETURNING value_json"
    ), {"key": OLD_ANCHOR_SETTING}).scalars().first()
    value = _object(raw)
    amount = _amount(value.get("amount_usd"))
    try:
        anchor_at = datetime.fromisoformat(str(value.get("as_of")))
    except ValueError:
        return
    if amount is None or amount <= 0 or anchor_at.tzinfo is None:
        return
    conn.execute(text(
        "INSERT INTO api_balances (provider, anchor_usd, anchor_at, updated_at)"
        " VALUES (:provider, :amount, :at, now()) ON CONFLICT (provider) DO NOTHING"
    ), {"provider": OLD_ANCHOR_PROVIDER, "amount": amount, "at": anchor_at})
    conn.execute(text("""
        UPDATE api_balances b SET (spent_usd, unpriced_turns, updated_at) = (
            SELECT COALESCE(SUM(cost_usd), 0), COUNT(*) FILTER (WHERE cost_usd IS NULL), now()
            FROM api_balance_ledger l WHERE l.provider = b.provider AND l.turn_created_at > b.anchor_at
        ) WHERE b.provider = :provider
    """), {"provider": OLD_ANCHOR_PROVIDER})


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0038_api_balances inspects the live catalog; run it online, not with --sql")
    conn = op.get_bind()
    created = ensure_relations(conn, TABLES)
    ensure_columns(conn, "api_balance_ledger", ADDED_COLUMNS)
    ensure_relations(conn, INDEXES)
    allow_a_zero_balance(conn)
    if "api_balance_ledger" in created:
        fill_ledger(conn)
    move_old_anchor(conn)


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
