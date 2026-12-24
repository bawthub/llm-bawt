"""Deliveries: the durable queue of messages to bots, and its per-attempt evidence.

Takes these tables over from the runtime bootstrap (TASK-3977). A fresh
database gets them complete. On an existing one only what is missing is added.

Revision ID: 0029_deliveries
Revises: 0028_model_catalog
Create Date: 2026-12-24
"""

from __future__ import annotations

import logging

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import (
    column_flags,
    ensure_check_constraint,
    ensure_columns,
    ensure_relations,
    trigger_exists,
)

revision = "0029_deliveries"
down_revision = "0028_model_catalog"
branch_labels = None
depends_on = None

logger = logging.getLogger("llm_bawt.migrations.deliveries")

CHECKS = {
    "inter_bot_deliveries_status_check":
        "status IN ('QUEUED','STEERING','DISPATCHING','DELIVERED','FAILED','CANCELLED')",
    "inter_bot_deliveries_author_entity_type_check": "author_entity_type IN ('user','bot')",
    "inter_bot_deliveries_session_policy_check":
        "session_policy IN ('continue','reset_retain_history','reset_without_history')",
}

TABLES = {
    "inter_bot_deliveries": """
        CREATE TABLE inter_bot_deliveries (
            ordinal BIGSERIAL UNIQUE NOT NULL,
            id VARCHAR(96) PRIMARY KEY,
            sender_bot_id VARCHAR(128) NOT NULL,
            author_entity_type VARCHAR(16) NOT NULL DEFAULT 'bot',
            author_entity_id VARCHAR(128) NOT NULL,
            target_bot_id VARCHAR(128) NOT NULL,
            message TEXT NOT NULL,
            payload_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            metadata_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            user_message_id VARCHAR(96) UNIQUE NOT NULL,
            turn_id VARCHAR(128) UNIQUE NOT NULL,
            idempotency_key VARCHAR(256),
            project_id VARCHAR(128),
            task_id VARCHAR(128),
            message_kind VARCHAR(32),
            status VARCHAR(24) NOT NULL,
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 5,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            available_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            dispatch_started_at TIMESTAMPTZ,
            lease_expires_at TIMESTAMPTZ,
            delivered_at TIMESTAMPTZ,
            next_retry_at TIMESTAMPTZ,
            last_error TEXT,
            response_model VARCHAR(255),
            response_chars INTEGER
        )
    """,
    # Append-only; one row per attempt and kind (``delivery.events``).
    "delivery_events": """
        CREATE TABLE delivery_events (
            id BIGSERIAL PRIMARY KEY,
            delivery_id VARCHAR(96) NOT NULL,
            attempt_no INTEGER NOT NULL,
            kind VARCHAR(16) NOT NULL,
            evidence_json JSONB NOT NULL DEFAULT '{}'::jsonb,
            bridge_epoch BIGINT,
            at TIMESTAMPTZ NOT NULL DEFAULT now(),
            UNIQUE (delivery_id, attempt_no, kind)
        )
    """,
}

# Columns that came after the first release; a fresh table gets them here too.
ADDED_COLUMNS = {
    "claim_token": "VARCHAR(96)",
    "claim_owner": "VARCHAR(96)",
    "transport_accepted_at": "TIMESTAMPTZ",
    "target_turn_id": "VARCHAR(128)",
    # The sending bot's signed turn, stamped at admission.
    "sender_turn_id": "VARCHAR(128)",
    "delivery_mode": "VARCHAR(24)",
    "session_policy": "VARCHAR(32) NOT NULL DEFAULT 'continue'",
    "reset_status": "VARCHAR(24)",
    "reset_reason": "TEXT",
    "old_session_id": "VARCHAR(36)",
    "new_session_id": "VARCHAR(36)",
    "reset_at": "TIMESTAMPTZ",
    "overflow_recovery_count": "INTEGER NOT NULL DEFAULT 0",
    # Bumped by the trigger below on every UPDATE. Row locks serialize the
    # updates, so it follows commit order and consumers can drop older events.
    "revision": "BIGINT NOT NULL DEFAULT 0",
    # Per-attempt evidence.
    "kind": "VARCHAR(16)",
    "attempt_no": "INTEGER NOT NULL DEFAULT 1",
    "outcome": "VARCHAR(24)",
    "resent_from_id": "VARCHAR(96)",
    # ``control`` rows steer one pinned run past a held queue head.
    "lane": "VARCHAR(16) NOT NULL DEFAULT 'normal'",
    # The row whose turn this one rides (``delivery.batch``).
    "batch_head_id": "VARCHAR(96)",
    # When the sender was told of a cancellation; NULL = not yet.
    "cancel_notified_at": "TIMESTAMPTZ",
}

# Same conditions as ``delivery.cancel_notice``: cancelled or stopped rows
# whose sending bot has not been told.
CANCEL_PENDING = """
    (status='CANCELLED' OR (status='DELIVERED' AND metadata_json->>'stopped_after_start'='true'))
    AND cancel_notified_at IS NULL
    AND author_entity_type='bot' AND sender_bot_id <> target_bot_id
    AND message_kind IS DISTINCT FROM 'DELIVERY_CANCELLED'
    AND message_kind IS DISTINCT FROM 'DELIVERY_FAILED'
    AND metadata_json->'prompt_schedule' IS NULL
"""

IDEMPOTENCY_INDEX = {
    "uq_inter_bot_delivery_idempotency": """
        CREATE UNIQUE INDEX uq_inter_bot_delivery_idempotency ON inter_bot_deliveries
            (author_entity_type, author_entity_id, sender_bot_id, target_bot_id, idempotency_key)
        WHERE idempotency_key IS NOT NULL
    """,
}

# A partial index serves a query only while the query repeats its condition.
INDEXES = {
    "ix_inter_bot_delivery_dispatch": """
        CREATE INDEX ix_inter_bot_delivery_dispatch ON inter_bot_deliveries (target_bot_id, ordinal)
        WHERE status IN ('QUEUED','STEERING','DISPATCHING')
    """,
    "ix_inter_bot_delivery_retry": """
        CREATE INDEX ix_inter_bot_delivery_retry ON inter_bot_deliveries (available_at, ordinal)
        WHERE status = 'QUEUED'
    """,
    "ix_inter_bot_delivery_restart_retry_pending": """
        CREATE INDEX ix_inter_bot_delivery_restart_retry_pending ON inter_bot_deliveries (updated_at, ordinal)
        WHERE status = 'FAILED' AND metadata_json->>'restart_retry_pending' = 'true'
    """,
    # BotPolicyReceipt.reconcile
    "ix_inter_bot_delivery_reset_receipt_pending": """
        CREATE INDEX ix_inter_bot_delivery_reset_receipt_pending ON inter_bot_deliveries (updated_at)
        WHERE status='DELIVERED' AND delivery_mode='turn'
          AND session_policy IN ('reset_retain_history', 'reset_without_history')
          AND metadata_json->'new_session_receipt' IS NULL
    """,
    # NewSessionReceipt.reconcile_typed (session_lifecycle/receipt.py)
    "ix_inter_bot_delivery_typed_receipt_pending": """
        CREATE INDEX ix_inter_bot_delivery_typed_receipt_pending ON inter_bot_deliveries (updated_at)
        WHERE status='DELIVERED' AND session_policy='continue'
          AND metadata_json->'new_session_receipt' IS NULL
          AND metadata_json->'new_session_intent'->>'origin' IN ('chat_command', 'scheduler')
    """,
    # Recent rows by status (the task-chain dropped-delivery check).
    "ix_inter_bot_delivery_status_updated":
        "CREATE INDEX ix_inter_bot_delivery_status_updated ON inter_bot_deliveries (status, updated_at)",
    # A sender's recent rows (the fan-out batch limit on every bot send).
    "ix_inter_bot_delivery_sender_created":
        "CREATE INDEX ix_inter_bot_delivery_sender_created ON inter_bot_deliveries (sender_bot_id, created_at)",
    # The deliveries a turn received (mcp_server/review_provenance.py).
    "ix_inter_bot_delivery_target_turn": """
        CREATE INDEX ix_inter_bot_delivery_target_turn ON inter_bot_deliveries (target_turn_id)
        WHERE target_turn_id IS NOT NULL
    """,
    # A card's other name (task_session_route.card_aliases).
    "ix_inter_bot_delivery_task_aliases": """
        CREATE INDEX ix_inter_bot_delivery_task_aliases ON inter_bot_deliveries
        USING gin ((payload_json->'task_aliases')) WHERE payload_json ? 'task_aliases'
    """,
    # Quota follow-ups (quota_fallback_reconcile._PENDING_DIGESTS).
    "ix_inter_bot_delivery_quota_fallback": """
        CREATE INDEX ix_inter_bot_delivery_quota_fallback ON inter_bot_deliveries (created_at)
        WHERE metadata_json ? 'quota_fallback_of'
    """,
    "ix_inter_bot_delivery_control_head": """
        CREATE INDEX ix_inter_bot_delivery_control_head ON inter_bot_deliveries (target_bot_id, ordinal)
        WHERE lane = 'control' AND status = 'QUEUED'
    """,
    "ix_inter_bot_delivery_control_run": """
        CREATE INDEX ix_inter_bot_delivery_control_run ON inter_bot_deliveries
            (target_bot_id, ((metadata_json->'control'->>'run_key')))
        WHERE lane = 'control'
    """,
    "ix_inter_bot_delivery_batch_head": """
        CREATE INDEX ix_inter_bot_delivery_batch_head ON inter_bot_deliveries (batch_head_id)
        WHERE batch_head_id IS NOT NULL
    """,
    "ix_inter_bot_delivery_cancel_notice": f"""
        CREATE INDEX ix_inter_bot_delivery_cancel_notice ON inter_bot_deliveries (updated_at, ordinal)
        WHERE {CANCEL_PENDING}
    """,
    "ix_inter_bot_delivery_stopped_notice": """
        CREATE INDEX ix_inter_bot_delivery_stopped_notice ON inter_bot_deliveries (updated_at, ordinal)
        WHERE status='DELIVERED' AND metadata_json->>'stopped_after_start'='true' AND cancel_notified_at IS NULL
    """,
    # Failure origins with no decision yet (``delivery.failure_notice``).
    "ix_inter_bot_delivery_failure_pending": """
        CREATE INDEX ix_inter_bot_delivery_failure_pending ON inter_bot_deliveries (updated_at, ordinal)
        WHERE metadata_json ? '_failure_origin' AND NOT (metadata_json ? '_failure_notice')
    """,
}

BUMP_REVISION = """
CREATE OR REPLACE FUNCTION inter_bot_deliveries_bump_revision() RETURNS trigger AS $$
        BEGIN
            NEW.revision := OLD.revision + 1;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
"""

# Settles a batch's followers with their head, on every head status change
# whatever code path makes it. ``delivery.batch.stage_followers`` records it.
SETTLE_BATCH = """
CREATE OR REPLACE FUNCTION inter_bot_deliveries_settle_batch() RETURNS trigger AS $$
        BEGIN
            IF NEW.status = OLD.status
               OR NOT (COALESCE(OLD.metadata_json, '{}'::jsonb) ? 'batch_member_ids') THEN
                RETURN NEW;
            END IF;
            IF NEW.status = 'DELIVERED' THEN
                UPDATE inter_bot_deliveries SET status='DELIVERED',
                    delivered_at=COALESCE(delivered_at, now()), updated_at=now()
                WHERE batch_head_id=NEW.id AND status='DISPATCHING' AND delivery_mode='batched';
            ELSIF NEW.status = 'FAILED'
                  AND (COALESCE(NEW.metadata_json->>'restart_retry_pending', '') = 'true'
                       OR current_setting('llm_bawt.batch_hold', true) = NEW.id) THEN
                -- A restart-retry decision is pending: settle_retry() decides
                -- the followers with it, keeping the batch under one owner.
                RETURN NEW;
            ELSIF NEW.status = 'QUEUED' THEN
                UPDATE inter_bot_deliveries SET status='QUEUED', delivery_mode=NULL,
                    target_turn_id=NULL, available_at=now(), next_retry_at=NULL,
                    last_error='released with its inbox batch head', updated_at=now()
                WHERE batch_head_id=NEW.id AND status='DISPATCHING' AND delivery_mode='batched';
            ELSIF NEW.status IN ('FAILED', 'CANCELLED') THEN
                UPDATE inter_bot_deliveries SET status=NEW.status,
                    last_error=COALESCE(NEW.last_error, 'inbox batch head ended'), updated_at=now()
                WHERE batch_head_id=NEW.id AND status='DISPATCHING' AND delivery_mode='batched';
            ELSE
                RETURN NEW;
            END IF;
            IF NEW.status <> 'DELIVERED' THEN
                NEW.metadata_json := NEW.metadata_json - 'batch_member_ids' - 'batch_prompt';
            END IF;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
"""

TRIGGERS = {
    "inter_bot_deliveries_revision": """
        CREATE TRIGGER inter_bot_deliveries_revision BEFORE UPDATE ON inter_bot_deliveries
        FOR EACH ROW EXECUTE FUNCTION inter_bot_deliveries_bump_revision()
    """,
    "inter_bot_deliveries_batch_settle": """
        CREATE TRIGGER inter_bot_deliveries_batch_settle BEFORE UPDATE OF status ON inter_bot_deliveries
        FOR EACH ROW EXECUTE FUNCTION inter_bot_deliveries_settle_batch()
    """,
}


def _require_author(conn) -> None:
    """Name an author on every row. Before the columns, a bot was always the author."""
    ensure_columns(conn, "inter_bot_deliveries", {
        "author_entity_type": ("VARCHAR(16)", "'bot'::character varying"),
        "author_entity_id": ("VARCHAR(128)", None),
    })
    flags = column_flags(conn, "inter_bot_deliveries")
    optional = [name for name in ("author_entity_type", "author_entity_id") if not flags[name][0]]
    if not optional:
        return
    conn.execute(text("""
        UPDATE inter_bot_deliveries SET author_entity_type='bot', author_entity_id=sender_bot_id
        WHERE author_entity_type IS NULL OR author_entity_id IS NULL
    """))
    conn.execute(text("ALTER TABLE inter_bot_deliveries "
                      + ", ".join(f"ALTER COLUMN {name} SET NOT NULL" for name in optional)))


def _settle_history(conn, added: set[str]) -> None:
    """Mark the rows older than a column whose NULL means something."""
    if "outcome" in added:
        # Rows from before the evidence existed are never reinterpreted.
        conn.execute(text("""
            UPDATE inter_bot_deliveries SET outcome='legacy'
            WHERE status IN ('DELIVERED','FAILED','CANCELLED')
        """))
    if "cancel_notified_at" in added:
        from llm_bawt.bot_tags import BehaviorTag, sql_allowed

        # NULL means "still to be told", so old cancellations are stamped and
        # never announced. A private bot's rows are never touched.
        sender, sender_params = sql_allowed(
            "inter_bot_deliveries.sender_bot_id", {BehaviorTag.PRIVATE}, prefix="snd")
        target, target_params = sql_allowed(
            "inter_bot_deliveries.target_bot_id", {BehaviorTag.PRIVATE}, prefix="tgt")
        stamped = conn.execute(text(
            f"UPDATE inter_bot_deliveries SET cancel_notified_at=now()"
            f" WHERE {CANCEL_PENDING} AND {sender} AND {target}"
        ), {**sender_params, **target_params}).rowcount
        logger.info("Deliveries: %d old cancellations stamped, never notified", stamped)


def _index_idempotency(conn) -> None:
    """One delivery per author and key; the first releases left the author out."""
    current = conn.execute(text(
        "SELECT pg_get_indexdef(to_regclass('uq_inter_bot_delivery_idempotency'))")).scalar()
    if current and "author_entity_type" not in current:
        conn.execute(text("DROP INDEX uq_inter_bot_delivery_idempotency"))
    ensure_relations(conn, IDEMPOTENCY_INDEX)


def create_tables(conn) -> None:
    """Bring the delivery tables to this revision, looking at the current schema only."""
    search_path = conn.execute(text("SELECT current_setting('search_path')")).scalar_one()
    conn.execute(text("SELECT set_config('search_path', quote_ident(current_schema()), true)"))
    created = ensure_relations(conn, TABLES)
    _require_author(conn)
    before = column_flags(conn, "inter_bot_deliveries")
    ensure_columns(conn, "inter_bot_deliveries", {name: (kind, None) for name, kind in ADDED_COLUMNS.items()})
    if "inter_bot_deliveries" not in created:
        _settle_history(conn, ADDED_COLUMNS.keys() - before.keys())
    for name, rule in CHECKS.items():
        ensure_check_constraint(conn, "inter_bot_deliveries", name, rule)
    _index_idempotency(conn)
    if "ix_inter_bot_delivery_task_aliases" in ensure_relations(conn, INDEXES):
        # Autovacuum may take days to analyze a new expression index.
        conn.execute(text("ANALYZE inter_bot_deliveries"))
    # After the history updates: those must not count as revisions or settle a batch.
    conn.execute(text(BUMP_REVISION))
    conn.execute(text(SETTLE_BATCH))
    for name, ddl in TRIGGERS.items():
        if not trigger_exists(conn, "inter_bot_deliveries", name):
            conn.execute(text(ddl))
    conn.execute(text("SELECT set_config('search_path', :path, true)"), {"path": search_path})


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0029_deliveries inspects the live catalog; run it online, not with --sql")
    create_tables(op.get_bind())


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
