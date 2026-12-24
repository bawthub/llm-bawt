"""Idempotent DDL for ``inter_bot_deliveries`` (split from inter_bot_delivery.py).

``InterBotDeliveryStore._ensure_schema`` runs this once per process through
its ``SchemaBootstrapGuard``. Every statement is safe to re-run.
"""

from __future__ import annotations

from sqlalchemy import text as sa_text

from .inter_bot_batch import ensure_batch_schema
from .inter_bot_control_lane import ensure_control_lane_schema
from .utils.schema import column_flags, ensure_check_constraint, ensure_relations, trigger_exists

# TASK-2886: the leader sweeps and the per-send fan-out check read this table
# about once a second. Without these each read was a full scan that kept
# evicting PostgreSQL's buffer cache.
_SWEEP_INDEXES = {
    # BotPolicyReceipt.reconcile; the predicate matches its WHERE clause.
    "ix_inter_bot_delivery_reset_receipt_pending": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_reset_receipt_pending
        ON inter_bot_deliveries (updated_at)
        WHERE status='DELIVERED' AND delivery_mode='turn'
          AND session_policy IN ('reset_retain_history', 'reset_without_history')
          AND metadata_json->'new_session_receipt' IS NULL
    """,
    # NewSessionReceipt.reconcile_typed (session_lifecycle/receipt.py); the
    # predicate repeats its WHERE clauses so the planner can use it.
    "ix_inter_bot_delivery_typed_receipt_pending": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_typed_receipt_pending
        ON inter_bot_deliveries (updated_at)
        WHERE status='DELIVERED' AND session_policy='continue'
          AND metadata_json->'new_session_receipt' IS NULL
          AND metadata_json->'new_session_intent'->>'origin' IN ('chat_command', 'scheduler')
    """,
    # Recent rows by status (the task-chain dropped-delivery check).
    "ix_inter_bot_delivery_status_updated": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_status_updated
        ON inter_bot_deliveries (status, updated_at)
    """,
    # A sender's recent rows (the fan-out batch limit on every bot send).
    "ix_inter_bot_delivery_sender_created": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_sender_created
        ON inter_bot_deliveries (sender_bot_id, created_at)
    """,
    # The deliveries a turn received (mcp_server/review_provenance.py).
    "ix_inter_bot_delivery_target_turn": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_target_turn
        ON inter_bot_deliveries (target_turn_id) WHERE target_turn_id IS NOT NULL
    """,
    # A card's other name (task_session_route.card_aliases).
    "ix_inter_bot_delivery_task_aliases": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_task_aliases
        ON inter_bot_deliveries USING gin ((payload_json->'task_aliases'))
        WHERE payload_json ? 'task_aliases'
    """,
    # Quota follow-ups (quota_fallback_reconcile._PENDING_DIGESTS).
    "ix_inter_bot_delivery_quota_fallback": """
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_quota_fallback
        ON inter_bot_deliveries (created_at) WHERE metadata_json ? 'quota_fallback_of'
    """,
}


def bootstrap_delivery_schema(conn) -> None:
    conn.execute(sa_text("""
        CREATE TABLE IF NOT EXISTS inter_bot_deliveries (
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
            response_chars INTEGER,
            claim_token VARCHAR(96),
            claim_owner VARCHAR(96),
            transport_accepted_at TIMESTAMPTZ,
            target_turn_id VARCHAR(128),
            sender_turn_id VARCHAR(128),
            delivery_mode VARCHAR(24),
            session_policy VARCHAR(32) NOT NULL DEFAULT 'continue',
            reset_status VARCHAR(24),
            reset_reason TEXT,
            old_session_id VARCHAR(36),
            new_session_id VARCHAR(36),
            reset_at TIMESTAMPTZ,
            overflow_recovery_count INTEGER NOT NULL DEFAULT 0,
            CHECK (status IN ('QUEUED','STEERING','DISPATCHING','DELIVERED','FAILED','CANCELLED')),
            CHECK (author_entity_type IN ('user','bot')),
            CHECK (session_policy IN ('continue','reset_retain_history','reset_without_history'))
        )
    """))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS author_entity_type VARCHAR(16)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS author_entity_id VARCHAR(128)"
    ))
    # TASK-3320: each ALTER below takes ACCESS EXCLUSIVE even when it changes
    # nothing, so it runs only when the catalog says it is needed.
    flags = column_flags(conn, "inter_bot_deliveries")
    type_not_null, type_default = flags.get("author_entity_type", (False, None))
    id_not_null, _ = flags.get("author_entity_id", (False, None))
    if not (type_not_null and id_not_null):
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries
            SET author_entity_type='bot', author_entity_id=sender_bot_id
            WHERE author_entity_type IS NULL OR author_entity_id IS NULL
        """))
    if not type_not_null:
        conn.execute(sa_text(
            "ALTER TABLE inter_bot_deliveries ALTER COLUMN author_entity_type SET NOT NULL"
        ))
    if not (type_default or "").startswith("'bot'"):
        conn.execute(sa_text(
            "ALTER TABLE inter_bot_deliveries ALTER COLUMN author_entity_type SET DEFAULT 'bot'"
        ))
    if not id_not_null:
        conn.execute(sa_text(
            "ALTER TABLE inter_bot_deliveries ALTER COLUMN author_entity_id SET NOT NULL"
        ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS claim_token VARCHAR(96)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS claim_owner VARCHAR(96)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS transport_accepted_at TIMESTAMPTZ"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS target_turn_id VARCHAR(128)"
    ))
    # TASK-1249: the sending bot's signed turn, stamped at admission.
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS sender_turn_id VARCHAR(128)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS delivery_mode VARCHAR(24)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS session_policy VARCHAR(32) NOT NULL DEFAULT 'continue'"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS reset_status VARCHAR(24)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS reset_reason TEXT"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS old_session_id VARCHAR(36)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS new_session_id VARCHAR(36)"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS reset_at TIMESTAMPTZ"
    ))
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS overflow_recovery_count INTEGER NOT NULL DEFAULT 0"
    ))
    # TASK-1300: a per-row revision, bumped by the database on every
    # UPDATE. Row locks serialize the updates, so it follows commit
    # order. Lifecycle events carry it and consumers drop any event
    # older than one they've already shown; publishing is async and
    # can't otherwise promise that order.
    conn.execute(sa_text(
        "ALTER TABLE inter_bot_deliveries ADD COLUMN IF NOT EXISTS revision BIGINT NOT NULL DEFAULT 0"
    ))
    conn.execute(sa_text("""
        CREATE OR REPLACE FUNCTION inter_bot_deliveries_bump_revision() RETURNS trigger AS $$
        BEGIN
            NEW.revision := OLD.revision + 1;
            RETURN NEW;
        END;
        $$ LANGUAGE plpgsql
    """))
    if not trigger_exists(conn, "inter_bot_deliveries", "inter_bot_deliveries_revision"):
        conn.execute(sa_text("""
            CREATE OR REPLACE TRIGGER inter_bot_deliveries_revision
            BEFORE UPDATE ON inter_bot_deliveries
            FOR EACH ROW EXECUTE FUNCTION inter_bot_deliveries_bump_revision()
        """))
    for name, check_sql in (
        ("inter_bot_deliveries_status_check",
         "status IN ('QUEUED','STEERING','DISPATCHING','DELIVERED','FAILED','CANCELLED')"),
        ("inter_bot_deliveries_author_entity_type_check",
         "author_entity_type IN ('user','bot')"),
        ("inter_bot_deliveries_session_policy_check",
         "session_policy IN ('continue','reset_retain_history','reset_without_history')"),
    ):
        ensure_check_constraint(conn, "inter_bot_deliveries", name, check_sql)
    idempotency_index = conn.execute(sa_text(
        "SELECT pg_get_indexdef(to_regclass('uq_inter_bot_delivery_idempotency'))"
    )).scalar()
    if not idempotency_index or "author_entity_type" not in idempotency_index:
        conn.execute(sa_text("""
            DROP INDEX IF EXISTS uq_inter_bot_delivery_idempotency
        """))
        conn.execute(sa_text("""
            CREATE UNIQUE INDEX uq_inter_bot_delivery_idempotency
            ON inter_bot_deliveries (
                author_entity_type, author_entity_id,
                sender_bot_id, target_bot_id, idempotency_key
            )
            WHERE idempotency_key IS NOT NULL
        """))
    conn.execute(sa_text("""
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_dispatch
        ON inter_bot_deliveries (target_bot_id, ordinal)
        WHERE status IN ('QUEUED','STEERING','DISPATCHING')
    """))
    conn.execute(sa_text("""
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_retry
        ON inter_bot_deliveries (available_at, ordinal)
        WHERE status = 'QUEUED'
    """))
    conn.execute(sa_text("""
        CREATE INDEX IF NOT EXISTS ix_inter_bot_delivery_restart_retry_pending
        ON inter_bot_deliveries (updated_at, ordinal)
        WHERE status = 'FAILED' AND metadata_json->>'restart_retry_pending' = 'true'
    """))
    # TASK-2480 (MDv2 C1): additive per-attempt evidence. Old rows get
    # outcome='legacy' and are never reinterpreted. Only the run that adds the
    # column marks them; later boots never relabel rows created after it.
    first_c1_boot = conn.execute(sa_text("""
        SELECT 1 FROM information_schema.columns
        WHERE table_schema=current_schema() AND table_name='inter_bot_deliveries'
          AND column_name='outcome'
    """)).first() is None
    for ddl in (
        "ADD COLUMN IF NOT EXISTS kind VARCHAR(16)",
        "ADD COLUMN IF NOT EXISTS attempt_no INTEGER NOT NULL DEFAULT 1",
        "ADD COLUMN IF NOT EXISTS outcome VARCHAR(24)",
        "ADD COLUMN IF NOT EXISTS resent_from_id VARCHAR(96)",
    ):
        conn.execute(sa_text(f"ALTER TABLE inter_bot_deliveries {ddl}"))
    if first_c1_boot:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET outcome='legacy'
            WHERE status IN ('DELIVERED','FAILED','CANCELLED')
        """))
    from .delivery.events import ensure_delivery_events_schema

    ensure_delivery_events_schema(conn)
    ensure_control_lane_schema(conn)  # TASK-1431 control lane
    ensure_batch_schema(conn)  # TASK-1252 idle inbox batches
    if "ix_inter_bot_delivery_task_aliases" in ensure_relations(conn, _SWEEP_INDEXES):
        # Autovacuum may take days to analyze a new expression index.
        conn.execute(sa_text("ANALYZE inter_bot_deliveries"))
