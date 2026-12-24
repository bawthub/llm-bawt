"""The model catalog: models, access paths, endpoints, and the bots' link to them.

Takes these tables over from the runtime bootstrap (TASK-3977), with the bot
harness rule, endpoint key and endpoint trigger. A fresh database gets them
complete. On an existing one only what is missing is added, so a database the
previous release ran on needs no table DDL. The rows (standard access paths, bot
repair) stay with ``llm_bawt.memory.model_catalog_migration``.

Revision ID: 0028_model_catalog
Revises: 0027_bots
Create Date: 2026-12-24
"""

from __future__ import annotations

from alembic import context, op
from sqlalchemy import text

from llm_bawt.utils.schema import (
    column_flags,
    ensure_check_constraint,
    ensure_columns,
    ensure_relations,
)

revision = "0028_model_catalog"
down_revision = "0027_bots"
branch_labels = None
depends_on = None

TABLES = {
    "models": """
        CREATE TABLE models (
            id BIGSERIAL PRIMARY KEY,
            key VARCHAR(128) NOT NULL UNIQUE,
            vendor VARCHAR(64) NOT NULL,
            display_name VARCHAR(256) NOT NULL,
            description TEXT,
            default_context_window INTEGER NOT NULL,
            default_tool_support VARCHAR(64),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            compact_threshold INTEGER,
            pricing_threshold INTEGER,
            CONSTRAINT models_context_window_positive CHECK (default_context_window > 0)
        )
    """,
    "access_paths": """
        CREATE TABLE access_paths (
            id BIGSERIAL PRIMARY KEY,
            key VARCHAR(128) NOT NULL UNIQUE,
            vendor VARCHAR(64) NOT NULL,
            protocol VARCHAR(32) NOT NULL,
            base_url TEXT,
            auth_mechanism VARCHAR(64) NOT NULL,
            engine_kind VARCHAR(64),
            system_prompt_overrides JSONB NOT NULL DEFAULT '{}'::jsonb,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT access_paths_protocol_check
                CHECK (protocol IN ('chat-completions', 'responses', 'anthropic-messages'))
        )
    """,
    "model_endpoints": """
        CREATE TABLE model_endpoints (
            id BIGSERIAL PRIMARY KEY,
            model_id BIGINT NOT NULL REFERENCES models (id) ON DELETE CASCADE,
            access_path_id BIGINT NOT NULL REFERENCES access_paths (id) ON DELETE RESTRICT,
            upstream_model_id VARCHAR(512),
            serving_config JSONB NOT NULL DEFAULT '{}'::jsonb,
            context_window_override INTEGER,
            tool_support_override VARCHAR(64),
            pricing JSONB,
            created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            CONSTRAINT model_endpoints_model_access_key UNIQUE (model_id, access_path_id)
        )
    """,
}

# Columns that came after each table's first release.
ADDED_COLUMNS = {
    "models": {
        # Claude Code auto-compact window; NULL = global agent_compact_threshold.
        "compact_threshold": "INTEGER",
        # Long-context pricing tier boundary (input tokens); NULL = the 200,000
        # default, 0 = no warning. Display only.
        "pricing_threshold": "INTEGER",
    },
    "access_paths": {"system_prompt_overrides": "JSONB NOT NULL DEFAULT '{}'::jsonb"},
}

MODEL_CHECKS = {
    "models_compact_threshold_positive": "compact_threshold IS NULL OR compact_threshold > 0",
    "models_pricing_threshold_nonnegative": "pricing_threshold IS NULL OR pricing_threshold >= 0",
}

INDEXES = {
    "idx_model_endpoints_model_id": "CREATE INDEX idx_model_endpoints_model_id ON model_endpoints (model_id)",
    "idx_model_endpoints_access_path_id":
        "CREATE INDEX idx_model_endpoints_access_path_id ON model_endpoints (access_path_id)",
    "idx_bot_profiles_endpoint_id": "CREATE INDEX idx_bot_profiles_endpoint_id ON bot_profiles (endpoint_id)",
}

HARNESS_RULE = "harness IN ('chat','claude-code','codex','claude-proxy')"
HARNESS_DEFAULT = "'chat'::character varying"
# Spelled as pg_get_constraintdef reports it. The first releases had SET NULL.
ENDPOINT_KEY = ("FOREIGN KEY (endpoint_id) REFERENCES model_endpoints(id)"
                " ON UPDATE CASCADE ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED")

# Unchanged from v0.1.222, which compares this body before it trusts the catalog.
ENDPOINT_GUARD = """
CREATE OR REPLACE FUNCTION bot_profiles_check_model_endpoint()
RETURNS TRIGGER AS $$
DECLARE
    endpoint_protocol TEXT;
    endpoint_vendor TEXT;
    endpoint_model_key TEXT;
    endpoint_auth TEXT;
BEGIN
    -- No model (TASK-3185): only an outside-agent identity, which never runs.
    -- The API decides who may (tagged external and inactive); tags live in
    -- another table and are written after the profile on create.
    IF NEW.endpoint_id IS NULL THEN
        NEW.default_model := NULL;
        NEW.secondary_endpoint_id := NULL;
        NEW.agent_backend := CASE NEW.harness
            WHEN 'chat' THEN NULL
            WHEN 'claude-proxy' THEN 'claude-code'
            ELSE NEW.harness
        END;
        RETURN NEW;
    END IF;

    SELECT a.protocol, a.vendor, m.key, a.auth_mechanism
      INTO endpoint_protocol, endpoint_vendor, endpoint_model_key, endpoint_auth
      FROM model_endpoints e
      JOIN access_paths a ON a.id = e.access_path_id
      JOIN models m ON m.id = e.model_id
     WHERE e.id = NEW.endpoint_id;

    IF endpoint_protocol IS NULL THEN
        RAISE EXCEPTION 'bot %: endpoint_id % does not exist', NEW.slug, NEW.endpoint_id
        USING ERRCODE = 'foreign_key_violation';
    END IF;

    -- Chat also runs Messages routes reached with a key or none (TASK-3175).
    IF NEW.harness = 'chat' AND NOT (
           endpoint_protocol = 'chat-completions'
           OR (endpoint_protocol = 'anthropic-messages'
               AND endpoint_auth IN ('api-key', 'none', 'configured'))) THEN
        RAISE EXCEPTION 'bot %: chat harness requires a chat-completions or key-reached Messages endpoint, got %',
            NEW.slug, endpoint_protocol USING ERRCODE = 'check_violation';
    ELSIF NEW.harness = 'codex' AND endpoint_protocol <> 'responses' THEN
        RAISE EXCEPTION 'bot %: codex harness requires responses endpoint, got %',
            NEW.slug, endpoint_protocol USING ERRCODE = 'check_violation';
    ELSIF NEW.harness = 'claude-code'
          AND (endpoint_protocol <> 'anthropic-messages' OR endpoint_vendor <> 'anthropic') THEN
        RAISE EXCEPTION 'bot %: claude-code requires an Anthropic Messages endpoint',
            NEW.slug USING ERRCODE = 'check_violation';
    ELSIF NEW.harness = 'claude-proxy'
          AND (endpoint_vendor = 'anthropic'
               OR endpoint_protocol NOT IN ('anthropic-messages', 'responses', 'chat-completions')) THEN
        RAISE EXCEPTION 'bot %: claude-proxy requires a non-Anthropic proxy endpoint',
            NEW.slug USING ERRCODE = 'check_violation';
    ELSIF NEW.harness NOT IN ('chat', 'codex', 'claude-code', 'claude-proxy') THEN
        RAISE EXCEPTION 'bot %: unknown harness %', NEW.slug, NEW.harness
        USING ERRCODE = 'check_violation';
    END IF;

    -- The normalized pair is canonical. These two columns are derived mirrors
    -- retained for existing bot/runtime interfaces, never independent inputs.
    NEW.default_model := endpoint_model_key;
    NEW.agent_backend := CASE NEW.harness
        WHEN 'chat' THEN NULL
        WHEN 'claude-proxy' THEN 'claude-code'
        ELSE NEW.harness
    END;
    RETURN NEW;
END;
$$ LANGUAGE plpgsql
"""


def _constraints(conn, table: str) -> dict[str, str]:
    return dict(conn.execute(text("""
        SELECT conname, pg_get_constraintdef(oid) FROM pg_constraint WHERE conrelid = to_regclass(:table)
    """), {"table": table}).all())


def refuse_removed_harness(conn) -> None:
    """Stop for bots on openclaw (retired in TASK-1439): there is no endpoint to move them to."""
    slugs = conn.execute(text("""
        SELECT slug FROM bot_profiles
        WHERE lower(harness) = 'openclaw' OR lower(agent_backend) = 'openclaw' ORDER BY slug
    """)).scalars().all()
    if slugs:
        raise RuntimeError(
            f"bot_profiles rows still use the removed 'openclaw' harness: {', '.join(slugs)}. "
            "Move them to another harness or delete them first."
        )


def guard_works(conn) -> bool:
    """Whether the endpoint trigger is enabled and fires as created below, not just present."""
    return conn.execute(text("""
        SELECT 1 FROM pg_trigger
        WHERE tgrelid = 'bot_profiles'::regclass AND tgname = 'bot_profiles_model_endpoint_check'
          AND tgfoid = to_regprocedure('bot_profiles_check_model_endpoint()') AND tgenabled IN ('O', 'A')
          AND tgtype = 23 AND tgattr = '' AND tgqual IS NULL  -- 23: before insert or update, each row
    """)).first() is not None


def link_bots(conn) -> None:
    """Hold every bot to a known harness and a real endpoint.

    Installs from before these rules (or with the first releases' looser ones)
    have their bots repaired first, with the triggers off: the endpoint trigger
    would clear the model name the repair goes by. A bot that cannot be repaired
    stops the upgrade before anything is dropped.
    """
    from llm_bawt.memory.model_catalog_migration import repair_bot_assignments

    refuse_removed_harness(conn)
    if (_constraints(conn, "bot_profiles").get("bot_profiles_endpoint_fk") != ENDPOINT_KEY
            or column_flags(conn, "bot_profiles")["harness"] != (True, HARNESS_DEFAULT)):
        for trigger in ("bot_profiles_model_backend_check", "bot_profiles_model_endpoint_check"):
            conn.execute(text(f"DROP TRIGGER IF EXISTS {trigger} ON bot_profiles"))
        for name in ("bot_profiles_default_model_fk", "bot_profiles_harness_check", "bot_profiles_endpoint_fk"):
            conn.execute(text(f"ALTER TABLE bot_profiles DROP CONSTRAINT IF EXISTS {name}"))
        repair_bot_assignments(conn)
        # Bots with no model at all need no repair, only a harness.
        conn.execute(text("""
            UPDATE bot_profiles SET harness = CASE WHEN agent_backend IN ('codex', 'claude-code')
                                                   THEN agent_backend ELSE 'chat' END
            WHERE harness IS NULL
        """))
        conn.execute(text(f"""
            ALTER TABLE bot_profiles
                ALTER COLUMN harness SET DEFAULT 'chat',
                ALTER COLUMN harness SET NOT NULL,
                ADD CONSTRAINT bot_profiles_endpoint_fk {ENDPOINT_KEY}
        """))
    ensure_check_constraint(conn, "bot_profiles", "bot_profiles_harness_check", HARNESS_RULE)
    conn.execute(text(ENDPOINT_GUARD))
    if not guard_works(conn):
        conn.execute(text("DROP TRIGGER IF EXISTS bot_profiles_model_endpoint_check ON bot_profiles"))
        conn.execute(text("""
            CREATE TRIGGER bot_profiles_model_endpoint_check BEFORE INSERT OR UPDATE ON bot_profiles
            FOR EACH ROW EXECUTE FUNCTION bot_profiles_check_model_endpoint()
        """))


def drop_flat_catalog(conn) -> None:
    """Remove the single-table catalog of the first releases, if it is still there."""
    conn.execute(text("DROP FUNCTION IF EXISTS bot_profiles_check_model_backend()"))
    conn.execute(text("DROP VIEW IF EXISTS model_definitions_compat"))
    conn.execute(text("DROP TABLE IF EXISTS model_definitions CASCADE"))
    if "legacy_type" in column_flags(conn, "model_endpoints"):
        conn.execute(text("ALTER TABLE model_endpoints DROP COLUMN legacy_type"))


def create_catalog(conn) -> None:
    """Bring the catalog to this revision, looking at the current schema only."""
    search_path = conn.execute(text("SELECT current_setting('search_path')")).scalar_one()
    conn.execute(text("SELECT set_config('search_path', quote_ident(current_schema()), true)"))
    ensure_relations(conn, TABLES)
    for table, columns in ADDED_COLUMNS.items():
        ensure_columns(conn, table, {name: (kind, None) for name, kind in columns.items()})
    present = _constraints(conn, "models")
    for name, rule in MODEL_CHECKS.items():
        if name not in present:
            conn.execute(text(f"ALTER TABLE models ADD CONSTRAINT {name} CHECK ({rule})"))
    ensure_relations(conn, INDEXES)
    link_bots(conn)
    drop_flat_catalog(conn)
    conn.execute(text("SELECT set_config('search_path', :path, true)"), {"path": search_path})


def upgrade() -> None:
    if context.is_offline_mode():
        raise RuntimeError("0028_model_catalog inspects the live catalog; run it online, not with --sql")
    create_catalog(op.get_bind())


def downgrade() -> None:
    # The previous release runs on this schema unchanged. Preserve all rows.
    pass
