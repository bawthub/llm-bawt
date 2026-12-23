"""Normalized model catalog bootstrap, repair, and legacy-table removal.

The normalized catalog (``models`` -> ``model_endpoints`` -> ``access_paths``)
is the only model authority.  This migration is intentionally idempotent:

* create the normalized schema and standard access paths on a fresh install;
* preserve every valid bot endpoint assignment exactly as stored;
* deterministically repair only invalid/unresolved bot assignments from the
  normalized tables;
* install the canonical bot endpoint trigger; and
* remove the obsolete flat model table/view and endpoint ``legacy_type`` shim.

No normalized row is ever reconstructed from the removed flat catalog.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from dataclasses import asdict, dataclass
from typing import Any

from sqlalchemy import Engine, text

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class AccessPathSeed:
    key: str
    vendor: str
    protocol: str
    base_url: str | None
    auth_mechanism: str
    engine_kind: str | None = None


STANDARD_ACCESS_PATHS = (
    AccessPathSeed("openai-api", "openai", "chat-completions", "https://api.openai.com/v1", "api-key"),
    AccessPathSeed("openai-responses", "openai", "responses", "https://api.openai.com/v1", "api-key"),
    AccessPathSeed("openai-oauth", "openai", "responses", "https://chatgpt.com/backend-api/codex", "oauth"),
    AccessPathSeed("openai-chatgpt-app", "openai", "responses", "https://api.openai.com/v1", "oauth"),
    AccessPathSeed("anthropic-api", "anthropic", "anthropic-messages", "https://api.anthropic.com", "api-key"),
    AccessPathSeed("anthropic-oauth", "anthropic", "anthropic-messages", "https://api.anthropic.com", "oauth"),
    AccessPathSeed("xai-chat", "xai", "chat-completions", "https://api.x.ai/v1", "api-key"),
    AccessPathSeed("xai-responses", "xai", "responses", "https://api.x.ai/v1", "api-key"),
    AccessPathSeed("zai-anthropic", "zai", "anthropic-messages", "https://api.z.ai/api/anthropic", "api-key"),
    AccessPathSeed("moonshot-anthropic", "moonshot", "anthropic-messages", "https://api.moonshot.ai/anthropic", "api-key"),
    AccessPathSeed("kimi-coding-chat", "kimi", "chat-completions", "https://api.kimi.com/coding/v1", "api-key"),
    # OpenRouter's Anthropic-compatible surface (proxy prefix "openrouter",
    # chosen by vendor). Same key as the hand-created echo row, so the
    # ON CONFLICT seed never adds a second identical path there.
    AccessPathSeed("openrouter-anthropic", "openrouter", "anthropic-messages", "https://openrouter.ai/api", "api-key"),
    # OpenRouter's OpenAI-compatible surface, so chat-harness bots can use
    # OpenRouter models (TASK-1764). Same key, owned by the openrouter adapter.
    AccessPathSeed("openrouter-chat", "openrouter", "chat-completions", "https://openrouter.ai/api/v1", "api-key"),
    AccessPathSeed("local-llamacpp", "local", "chat-completions", None, "none", "llama-cpp"),
    AccessPathSeed("local-vllm", "local", "chat-completions", None, "none", "vllm"),
    AccessPathSeed("ollama", "local", "chat-completions", None, "none", "ollama"),
    # TASK-3052: Ollama's native Anthropic surface, so agent (claude-code)
    # bots can run Ollama models through the proxy's LocalAdapter. Owned by
    # the Ollama connection, so it is ready only once Ollama is connected;
    # connecting writes its base_url (the server root).
    AccessPathSeed("ollama-anthropic", "local", "anthropic-messages", None, "configured"),
    # TASK-3847: a running llama.cpp server. Its Anthropic surface serves chat
    # bots, agents and background jobs; connecting writes its base_url.
    AccessPathSeed("llama-server", "local", "anthropic-messages", None, "configured"),
    AccessPathSeed("openai-compatible", "custom", "chat-completions", None, "configured"),
)


_CREATE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS models (
    id BIGSERIAL PRIMARY KEY,
    key VARCHAR(128) NOT NULL UNIQUE,
    vendor VARCHAR(64) NOT NULL,
    display_name VARCHAR(256) NOT NULL,
    description TEXT,
    default_context_window INTEGER NOT NULL,
    default_tool_support VARCHAR(64),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT models_context_window_positive CHECK (default_context_window > 0)
);

CREATE TABLE IF NOT EXISTS access_paths (
    id BIGSERIAL PRIMARY KEY,
    key VARCHAR(128) NOT NULL UNIQUE,
    vendor VARCHAR(64) NOT NULL,
    protocol VARCHAR(32) NOT NULL,
    base_url TEXT,
    auth_mechanism VARCHAR(64) NOT NULL,
    engine_kind VARCHAR(64),
    system_prompt_overrides JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT access_paths_protocol_check
        CHECK (protocol IN ('chat-completions', 'responses', 'anthropic-messages'))
);

CREATE TABLE IF NOT EXISTS model_endpoints (
    id BIGSERIAL PRIMARY KEY,
    model_id BIGINT NOT NULL REFERENCES models(id) ON DELETE CASCADE,
    access_path_id BIGINT NOT NULL REFERENCES access_paths(id) ON DELETE RESTRICT,
    upstream_model_id VARCHAR(512),
    serving_config JSONB NOT NULL DEFAULT '{}'::jsonb,
    context_window_override INTEGER,
    tool_support_override VARCHAR(64),
    pricing JSONB,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    CONSTRAINT model_endpoints_model_access_key UNIQUE (model_id, access_path_id)
);

CREATE INDEX IF NOT EXISTS idx_model_endpoints_model_id ON model_endpoints(model_id);
CREATE INDEX IF NOT EXISTS idx_model_endpoints_access_path_id ON model_endpoints(access_path_id);

ALTER TABLE access_paths
    ADD COLUMN IF NOT EXISTS system_prompt_overrides JSONB NOT NULL DEFAULT '{}'::jsonb;
UPDATE access_paths SET system_prompt_overrides = '{}'::jsonb
 WHERE system_prompt_overrides IS NULL;
ALTER TABLE access_paths
    ALTER COLUMN system_prompt_overrides SET DEFAULT '{}'::jsonb,
    ALTER COLUMN system_prompt_overrides SET NOT NULL;

-- Per-model Claude Code auto-compact window; NULL = global agent_compact_threshold.
ALTER TABLE models ADD COLUMN IF NOT EXISTS compact_threshold INTEGER;
ALTER TABLE models DROP CONSTRAINT IF EXISTS models_compact_threshold_positive;
ALTER TABLE models ADD CONSTRAINT models_compact_threshold_positive
    CHECK (compact_threshold IS NULL OR compact_threshold > 0);

-- Per-model long-context pricing tier boundary (input tokens). NULL = the
-- 200,000 default; 0 = no warning. Display-only: independent of context
-- window and compaction.
ALTER TABLE models ADD COLUMN IF NOT EXISTS pricing_threshold INTEGER;
ALTER TABLE models DROP CONSTRAINT IF EXISTS models_pricing_threshold_nonnegative;
ALTER TABLE models ADD CONSTRAINT models_pricing_threshold_nonnegative
    CHECK (pricing_threshold IS NULL OR pricing_threshold >= 0);
"""


_BOT_TRIGGER_SQL = """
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
$$ LANGUAGE plpgsql;

DROP TRIGGER IF EXISTS bot_profiles_model_backend_check ON bot_profiles;
DROP TRIGGER IF EXISTS bot_profiles_model_endpoint_check ON bot_profiles;
CREATE TRIGGER bot_profiles_model_endpoint_check
BEFORE INSERT OR UPDATE ON bot_profiles
FOR EACH ROW EXECUTE FUNCTION bot_profiles_check_model_endpoint();

DROP FUNCTION IF EXISTS bot_profiles_check_model_backend();
"""


_BOT_CONSTRAINT_SQL = """
ALTER TABLE bot_profiles
    ALTER COLUMN harness SET DEFAULT 'chat',
    ALTER COLUMN harness SET NOT NULL,
    ADD CONSTRAINT bot_profiles_harness_check
        CHECK (harness IN ('chat','claude-code','codex','claude-proxy')),
    ADD CONSTRAINT bot_profiles_endpoint_fk
        FOREIGN KEY (endpoint_id) REFERENCES model_endpoints(id)
        ON UPDATE CASCADE ON DELETE RESTRICT DEFERRABLE INITIALLY DEFERRED;
CREATE INDEX IF NOT EXISTS idx_bot_profiles_endpoint_id ON bot_profiles(endpoint_id);
"""
_RETIRE_LEGACY_SQL = """
DROP VIEW IF EXISTS model_definitions_compat;
DROP TABLE IF EXISTS model_definitions CASCADE;
ALTER TABLE model_endpoints DROP COLUMN IF EXISTS legacy_type;
"""
_BOT_TRIGGER_BODY = _BOT_TRIGGER_SQL.split("AS $$", 1)[1].split("$$ LANGUAGE", 1)[0]
_CATALOG_VERSION = "llm-bawt model catalog " + hashlib.sha256(json.dumps([
    _CREATE_SCHEMA_SQL, _BOT_TRIGGER_SQL, _BOT_CONSTRAINT_SQL, _RETIRE_LEGACY_SQL,
    [asdict(seed) for seed in STANDARD_ACCESS_PATHS],
], sort_keys=True).encode()).hexdigest()
# Adopt only the exact already-deployed baseline without forcing a write on
# upgrade. Never advance this value when changing the bootstrap DDL or seeds.
_UNSTAMPED_BASELINE_VERSION = "llm-bawt model catalog 6ed183b73e9c1f15e3c88b38657270c3a74f39ab7328d91ad4a607caf3696be0"


#: Auth on which a chat bot may run a Messages route (ProtocolCompatibility.BACKGROUND_AUTH).
_CHAT_MESSAGES_AUTH = frozenset({"api-key", "none", "configured"})


def _compatible(harness: str, vendor: str, protocol: str, auth: str | None = None) -> bool:
    if harness == "chat":
        return protocol == "chat-completions" or (
            protocol == "anthropic-messages" and auth in _CHAT_MESSAGES_AUTH
        )
    if harness == "codex":
        return protocol == "responses"
    if harness == "claude-code":
        return vendor == "anthropic" and protocol == "anthropic-messages"
    if harness == "claude-proxy":
        return vendor != "anthropic" and protocol in {
            "anthropic-messages",
            "responses",
            "chat-completions",
        }
    return False


def _derive_harness(agent_backend: str | None, vendor: str, protocol: str) -> str:
    backend = (agent_backend or "").strip().lower()
    if backend == "codex":
        return "codex"
    if backend == "claude-code":
        if vendor == "anthropic" and protocol == "anthropic-messages":
            return "claude-code"
        return "claude-proxy"
    return "chat"


def _endpoint_preference(agent_backend: str | None, vendor: str, protocol: str) -> int:
    backend = (agent_backend or "").strip().lower()
    if backend == "codex":
        return 0 if protocol == "responses" else 10
    if backend == "claude-code":
        if vendor == "anthropic" and protocol == "anthropic-messages":
            return 0
        if vendor != "anthropic" and protocol in {
            "anthropic-messages",
            "responses",
            "chat-completions",
        }:
            return 1
        return 10
    return 0 if protocol == "chat-completions" else 10


def _seed_access_paths(conn) -> None:
    sql = text("""
        INSERT INTO access_paths
            (key, vendor, protocol, base_url, auth_mechanism, engine_kind)
        VALUES (:key, :vendor, :protocol, :base_url, :auth_mechanism, :engine_kind)
        ON CONFLICT (key) DO NOTHING
    """)
    for path in STANDARD_ACCESS_PATHS:
        conn.execute(
            sql,
            {
                "key": path.key,
                "vendor": path.vendor,
                "protocol": path.protocol,
                "base_url": path.base_url,
                "auth_mechanism": path.auth_mechanism,
                "engine_kind": path.engine_kind,
            },
        )
    # TASK-3052: a tenant that connected Ollama before ollama-anthropic existed
    # has the server URL only on the chat-completions path. Copy its root (the
    # native /v1/messages surface lives there, not under /v1) so agent turns
    # don't fall back to the bridge's own localhost.
    conn.execute(text("""
        UPDATE access_paths a
        SET base_url = regexp_replace(o.base_url, '/v1/?$', '')
        FROM access_paths o
        WHERE a.key = 'ollama-anthropic' AND a.base_url IS NULL
          AND o.key = 'ollama' AND o.base_url IS NOT NULL AND o.base_url <> ''
    """))


#: Harness retired with its bridge (TASK-1439). Its rows have no endpoint to
#: repair onto, so the migration refuses rather than guessing a new harness.
_REMOVED_HARNESS = "openclaw"


def _refuse_removed_harness(conn) -> None:
    slugs = conn.execute(
        text("""
            SELECT slug FROM bot_profiles
             WHERE lower(coalesce(harness, '')) = :removed
                OR lower(coalesce(agent_backend, '')) = :removed
             ORDER BY slug
        """),
        {"removed": _REMOVED_HARNESS},
    ).scalars().all()
    if slugs:
        raise RuntimeError(
            f"bot_profiles rows still use the removed {_REMOVED_HARNESS!r} harness: "
            f"{', '.join(slugs)}. Move them to another harness or delete them first."
        )


def _valid_assignment(bot, endpoint) -> bool:
    if bot["default_model"] is None and endpoint is None:
        return True  # a modelless outside-agent identity (TASK-3185)
    return (
        endpoint is not None
        and _compatible((bot["harness"] or "").strip().lower(), endpoint["vendor"],
                        endpoint["protocol"], endpoint.get("auth"))
        and bot["default_model"] == endpoint["key"]
    )


def _repair_bot_assignments(conn) -> list[str]:
    table_exists = conn.execute(
        text("""
            SELECT 1 FROM information_schema.tables
             WHERE table_schema = 'public' AND table_name = 'bot_profiles'
        """)
    ).fetchone()
    if not table_exists:
        return []

    conn.execute(text("ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS harness VARCHAR(32)"))
    conn.execute(text("ALTER TABLE bot_profiles ADD COLUMN IF NOT EXISTS endpoint_id BIGINT"))
    _refuse_removed_harness(conn)
    conn.execute(text("ALTER TABLE bot_profiles DROP CONSTRAINT IF EXISTS bot_profiles_default_model_fk"))
    conn.execute(text("ALTER TABLE bot_profiles DROP CONSTRAINT IF EXISTS bot_profiles_harness_check"))
    conn.execute(text("ALTER TABLE bot_profiles DROP CONSTRAINT IF EXISTS bot_profiles_endpoint_fk"))
    conn.execute(text("DROP TRIGGER IF EXISTS bot_profiles_model_backend_check ON bot_profiles"))
    conn.execute(text("DROP TRIGGER IF EXISTS bot_profiles_model_endpoint_check ON bot_profiles"))

    endpoint_rows = conn.execute(text("""
        SELECT e.id, m.key, a.vendor, a.protocol, a.auth_mechanism AS auth
          FROM model_endpoints e
          JOIN models m ON m.id = e.model_id
          JOIN access_paths a ON a.id = e.access_path_id
         ORDER BY m.key, e.id
    """)).mappings().all()
    endpoints_by_id = {int(row["id"]): row for row in endpoint_rows}
    endpoints_by_model: dict[str, list[Any]] = {}
    for row in endpoint_rows:
        endpoints_by_model.setdefault(row["key"], []).append(row)

    repaired: list[str] = []
    bots = conn.execute(text("""
        SELECT slug, agent_backend, default_model, harness, endpoint_id
          FROM bot_profiles ORDER BY slug FOR UPDATE
    """)).mappings().all()
    for bot in bots:
        slug = str(bot["slug"])
        backend = (bot["agent_backend"] or "").strip().lower()
        endpoint = endpoints_by_id.get(int(bot["endpoint_id"])) if bot["endpoint_id"] is not None else None

        if _valid_assignment(bot, endpoint):
            continue

        candidates = endpoints_by_model.get(str(bot["default_model"] or ""), [])
        if not candidates:
            raise RuntimeError(
                f"bot {slug}: model {bot['default_model']!r} has no normalized endpoint"
            )
        # Rank only candidates the derived harness can actually use, so an
        # equally ranked subscription route can't shadow a key-reached one.
        usable = [
            row for row in candidates
            if _compatible(_derive_harness(backend or None, row["vendor"], row["protocol"]),
                           row["vendor"], row["protocol"], row.get("auth"))
        ]
        if not usable:
            raise RuntimeError(
                f"bot {slug}: no endpoint compatible with backend={backend or 'chat'}"
            )
        endpoint = min(
            usable,
            key=lambda row: (
                _endpoint_preference(backend or None, row["vendor"], row["protocol"]),
                int(row["id"]),
            ),
        )
        repaired_harness = _derive_harness(
            backend or None,
            endpoint["vendor"],
            endpoint["protocol"],
        )
        conn.execute(
            text("""
                UPDATE bot_profiles
                   SET harness = :harness, endpoint_id = :endpoint_id,
                       default_model = :model_key,
                       agent_backend = CASE :harness
                           WHEN 'chat' THEN NULL
                           WHEN 'claude-proxy' THEN 'claude-code'
                           ELSE :harness
                       END
                 WHERE slug = :slug
            """),
            {
                "slug": slug,
                "harness": repaired_harness,
                "endpoint_id": int(endpoint["id"]),
                "model_key": endpoint["key"],
            },
        )
        repaired.append(slug)

    conn.execute(text(_BOT_CONSTRAINT_SQL))
    conn.execute(text(_BOT_TRIGGER_SQL))

    invalid = conn.execute(text("""
        SELECT b.slug
          FROM bot_profiles b
          LEFT JOIN model_endpoints e ON e.id = b.endpoint_id
          LEFT JOIN access_paths a ON a.id = e.access_path_id
         WHERE (b.endpoint_id IS NULL AND b.default_model IS NOT NULL)
            OR (b.endpoint_id IS NOT NULL AND b.harness = 'chat'
                AND a.protocol IS DISTINCT FROM 'chat-completions'
                AND NOT (a.protocol = 'anthropic-messages'
                         AND a.auth_mechanism IN ('api-key', 'none', 'configured')))
            OR (b.endpoint_id IS NOT NULL AND b.harness = 'codex' AND a.protocol IS DISTINCT FROM 'responses')
            OR (b.endpoint_id IS NOT NULL AND b.harness = 'claude-code'
                AND (a.vendor IS DISTINCT FROM 'anthropic'
                     OR a.protocol IS DISTINCT FROM 'anthropic-messages'))
            OR (b.endpoint_id IS NOT NULL AND b.harness = 'claude-proxy'
                AND (a.vendor IS NULL OR a.vendor = 'anthropic'
                     OR a.protocol NOT IN ('anthropic-messages','responses','chat-completions')))
    """)).scalars().all()
    if invalid:
        raise RuntimeError(f"unresolved or incompatible bot endpoint assignments: {', '.join(invalid)}")
    return repaired


_CATALOG_SCHEMA_READY = """
SELECT
    to_regclass('public.model_definitions') IS NULL
    AND to_regclass('public.model_definitions_compat') IS NULL
    AND to_regprocedure('public.bot_profiles_check_model_backend()') IS NULL
    AND NOT EXISTS (
        SELECT FROM (VALUES
            ('models','compact_threshold',false,NULL),
            ('models','pricing_threshold',false,NULL),
            ('access_paths','system_prompt_overrides',true,'''{}''::jsonb'),
            ('bot_profiles','harness',true,'''chat''::character varying'),
            ('bot_profiles','endpoint_id',false,NULL)
        ) AS required(rel,col,not_null,default_expr)
        WHERE NOT EXISTS (
            SELECT FROM pg_attribute a
            LEFT JOIN pg_attrdef d ON d.adrelid=a.attrelid AND d.adnum=a.attnum
            WHERE a.attrelid=to_regclass('public.' || required.rel) AND a.attname=required.col
              AND NOT a.attisdropped AND (NOT required.not_null OR a.attnotnull)
              AND (required.default_expr IS NULL OR pg_get_expr(d.adbin,d.adrelid)=required.default_expr)
        )
    ) AND NOT EXISTS (
        SELECT FROM pg_attribute WHERE attrelid=to_regclass('public.model_endpoints')
          AND attname='legacy_type' AND NOT attisdropped
    ) AND NOT EXISTS (
        SELECT FROM (VALUES
            ('bot_profiles','bot_profiles_harness_check'),
            ('bot_profiles','bot_profiles_endpoint_fk'),
            ('models','models_compact_threshold_positive'),
            ('models','models_pricing_threshold_nonnegative')
        ) AS required(rel,name)
        WHERE NOT EXISTS (
            SELECT FROM pg_constraint c WHERE c.conrelid=to_regclass('public.' || required.rel)
              AND c.conname=required.name AND c.convalidated
        )
    ) AND NOT EXISTS (
        SELECT FROM pg_constraint WHERE conrelid=to_regclass('public.bot_profiles')
          AND conname='bot_profiles_default_model_fk'
    ) AND NOT EXISTS (
        SELECT FROM (VALUES
            ('model_endpoints','idx_model_endpoints_model_id'),
            ('model_endpoints','idx_model_endpoints_access_path_id'),
            ('bot_profiles','idx_bot_profiles_endpoint_id')
        ) AS required(rel,name)
        WHERE NOT EXISTS (
            SELECT FROM pg_index i WHERE i.indrelid=to_regclass('public.' || required.rel)
              AND i.indexrelid=to_regclass('public.' || required.name) AND i.indisvalid AND i.indisready
        )
    ) AND EXISTS (
        SELECT FROM pg_trigger t JOIN pg_proc p ON p.oid=t.tgfoid
        WHERE t.tgrelid=to_regclass('public.bot_profiles')
          AND t.tgname='bot_profiles_model_endpoint_check' AND t.tgenabled IN ('O','A')
          AND t.tgtype=23 AND t.tgattr='' AND t.tgqual IS NULL
          AND p.oid=to_regprocedure('public.bot_profiles_check_model_endpoint()') AND p.prosrc=:body
          AND (obj_description(p.oid,'pg_proc')=:version
               OR (:version=:baseline AND obj_description(p.oid,'pg_proc') IS NULL))
    )
"""


def _catalog_ready(conn) -> bool:
    if not conn.execute(text(_CATALOG_SCHEMA_READY), {
        "body": _BOT_TRIGGER_BODY, "version": _CATALOG_VERSION, "baseline": _UNSTAMPED_BASELINE_VERSION,
    }).scalar_one():
        return False
    keys = set(conn.execute(text("SELECT key FROM access_paths")).scalars())
    if not keys.issuperset(seed.key for seed in STANDARD_ACCESS_PATHS):
        return False
    # The agent path still needs the server URL _seed_access_paths copies over.
    if conn.execute(text("""
        SELECT EXISTS (
            SELECT FROM access_paths a JOIN access_paths o ON o.key = 'ollama'
             WHERE a.key = 'ollama-anthropic' AND a.base_url IS NULL AND o.base_url <> '')
    """)).scalar_one():
        return False
    rows = conn.execute(text("""
        SELECT b.harness, b.agent_backend, b.default_model, m.key, a.vendor, a.protocol,
               a.auth_mechanism AS auth
          FROM bot_profiles b
          LEFT JOIN model_endpoints e ON e.id=b.endpoint_id
          LEFT JOIN models m ON m.id=e.model_id
          LEFT JOIN access_paths a ON a.id=e.access_path_id
    """)).mappings()
    return all(
        _REMOVED_HARNESS not in ((row["harness"] or "").lower(), (row["agent_backend"] or "").lower())
        and _valid_assignment(row, row if row["key"] is not None else None)
        for row in rows
    )


def _catalog_result(conn, repaired_bots: list[str]) -> dict[str, Any]:
    return {
        "models": conn.execute(text("SELECT COUNT(*) FROM models")).scalar_one(),
        "endpoints": conn.execute(text("SELECT COUNT(*) FROM model_endpoints")).scalar_one(),
        "access_paths": conn.execute(text("SELECT COUNT(*) FROM access_paths")).scalar_one(),
        "repaired_bots": repaired_bots,
        "legacy_catalog_removed": True,
    }


_CATALOG_LOCK = "SELECT pg_advisory_xact_lock(hashtext('normalized-model-catalog'))"


def _migrate_catalog(conn) -> dict[str, Any]:
    conn.execute(text(_CREATE_SCHEMA_SQL))
    _seed_access_paths(conn)
    repaired_bots = _repair_bot_assignments(conn)
    # Remove compatibility objects and stamp only after repair and validation.
    # Whatever fails above rolls back along with the stamp.
    conn.execute(text(_RETIRE_LEGACY_SQL))
    if conn.execute(text("SELECT to_regprocedure('public.bot_profiles_check_model_endpoint()') IS NOT NULL")).scalar_one():
        conn.execute(text("COMMENT ON FUNCTION public.bot_profiles_check_model_endpoint() IS :version"),
                     {"version": _CATALOG_VERSION})
    return _catalog_result(conn, repaired_bots)


def ensure_model_catalog(engine: Engine) -> dict[str, Any]:
    """Bootstrap or repair the catalog only if it needs it (startup, every save).

    A catalog that is already current is only read, so no exclusive lock queues
    behind, or deadlocks with, the turns using it.
    """
    with engine.connect() as conn:
        if _catalog_ready(conn):
            return {**_catalog_result(conn, []), "startup_path": "read-only"}

    # Release the first transaction's read locks before waiting for another
    # starter. With the lock held, recheck in case it finished bootstrap.
    with engine.begin() as conn:
        conn.execute(text(_CATALOG_LOCK))
        if _catalog_ready(conn):
            return {**_catalog_result(conn, []), "startup_path": "read-only-after-lock"}
        logger.info("Normalized model catalog requires bootstrap or repair")
        return {**_migrate_catalog(conn), "startup_path": "repair"}


def migrate_model_catalog(engine: Engine, dry_run: bool = False) -> dict[str, Any]:
    """Install/repair the normalized catalog and delete obsolete flat storage."""
    if dry_run:
        with engine.connect() as conn:
            tables = {
                row[0]
                for row in conn.execute(text("""
                    SELECT table_name FROM information_schema.tables
                     WHERE table_schema = 'public'
                       AND table_name IN ('models','model_endpoints','access_paths','bot_profiles')
                """))
            }
        return {"dry_run": True, "tables": sorted(tables)}

    with engine.begin() as conn:
        conn.execute(text(_CATALOG_LOCK))
        return _migrate_catalog(conn)


def main() -> None:
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    parser = argparse.ArgumentParser(description="Install normalized model catalog")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--verbose", "-v", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO)
    engine = get_shared_engine(Config())
    if engine is None:
        raise RuntimeError("Database unavailable")
    print(json.dumps(migrate_model_catalog(engine, dry_run=args.dry_run), indent=2))


if __name__ == "__main__":
    main()
