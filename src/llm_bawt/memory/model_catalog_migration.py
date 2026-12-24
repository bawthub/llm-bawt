"""Rows the model catalog needs: standard access paths, and bots on a real endpoint.

The normalized catalog (``models`` -> ``model_endpoints`` -> ``access_paths``)
is the only model authority. Migration 0028 owns its tables and the rules that
tie bots to it. This module only writes rows, and only when some are missing:

* add the standard access paths a release ships;
* preserve every valid bot endpoint assignment exactly as stored; and
* deterministically repair only invalid bot assignments from the catalog.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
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


def _valid_assignment(bot, endpoint) -> bool:
    if bot["default_model"] is None and endpoint is None:
        return True  # a modelless outside-agent identity (TASK-3185)
    return (
        endpoint is not None
        and _compatible((bot["harness"] or "").strip().lower(), endpoint["vendor"],
                        endpoint["protocol"], endpoint.get("auth"))
        and bot["default_model"] == endpoint["key"]
    )


def repair_bot_assignments(conn) -> list[str]:
    """Put each bot without a usable endpoint on one for its model; return their slugs.

    Migration 0028 also runs this, before it adds the rules to an old install.
    """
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
    return repaired


def _catalog_ready(conn) -> bool:
    """Whether every row :func:`ensure_model_catalog` would write is already there."""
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
        SELECT b.harness, b.default_model, m.key, a.vendor, a.protocol,
               a.auth_mechanism AS auth
          FROM bot_profiles b
          LEFT JOIN model_endpoints e ON e.id=b.endpoint_id
          LEFT JOIN models m ON m.id=e.model_id
          LEFT JOIN access_paths a ON a.id=e.access_path_id
    """)).mappings()
    return all(_valid_assignment(row, row if row["key"] is not None else None) for row in rows)


def _catalog_result(conn, repaired_bots: list[str]) -> dict[str, Any]:
    return {
        "models": conn.execute(text("SELECT COUNT(*) FROM models")).scalar_one(),
        "endpoints": conn.execute(text("SELECT COUNT(*) FROM model_endpoints")).scalar_one(),
        "access_paths": conn.execute(text("SELECT COUNT(*) FROM access_paths")).scalar_one(),
        "repaired_bots": repaired_bots,
    }


_CATALOG_LOCK = "SELECT pg_advisory_xact_lock(hashtext('normalized-model-catalog'))"


def ensure_model_catalog(engine: Engine) -> dict[str, Any]:
    """Seed and repair the catalog rows only if it needs it (startup, every save).

    A catalog that is already current is only read, so no exclusive lock queues
    behind, or deadlocks with, the turns using it.
    """
    with engine.connect() as conn:
        if _catalog_ready(conn):
            return {**_catalog_result(conn, []), "startup_path": "read-only"}

    # Release the first transaction's read locks before waiting for another
    # starter. With the lock held, recheck in case it did the same work.
    with engine.begin() as conn:
        conn.execute(text(_CATALOG_LOCK))
        if _catalog_ready(conn):
            return {**_catalog_result(conn, []), "startup_path": "read-only-after-lock"}
        logger.info("Normalized model catalog is missing rows or needs a bot repair")
        _seed_access_paths(conn)
        return {**_catalog_result(conn, repair_bot_assignments(conn)), "startup_path": "repair"}
