"""Agent context policy, health projection, and manual-reset contracts."""

from __future__ import annotations

import json
import uuid

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.agent_context import AgentContextStore
from llm_bawt.memory.postgresql import MESSAGES_PARENT, PARENT_TABLES, partition_name
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


@pytest.fixture
def context_store():
    config = require_test_db_config()  # Validated before the store acquires its engine.
    store = AgentContextStore(config)
    assert store.engine is not None
    bot = f"testcontext{uuid.uuid4().hex[:12]}"
    user = f"user-{uuid.uuid4().hex}"
    table = partition_name(MESSAGES_PARENT, bot)
    from llm_bawt.memory.postgresql import ensure_bot_partitions
    from llm_bawt.runtime_settings import BotProfileStore

    profiles = BotProfileStore(config)
    assert profiles.engine is store.engine
    profiles.upsert({"slug": bot, "name": "Disposable context target"})
    with store.engine.begin() as conn:
        ensure_bot_partitions(conn, bot)
    try:
        yield store, bot, user, table
    finally:
        with store.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM turn_logs WHERE bot_id=:bot"), {"bot": bot})
            # All three children belong to this UUID-scoped bot in the verified test DB.
            for parent in PARENT_TABLES:
                conn.execute(sa_text(f"DROP TABLE IF EXISTS {partition_name(parent, bot)}"))
            conn.execute(sa_text("DELETE FROM sessions WHERE bot_id=:bot"), {"bot": bot})
            conn.execute(sa_text("DELETE FROM bot_profiles WHERE slug=:bot"), {"bot": bot})


def test_health_prefers_native_resident_usage_and_scopes_active_thread(context_store):
    store, bot, user, table = context_store
    session_id = str(uuid.uuid4())
    message_id = str(uuid.uuid4())
    usage = {
        "input_tokens": 999999,
        "cache_read_tokens": 999999,
        "resident_tokens": 90,
        "resident_source": "claude_sdk_context",
        "context_window": 100,
    }
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO sessions (id, bot_id, user_id, status, started_at)
            VALUES (:id, :bot, :user, 'active', now())
        """), {"id": session_id, "bot": bot, "user": user})
        conn.execute(sa_text(f"""
            INSERT INTO {table} (bot_id, id, role, content, timestamp, session_id)
            VALUES (:bot, :id, 'user', 'x', 1, :session)
        """), {"bot": bot, "id": message_id, "session": session_id})
        conn.execute(sa_text("""
            INSERT INTO turn_logs (
                id, created_at, path, stream, bot_id, user_id, status,
                user_prompt, response_text, trigger_message_id,
                token_usage_json, ended_at
            ) VALUES (
                :id, now(), '/test', false, :bot, :user, 'ok',
                'x', 'y', :message, :usage, now()
            )
        """), {
            "id": f"turn-{uuid.uuid4().hex}", "bot": bot, "user": user,
            "message": message_id, "usage": json.dumps(usage),
        })

    health = store.health(
        bot_id=bot,
        user_id=user,
        backend="claude-code",
        configured_ceiling=372000,
        warning_ratio=0.75,
        critical_ratio=0.90,
    )
    assert health["resident_prompt_tokens"] == 90
    assert health["resident_source"] == "claude_sdk_context"
    assert health["effective_ceiling_tokens"] == 100
    assert health["ceiling_disagreement"] is True
    assert health["state"] == "critical"


def test_health_fallback_ignores_cumulative_cached_token_accounting(context_store):
    store, bot, user, table = context_store
    session_id = str(uuid.uuid4())
    message_id = str(uuid.uuid4())
    usage = {
        "input_tokens": 623465,
        "cache_read_tokens": 18359296,
        "cache_creation_tokens": 999999,
        "context_window": 372000,
    }
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO sessions (id, bot_id, user_id, status, started_at)
            VALUES (:id, :bot, :user, 'active', now())
        """), {"id": session_id, "bot": bot, "user": user})
        conn.execute(sa_text(f"""
            INSERT INTO {table} (bot_id, id, role, content, timestamp, session_id)
            VALUES (:bot, :id, 'user', 'x', 1, :session)
        """), {"bot": bot, "id": message_id, "session": session_id})
        conn.execute(sa_text("""
            INSERT INTO turn_logs (
                id, created_at, path, stream, bot_id, user_id, status,
                user_prompt, response_text, trigger_message_id,
                token_usage_json, ended_at
            ) VALUES (
                :id, now(), '/test', false, :bot, :user, 'ok',
                'x', 'y', :message, :usage, now()
            )
        """), {
            "id": f"turn-{uuid.uuid4().hex}", "bot": bot, "user": user,
            "message": message_id, "usage": json.dumps(usage),
        })

    health = store.health(
        bot_id=bot,
        user_id=user,
        backend="codex",
        configured_ceiling=372000,
    )

    assert health["resident_prompt_tokens"] is None
    assert health["resident_source"] is None
    assert health["state"] == "unknown"
    assert health["usage_turn_id"] is not None


@pytest.mark.parametrize("provenance", [
    {"usage_status": "estimated"},
    {"usage_status": "reset"},
    {"resident_source": "session_seed_char_estimate"},
    {"resident_source": "session_seed_and_skills_estimate"},
    {"resident_source": "session_skills_estimate"},
    {"resident_source": "clean_session_reset"},
])
@pytest.mark.parametrize("native_count", [0, 200_000])
def test_health_keeps_reset_estimates_unknown_until_provider_usage(context_store, provenance, native_count):
    store, bot, user, _table = context_store
    session_id = str(uuid.uuid4())
    snapshot = {
        "turn_id": f"turn-{uuid.uuid4().hex}",
        "created_at": "2026-11-08T19:00:00+00:00",
        "ended_at": "2026-11-08T19:00:01+00:00",
        "usage": {
            "resident_tokens": native_count, "input_tokens": 200_000,
            "context_window": 250_000, **provenance,
        },
    }
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO sessions (id, bot_id, user_id, status, started_at, session_metadata)
            VALUES (:id, :bot, :user, 'active', now(), CAST(:metadata AS jsonb))
        """), {"id": session_id, "bot": bot, "user": user,
               "metadata": json.dumps({"context_stats": snapshot})})

    health = store.health(bot_id=bot, user_id=user, backend="claude-code", configured_ceiling=250_000)
    assert health["state"] == "unknown"
    assert health["resident_prompt_tokens"] is None
    assert health["usage_ratio"] is None
    assert health["remaining_tokens"] is None
    assert health["usage_status"] in ("estimated", "reset")
    assert health["resident_source"] == provenance.get("resident_source", "estimate")

    # Replacing the reset ack with a real final-iteration observation restores
    # a measured gauge. The estimated input count must not survive or be added.
    snapshot["usage"] = {
        "resident_tokens": 175_045, "input_tokens": 837,
        "context_window": 250_000, "usage_status": "final",
        "resident_source": "final_iteration_total_input",
    }
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE sessions SET session_metadata=CAST(:metadata AS jsonb) WHERE id=:id
        """), {"id": session_id, "metadata": json.dumps({"context_stats": snapshot})})
    measured = store.health(bot_id=bot, user_id=user, backend="claude-code", configured_ceiling=250_000)
    assert measured["resident_prompt_tokens"] == 175_045
    assert measured["resident_source"] == "final_iteration_total_input"
    assert measured["usage_status"] == "final"
    assert measured["state"] == "healthy"
