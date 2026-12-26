"""TASK-3977: revision 0023 owns companion memory, on new and existing installs.

TASK-3999: memories kept before they had an owner go to the person who told them.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from sqlalchemy import text

from llm_bawt.bot_purge_preview import collect_preview
from llm_bawt.memory import companion_memories as memories
from llm_bawt.memory.postgresql import ensure_bot_partitions
from llm_bawt.service.turn_wipe import _wipe_derived
from tests.full_store_fixture import load_previous_release
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import HEAD, make_db  # noqa: F401
from tests.test_alembic_turn_logs_pg import assert_same, owned

pytest.importorskip("alembic")

from llm_bawt.utils import alembic_state

pytestmark = [pytest.mark.integration]

# Hyphenated on purpose: its message rows are stored under "myhelper" (TASK-3805).
BOT = "my-helper"
T0 = datetime(2026, 11, 2, 12, tzinfo=UTC)


@pytest.fixture
def revision():
    return alembic_state._script().get_revision("0023_companion_memory").module


@pytest.fixture
def expected(make_db, revision):  # noqa: F811
    fresh = make_db()
    assert alembic_state.upgrade_on_startup(fresh) == HEAD
    return owned(fresh, revision.TABLES)


@pytest.fixture
def existing(make_db, expected):  # noqa: F811
    """A v0.1.222 install, whose moments and digests don't say whose they are."""
    engine = make_db()
    load_previous_release(engine)
    with engine.begin() as conn:
        ensure_bot_partitions(conn, BOT)
        conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status) VALUES"
                          " ('sa', :b, 'Sam', 'archived'), ('sb', :b, 'kim', 'archived')"), {"b": BOT})
        for mid, seconds, session, kind, who in (
                ("m0", -3600, "sa", "user", "Sam"), ("m1", 0, "sa", None, None),
                ("m2", 100, "sb", "user", "kim"), ("m3", 150, "sb", "bot", "other-bot")):
            conn.execute(text("INSERT INTO messages (bot_id, id, role, content, session_id, timestamp,"
                              " author_entity_type, author_entity_id)"
                              " VALUES ('myhelper', :i, 'user', 'x', :s, :t, :k, :w)"),
                         {"i": mid, "s": session, "t": T0.timestamp() + seconds, "k": kind, "w": who})
        for mid, seconds, sources in (("sams", 10, None), ("kims", 200, ["m2"]), ("mixed", 200, ["m0", "m2"]),
                                      ("mixed-old", 200, ["m1", "m2"])):  # m1 is known only by its session
            told_at = datetime.fromtimestamp(T0.timestamp() + seconds, UTC).replace(tzinfo=None)
            conn.execute(text("INSERT INTO companion_moments (bot_id, id, what, kind, told_at, significance,"
                              " source_message_ids) VALUES (:b, :i, :w, 'joy', :t, 8, CAST(:s AS jsonb))"),
                         {"b": BOT, "i": mid, "w": f"garden {mid}", "t": told_at,
                          "s": json.dumps(sources) if sources else None})
        conn.execute(text("INSERT INTO companion_digests (bot_id, period, period_start, content, source_hash)"
                          " VALUES (:b, 'week', '2026-11-02', 'both people', 'h')"), {"b": BOT})
        conn.execute(text("INSERT INTO companion_moment_cursors (bot_id, through_ts) VALUES (:b, 42)"), {"b": BOT})
    return engine


def _owners(engine) -> dict:
    with engine.connect() as conn:
        return dict(conn.execute(text("SELECT id, user_id FROM companion_moments")).tuples().all())


def _digests(conn) -> list[str]:
    return list(conn.exec_driver_sql("SELECT content FROM companion_person_digests ORDER BY 1").scalars())


def test_old_memories_get_their_person_and_recall_stays_apart(existing, revision, expected):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)
    assert _owners(existing) == {"sams": "sam", "kims": "kim", "mixed": None, "mixed-old": None}
    with existing.begin() as conn:
        assert conn.exec_driver_sql("SELECT through_ts FROM companion_moment_cursors").scalar_one() == 42
        assert conn.exec_driver_sql("SELECT to_regclass('companion_digests')").scalar_one() is None
        conn.execute(text("INSERT INTO companion_person_digests"
                          " (bot_id, user_id, period, period_start, content, source_hash)"
                          " VALUES (:b, 'kim', 'week', '2026-11-02', 'kim only', 'h')"), {"b": BOT})
        assert _digests(conn) == ["kim only"]
        found = {who: [m["id"] for m in memories.search(conn, BOT, who, "garden")] for who in ("Sam", "kim", "guest")}
    assert found == {"Sam": ["sams"], "kim": ["kims"], "guest": []}


def test_current_tables_keep_their_rows(existing, revision, expected):
    """An install an unreleased version ran on: per-person digests under the old name."""
    with existing.begin() as conn:
        conn.exec_driver_sql("DROP TABLE companion_digests")
        conn.exec_driver_sql(revision.TABLES["companion_person_digests"].replace("companion_person_", "companion_"))
        conn.exec_driver_sql("ALTER TABLE companion_moments ADD COLUMN user_id VARCHAR(100)")
        conn.exec_driver_sql("UPDATE companion_moments SET user_id = 'chosen' WHERE id = 'sams'")
        conn.execute(text("INSERT INTO companion_digests (bot_id, user_id, period, period_start, content, source_hash)"
                          " VALUES (:b, 'kim', 'week', '2026-11-02', 'kept', 'h')"), {"b": BOT})
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)
    assert _owners(existing) == {"sams": "chosen", "kims": None, "mixed": None, "mixed-old": None}
    with existing.connect() as conn:
        assert _digests(conn) == ["kept"]


def test_missing_parts_are_added(existing, revision, expected):
    with existing.begin() as conn:
        conn.exec_driver_sql("DROP TABLE companion_moment_cursors, companion_digests")
        conn.exec_driver_sql("DROP INDEX idx_companion_moments_bot_status")
        conn.exec_driver_sql("ALTER TABLE companion_moments DROP COLUMN origin")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    assert_same(owned(existing, revision.TABLES), expected)
    with existing.connect() as conn:
        assert set(conn.exec_driver_sql("SELECT origin FROM companion_moments").scalars()) == {"summary"}


def test_the_previous_release_still_writes_its_digests_after_a_rollback(existing):
    """v0.1.222's own statements, run on the upgraded database."""
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.begin() as conn:
        conn.execute(text("INSERT INTO companion_person_digests"
                          " (bot_id, user_id, period, period_start, content, source_hash)"
                          " VALUES (:b, 'kim', 'week', '2026-11-02', 'kim only', 'h')"), {"b": BOT})
        conn.exec_driver_sql("""
            CREATE TABLE IF NOT EXISTS companion_digests (
                bot_id VARCHAR(64) NOT NULL,
                period VARCHAR(8) NOT NULL,
                period_start DATE NOT NULL,
                content TEXT NOT NULL,
                source_hash VARCHAR(64) NOT NULL,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (bot_id, period, period_start)
            )""")
        for content in ("first", "second"):
            conn.execute(text("""
                INSERT INTO companion_digests (bot_id, period, period_start, content, source_hash)
                VALUES (:b, 'week', '2026-11-02', :c, 'h')
                ON CONFLICT (bot_id, period, period_start)
                DO UPDATE SET content=EXCLUDED.content, source_hash=EXCLUDED.source_hash,
                              updated_at=CURRENT_TIMESTAMP
            """), {"b": BOT, "c": content})
        assert conn.execute(text("SELECT content FROM companion_digests WHERE bot_id=:b"),
                            {"b": BOT}).scalars().all() == ["second"]
        assert _digests(conn) == ["kim only"]

    # Upgraded again, 0023 doesn't rerun, so what the old release wrote must still count as the bot's.
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.connect() as conn:
        rows = {r["key"]: r for r in collect_preview(conn, BOT)["inventory"]}
        assert rows["companion_digests"]["count"] == rows["companion_person_digests"]["count"] == 1


def test_wiping_a_turn_drops_digests_the_previous_release_wrote(existing):
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.begin() as conn:
        conn.exec_driver_sql("CREATE TABLE companion_digests (bot_id VARCHAR(64), period VARCHAR(8),"
                             " period_start DATE, content TEXT)")
        conn.execute(text("INSERT INTO companion_digests VALUES (:b, 'week', '2026-11-02', 'wiped'),"
                          " (:b, 'week', '2026-10-26', 'kept')"), {"b": BOT})
        conn.execute(text("INSERT INTO messages (bot_id, id, role, content, timestamp, summary_metadata)"
                          " VALUES ('myhelper', 'sum', 'summary', 'x', :t, CAST(:m AS jsonb))"),
                     {"t": T0.timestamp(), "m": json.dumps({"message_ids": ["m2"]})})
        assert _wipe_derived(conn, BOT, "myhelper", ["m2"])["digests_deleted"] == 1
        assert conn.exec_driver_sql("SELECT content FROM companion_digests").scalars().all() == ["kept"]


def test_memory_update_revision_brings_old_memories_and_settings_along(existing):
    """TASK-4089: revision 0045."""
    with existing.begin() as conn:
        conn.exec_driver_sql("UPDATE companion_moments SET status = 'resolved', follow_up_after = '2026-11-20',"
                             " last_mentioned_at = '2026-11-10' WHERE id = 'sams'")
        conn.exec_driver_sql("UPDATE companion_moments SET status = 'muted', follow_up_after = '2026-11-20',"
                             " last_mentioned_at = '2026-11-21' WHERE id = 'kims'")
        conn.exec_driver_sql("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at) VALUES"
                             " ('bot', 'talks', 'companion_memory', 'true', now()),"
                             " ('bot', 'quiet', 'companion_memory', 'false', now())")
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.connect() as conn:
        rows = conn.exec_driver_sql("SELECT id, status, last_mentioned_at IS NULL, user_edited, old_versions"
                                    " FROM companion_moments WHERE id IN ('sams', 'kims') ORDER BY id").tuples().all()
        assert rows == [("kims", "muted", False, False, []), ("sams", "active", True, False, [])]
        assert conn.exec_driver_sql("SELECT scope_id, value_json::text FROM runtime_settings"
                                    " WHERE key = 'companion_style'").tuples().all() == [("talks", "true")]


def test_memory_page_revision_pauses_the_bots_whose_memory_is_off_and_keeps_every_memory(existing):
    """TASK-4090: revision 0052."""
    with existing.begin() as conn:
        for slug, kind, wanted in (("talks", "chat", True), ("quiet", "chat", True), ("never", "chat", False),
                                   ("works", "agent", False)):
            conn.execute(text("INSERT INTO bot_profiles (slug, name, description, system_prompt, bot_type,"
                              " requires_memory, voice_optimized, uses_tools, uses_search,"
                              " uses_home_assistant, created_at, updated_at)"
                              " VALUES (:s, :s, '', '', :t, :r, false, false, false, false, now(), now())"), {"s": slug, "t": kind, "r": wanted})
        conn.exec_driver_sql("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at) VALUES"
                             " ('bot', 'talks', 'companion_memory', 'true', now()),"
                             " ('bot', 'quiet', 'companion_memory', 'false', to_timestamp(1793620800))")
        before = conn.exec_driver_sql("SELECT id, what, status FROM companion_moments ORDER BY id").tuples().all()
    assert alembic_state.upgrade_on_startup(existing) == HEAD
    with existing.connect() as conn:
        assert conn.exec_driver_sql("SELECT bot_id, from_ts, until_ts FROM companion_memory_pauses"
                                    " WHERE bot_id IN ('talks', 'quiet', 'never', 'works') ORDER BY bot_id"
                                    ).tuples().all() == [("never", 0.0, None), ("quiet", 1793620800.0, None)]
        assert before and conn.exec_driver_sql(
            "SELECT id, what, status FROM companion_moments ORDER BY id").tuples().all() == before
