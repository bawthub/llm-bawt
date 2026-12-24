"""TASK-3999: companion memories kept before they had an owner go to the person who told them."""

from __future__ import annotations

import json
from datetime import UTC, date, datetime

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.memory import companion_digests as cd
from llm_bawt.memory import companion_moments as cm
from llm_bawt.memory import companion_recall as cr
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration

# Hyphenated on purpose: message rows are stored under "myhelper" (TASK-3805).
T0 = datetime(2026, 11, 2, 12, tzinfo=UTC)


def _moment(conn, mid, seconds, sources=None):
    conn.execute(text(
        "INSERT INTO companion_moments (bot_id, id, what, kind, told_at, significance, source_message_ids) "
        "VALUES ('my-helper', :i, :w, 'joy', :t, 8, CAST(:s AS jsonb))"),
        {"i": mid, "w": f"garden {mid}", "t": datetime.fromtimestamp(T0.timestamp() + seconds, UTC).replace(tzinfo=None),
         "s": json.dumps(sources)})


def test_old_memories_get_their_person_and_recall_stays_apart(private_pg, private_module_db):
    engine = create_engine(private_url(private_pg, private_module_db))
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE sessions (id TEXT PRIMARY KEY, user_id TEXT)"))
        conn.execute(text("CREATE TABLE messages (bot_id TEXT, id TEXT, role TEXT, content TEXT, session_id TEXT, "
                          "timestamp DOUBLE PRECISION, author_entity_type TEXT, author_entity_id TEXT)"))
        conn.execute(text("INSERT INTO sessions VALUES ('sa', 'Sam'), ('sb', 'kim')"))
        for mid, off, sid, kind, who in (("m1", 0, "sa", None, None), ("m2", 100, "sb", "user", "kim"),
                                         ("m3", 150, "sb", "bot", "other-bot")):
            conn.execute(text("INSERT INTO messages VALUES ('myhelper', :i, 'user', 'x', :s, :t, :k, :w)"),
                         {"i": mid, "s": sid, "t": T0.timestamp() + off, "k": kind, "w": who})
        conn.execute(text("INSERT INTO messages VALUES ('myhelper', 'm0', 'user', 'x', 'sa', 1, 'user', 'Sam')"))
        cm.ensure_schema(conn)
        conn.execute(text("ALTER TABLE companion_moments DROP COLUMN user_id"))
        _moment(conn, "sams", 10)
        _moment(conn, "kims", 200, ["m2"])
        _moment(conn, "mixed", 200, ["m0", "m2"])
        conn.execute(text("UPDATE companion_moments SET source_message_ids=NULL WHERE id='sams'"))
        conn.execute(text("CREATE TABLE companion_digests (bot_id TEXT, period TEXT, period_start DATE, content TEXT, "
                          "source_hash TEXT, PRIMARY KEY (bot_id, period, period_start))"))
        conn.execute(text("INSERT INTO companion_digests VALUES ('my-helper', 'week', '2026-11-02', 'both people', 'h')"))
    for _ in range(2):  # a restart changes nothing more
        with engine.begin() as conn:
            cm.ensure_schema(conn)
            cd.ensure_schema(conn)
            owners = dict(conn.execute(text("SELECT id, user_id FROM companion_moments")).all())
            assert owners == {"sams": "sam", "kims": "kim", "mixed": None}
            assert cd.load(conn, "my-helper", "sam") == []
            conn.execute(text("INSERT INTO companion_digests (bot_id, user_id, period, period_start, content, "
                              "source_hash) VALUES ('my-helper', 'kim', 'week', '2026-11-02', 'kim only', 'h') "
                              "ON CONFLICT DO NOTHING"))
    with engine.connect() as conn:
        assert [d.period_start for d in cd.load(conn, "my-helper", "Kim")] == [date(2026, 11, 2)]
    now = datetime(2026, 11, 3)
    assert [o.moment["id"] for o in cr.recall(engine, "my-helper", "Sam", "garden", now)] == ["sams"]
    assert [o.moment["id"] for o in cr.recall(engine, "my-helper", "kim", "garden", now)] == ["kims"]
    assert cr.recall(engine, "my-helper", "guest", "garden", now) == []
