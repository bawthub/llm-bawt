"""TASK-3918: the expiry read against a disposable PostgreSQL database."""
from __future__ import annotations

import json
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import text

from llm_bawt.service.session_lifecycle.auto_new import _prompt_marker_and_house
from llm_bawt.service.session_lifecycle.cache_expiry import session_cache_expiry

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def test_reads_only_this_threads_finished_turns(rig):
    used = rig.now - timedelta(minutes=17)
    record = {"route": "native", "sdk_ttl": "1h", "observed_at_ms": int(used.timestamp() * 1000)}
    other, message = str(uuid.uuid4()), str(uuid.uuid4())
    insert = text("""
        INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id,
            status, user_prompt, response_text, trigger_message_id, token_usage_json)
        VALUES (:id, :created, :ended, '/test', false, :bot, :owner, 'ok', '', '', :message, :usage)
    """)
    shorter = json.dumps({"prompt_cache": {**record, "sdk_ttl": "5m"}})
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET token_usage_json=:u WHERE id=:id"),
                     {"u": json.dumps({"prompt_cache": record}), "id": rig.turn_id})
        conn.execute(text("""
            INSERT INTO sessions (id, bot_id, user_id, status, started_at)
            VALUES (:id, :bot, :owner, 'archived', :started)
        """), {"id": other, "bot": rig.bot, "owner": rig.user, "started": rig.now - timedelta(hours=1)})
        conn.execute(text("""
            INSERT INTO messages(bot_id, id, role, content, timestamp, session_id)
            VALUES (:bot, :message, 'user', 'other thread', 2, :session)
        """), {"bot": rig.bot, "message": message, "session": other})
        # Newer, but in another thread; and newer here, but still running.
        for ended, trigger in ((rig.now, message), (None, rig.message_id)):
            conn.execute(insert, {"id": str(uuid.uuid4()), "created": rig.now, "ended": ended,
                                  "bot": rig.bot, "owner": rig.user, "message": trigger, "usage": shorter})

    def read(session):
        return session_cache_expiry(rig.config, bot_id=rig.bot, user_id=rig.user,
                                    session_id=session, native_model=True)

    found = read(rig.session_id)
    assert (found.turn_id, found.ttl_seconds) == (rig.turn_id, 3600)
    assert found.last_used_at == pytest.approx(used.timestamp(), abs=0.01)
    assert read(other).ttl_seconds == 300
    assert read(str(uuid.uuid4())) is None


@pytest.mark.parametrize("house,pinned,minutes,leaves", [
    ("h1", False, 6, True), ("h1", False, 4, False), ("h1", True, 6, False), (None, False, 6, False),
])
def test_a_house_is_idle_only_when_no_thread_worked_lately(rig, house, pinned, minutes, leaves):
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE bot_profiles SET house=:h, house_pinned=:p WHERE slug=:b"),
                     {"h": house, "p": pinned, "b": rig.bot})
        conn.execute(text("UPDATE turn_logs SET ended_at=:t WHERE bot_id=:b"),
                     {"t": rig.now - timedelta(hours=1), "b": rig.bot})
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id,
                status, user_prompt, response_text)
            VALUES ('elsewhere', :ended, :ended, '/test', false, :bot, :owner, 'ok', '', '')
        """), {"ended": rig.now - timedelta(minutes=minutes), "bot": rig.bot, "owner": rig.user})
    quiet_since = (rig.now - timedelta(minutes=5)).timestamp()
    assert _prompt_marker_and_house(rig.engine, rig.bot, rig.session_id, quiet_since=quiet_since) == (None, leaves)
