"""TASK-4641: the size read against a disposable PostgreSQL database."""
from __future__ import annotations

import json
import uuid
from datetime import timedelta

import pytest
from sqlalchemy import text

from llm_bawt.service.session_lifecycle.context_fit import _transcript_size

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def test_a_failed_turn_does_not_hide_the_threads_size(rig):
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET token_usage_json=:u, ended_at=:e WHERE id=:id"),
                     {"u": json.dumps({"resident_tokens": 45_046}), "e": rig.now, "id": rig.turn_id})
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, ended_at, path, stream, bot_id, user_id,
                status, user_prompt, response_text, trigger_message_id)
            VALUES (:id, :at, :at, '/test', false, :bot, :owner, 'error', '', '', :message)
        """), {"id": str(uuid.uuid4()), "at": rig.now + timedelta(minutes=1), "bot": rig.bot,
               "owner": rig.user, "message": rig.message_id})

    def read(session):
        return _transcript_size(rig.config, bot_id=rig.bot, user_id=rig.user, session_id=session)

    assert read(rig.session_id) == 45_046
    assert read(str(uuid.uuid4())) == 0
