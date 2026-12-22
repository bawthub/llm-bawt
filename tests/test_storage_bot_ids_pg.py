"""TASK-3805: the changed-files sweep and notice cards find a hyphenated bot's messages."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from tests.private_postgres import private_url

pytestmark = pytest.mark.integration


@pytest.fixture()
def engine(private_pg, private_module_db):
    engine = create_engine(private_url(private_pg, private_module_db))
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS turn_changed_files, messages, sessions, inter_bot_deliveries"))
        conn.execute(text("CREATE TABLE sessions (id text, bot_id text, user_id text, status text)"))
        conn.execute(text("CREATE TABLE messages (bot_id text, id text, session_id text, role text)"))
        conn.execute(text("CREATE TABLE turn_changed_files (bot_id text, user_id text, "
                          "trigger_message_id text, created_at timestamptz)"))
        conn.execute(text("CREATE TABLE inter_bot_deliveries (user_message_id text, target_bot_id text, "
                          "sender_bot_id text, message_kind text, metadata_json jsonb, payload_json jsonb)"))
        for slug, stored in (("test-bot", "testbot"), ("plain", "plain")):
            params = {"slug": slug, "stored": stored, "m": f"m-{slug}", "s": f"s-{slug}"}
            conn.execute(text("INSERT INTO sessions VALUES (:s, :slug, 'u', 'active')"), params)
            conn.execute(text("INSERT INTO messages VALUES (:stored, :m, :s, 'user')"), params)
            conn.execute(text("INSERT INTO turn_changed_files VALUES (:slug, 'u', :m, now())"), params)
    yield engine
    engine.dispose()


def test_sweep_includes_hyphenated_and_plain_bots(engine):
    from llm_bawt.service.changed_files_events import ChangedFilesPublisher

    publisher = ChangedFilesPublisher(SimpleNamespace(_turn_log_store=SimpleNamespace(engine=engine)))
    assert set(publisher._watched_candidates()) == {
        ("test-bot", "u", "s-test-bot"), ("plain", "u", "s-plain")}


def test_approval_notice_row_is_found(engine):
    from llm_bawt.service.routes import history_approval_notice as notice

    with engine.begin() as conn:
        conn.execute(text("INSERT INTO inter_bot_deliveries VALUES ('m-test-bot', 'test-bot', :sender, :kind, "
                          "CAST(:meta AS jsonb), '{\"user\": \"u\"}')"),
                     {"sender": notice.SYSTEM_BOT_ID, "kind": notice.REQUEST_KIND,
                      "meta": f'{{"{notice.REQUEST_ID_KEY}": "req"}}'})
        found = conn.execute(notice._NOTICES, {
            "bot_id": "test-bot", "storage_bot": "testbot", "owner": "u", "system": notice.SYSTEM_BOT_ID,
            "request": notice.REQUEST_KIND, "resolved": notice.RESOLVED_KIND,
            "message_ids": ["m-test-bot"]}).mappings().all()
    assert [row["request_id"] for row in found] == ["req"]
