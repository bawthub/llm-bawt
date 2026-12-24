"""Stored ``messages.content_tsv``: the trigger keeps it filled on private PostgreSQL."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.exc import DBAPIError

from llm_bawt.memory.postgresql import ensure_bot_partitions
from llm_bawt.utils import db
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

STALE_ROWS = ("SELECT count(*) FROM messages "
              "WHERE content_tsv IS DISTINCT FROM to_tsvector('english', content)")


@pytest.fixture
def public(private_app_pg):
    engine = create_engine(db.build_postgres_url(require_test_db_config()))
    try:
        yield engine
    finally:
        engine.dispose()


def test_trigger_fills_on_insert_and_on_content_update(public):
    bot = "tsv" + uuid.uuid4().hex[:10]
    with public.begin() as conn:
        ensure_bot_partitions(conn, bot)
        conn.execute(text("INSERT INTO messages (bot_id, id, role, content, timestamp) "
                          "VALUES (:bot, 'm1', 'user', 'Picked up TASK-1281 today', 1)"), {"bot": bot})
    with public.begin() as conn:
        assert conn.execute(text("SELECT content_tsv @@ to_tsquery('english', 'picked') "
                                 "FROM messages WHERE bot_id = :bot"), {"bot": bot}).scalar_one()
        conn.execute(text("UPDATE messages SET content = 'rewritten entirely' WHERE bot_id = :bot"),
                     {"bot": bot})
        conn.execute(text("UPDATE messages SET summarized = true WHERE bot_id = :bot"), {"bot": bot})
        assert conn.execute(text(f"{STALE_ROWS} AND bot_id = :bot"), {"bot": bot}).scalar_one() == 0
        assert conn.execute(text("SELECT content_tsv @@ to_tsquery('english', 'rewritten') "
                                 "FROM messages WHERE bot_id = :bot"), {"bot": bot}).scalar_one()


def test_oversized_vector_falls_back_instead_of_failing_the_write(public):
    bot = "tsvbig" + uuid.uuid4().hex[:10]
    huge = ("SELECT string_agg(md5(g::text), ' ') FROM generate_series(1, 60000) g")
    with public.connect() as conn:
        with pytest.raises(DBAPIError, match="too long for tsvector"):
            conn.execute(text(f"SELECT to_tsvector('english', ({huge}))")).scalar_one()
    with public.begin() as conn:
        ensure_bot_partitions(conn, bot)
        conn.execute(text("INSERT INTO messages (bot_id, id, role, content, timestamp) "
                          f"VALUES (:bot, 'big', 'user', ({huge}), 1)"), {"bot": bot})
        assert conn.execute(text(
            "SELECT content_tsv = to_tsvector('english', left(content, 100000)) "
            "FROM messages WHERE bot_id = :bot"), {"bot": bot}).scalar_one()
