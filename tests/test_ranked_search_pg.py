"""Ranked message search on real PostgreSQL: words, exact tokens and scope.

Private PostgreSQL, isolated schema. Runs both scopes of the one statement.
"""
from __future__ import annotations

import uuid
from contextlib import contextmanager

import pytest
from sqlalchemy import create_engine, event, text

from tests.bot_policy_helpers import warm_policy_resolver
from llm_bawt.bot_access import PartitionScope
from llm_bawt.retrieval.ranked import CallerMessageScope, CrossBotMessageSearcher, OperatorMessageScope
from llm_bawt.utils import db
from tests.bot_tag_fixtures import ensure_tag_tables
from tests.message_schema_fixture import install_message_search, messages_revision
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

# id -> (partition, content)
MESSAGES = {
    "t1281": ("pub", "Picked up TASK-1281 slice 2b today"),
    "t12810": ("pub", "TASK-12810 is a different ticket"),
    "plain_task": ("pub", "this task is about the stop button"),
    "snake": ("pub", "it calls messages_search_all under the hood"),
    "snake_words": ("pub", "messages were searched all day"),
    "sha": ("pub", "landed as 54386cc0ffee on master"),
    "path": ("pub", "edited src/llm_bawt/memory/postgresql.py again"),
    "camel": ("pub", "the searchAll helper"),
    "quoted": ("pub", "please press the stop button now"),
    "date": ("pub", "deadline is 2026-10-24 for this"),
    "private": ("priv", "TASK-1281 in the protected partition"),
}


TSVECTOR_OID = 3614  # pg_type.oid of tsvector


@contextmanager
def result_columns(engine):
    """Every result column the driver hands back, as ``(name, type oid)``."""
    columns = []

    def capture(_conn, cursor, _statement, _parameters, _context, _executemany):
        columns.extend((col.name, col.type_code) for col in cursor.description or ())

    event.listen(engine, "after_cursor_execute", capture)
    try:
        yield columns
    finally:
        event.remove(engine, "after_cursor_execute", capture)


def assert_no_stored_vector(columns):
    """content_tsv is matched and ranked inside SQL only; no reader returns it."""
    assert columns, "no queries captured"
    leaked = [col for col in columns if col[0] == "content_tsv" or col[1] == TSVECTOR_OID]
    assert not leaked, leaked


@pytest.fixture
def engine(private_app_pg):
    url = db.build_postgres_url(require_test_db_config())
    root = create_engine(url)
    schema = "ftsquery_" + uuid.uuid4().hex
    with root.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    eng = create_engine(url, connect_args={"options": f"-csearch_path={schema},public"})
    with eng.begin() as conn:
        conn.execute(text("""CREATE TABLE messages (
            id text, bot_id text, session_id text, role text, content text,
            timestamp double precision, author_entity_type text, author_entity_id text)"""))
        install_message_search(conn)
        conn.execute(text("CREATE TABLE bot_profiles (slug text, include_in_global_search boolean, "
                          "name text, color text, avatar text, avatar_render text)"))
        conn.execute(text("INSERT INTO bot_profiles (slug, include_in_global_search) VALUES "
                          "('pub', true), ('priv', false)"))
        ensure_tag_tables(conn)  # migrated catalog; priv is private by its column
        conn.execute(text("CREATE TABLE entity_profiles (entity_type text, entity_id text, "
                          "display_name text, color text, avatar text, avatar_render text)"))
        conn.execute(text("CREATE TABLE sessions (id text, bot_id text, user_id text, status text, is_private boolean DEFAULT false)"))
        for ts, (mid, (partition, content)) in enumerate(MESSAGES.items(), start=1):
            conn.execute(text("INSERT INTO messages VALUES (:id, :bot, 's', 'user', :c, :ts, NULL, NULL)"),
                         {"id": mid, "bot": partition, "c": content, "ts": float(ts)})
    try:
        yield eng
    finally:
        eng.dispose()
        with root.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        root.dispose()


def search(engine, query, scope):
    searcher = CrossBotMessageSearcher(engine, lambda rows, _source: rows)
    return searcher.search(query, scope, n_results=50, role_filter=None,
                           sort_by="relevance", since=None, until=None)


def caller(*partitions):
    return CallerMessageScope(tuple(PartitionScope(p, p, "global") for p in partitions))


def operator(engine):
    return OperatorMessageScope.from_access(warm_policy_resolver(engine).resolve_sync(None))


def scoped(engine, query, *partitions):
    return {row["id"] for row in search(engine, query, caller(*(partitions or ("pub",))))}


@pytest.mark.parametrize(("query", "expected"), [
    ("TASK-1281", {"t1281"}),
    ("messages_search_all", {"snake"}),
    ("54386cc", {"sha"}),
    ("src/llm_bawt/memory/postgresql.py", {"path"}),
    ("postgresql.py", {"path"}),  # a file name inside a longer path
    ("searchAll", {"camel"}),
    ("2026-10-24", {"date"}),
    ('"press the stop"', {"quoted"}),
    ("stop button", {"plain_task", "quoted"}),
    ("TASK-1281 54386cc", {"t1281", "sha"}),
])
def test_both_scopes_match_the_same_messages(engine, query, expected):
    assert scoped(engine, query) == expected
    assert {row["id"] for row in search(engine, query, operator(engine))} == expected


def test_a_message_with_the_exact_token_ranks_first(engine):
    rows = search(engine, "stop button TASK-12810", caller("pub"))
    assert rows[0]["id"] == "t12810"
    assert {row["id"] for row in rows} == {"t12810", "plain_task", "quoted"}


def test_partitions_are_the_only_scope(engine):
    assert scoped(engine, "TASK-1281", "pub", "priv") == {"t1281", "private"}
    assert scoped(engine, "TASK-1281", "priv") == {"private"}
    assert search(engine, "TASK-1281", caller()) == []


def test_stored_vector_never_leaves_sql(engine):
    """Operator 2026-10-24: every bot gets content_tsv only if it never reaches a model."""
    scopes = caller("pub", "priv"), operator(engine)
    with result_columns(engine) as columns:
        rows = [row for scope in scopes for row in search(engine, "TASK-1281 picked", scope)]
    assert {row["id"] for row in rows} == {"t1281", "private"}
    assert all("content_tsv" not in row for row in rows)
    assert_no_stored_vector(columns)


@pytest.fixture
def partitioned(private_app_pg):
    """A partitioned ``messages`` parent with the production stored-tsvector index."""
    url = db.build_postgres_url(require_test_db_config())
    root = create_engine(url)
    schema = "ftsindex_" + uuid.uuid4().hex
    with root.begin() as conn:
        conn.execute(text(f"CREATE SCHEMA {schema}"))
    eng = create_engine(url, connect_args={"options": f"-csearch_path={schema},public"})
    with eng.begin() as conn:
        conn.execute(text("""CREATE TABLE messages (
            id text, bot_id text, session_id text, role text, content text,
            timestamp double precision, author_entity_type text, author_entity_id text,
            PRIMARY KEY (bot_id, id)) PARTITION BY LIST (bot_id)"""))
        install_message_search(conn)
        # Created after the parent index and trigger: the leaf must inherit both.
        conn.execute(text("CREATE TABLE messages_p_pub PARTITION OF messages FOR VALUES IN ('pub')"))
        conn.execute(text(
            "INSERT INTO messages SELECT 'm' || g, 'pub', 's', 'user', "
            "'filler words number ' || g, g, NULL, NULL FROM generate_series(1, 2000) g"))
        conn.execute(text("INSERT INTO messages VALUES "
                          "('hit', 'pub', 's', 'user', 'Picked up TASK-1281 today', 3000, NULL, NULL)"))
        conn.execute(text("ANALYZE messages"))
    try:
        yield eng
    finally:
        eng.dispose()
        with root.begin() as conn:
            conn.execute(text(f"DROP SCHEMA {schema} CASCADE"))
        root.dispose()


def test_scoped_fts_query_uses_the_stored_tsv_index(partitioned):
    """FTS must read the stored vector's GIN index, not re-tokenize content."""
    captured = []

    def capture(_conn, _cursor, statement, parameters, _context, _executemany):
        captured.append((statement, parameters))

    event.listen(partitioned, "before_cursor_execute", capture)
    try:
        rows = search(partitioned, "picked", caller("pub"))
    finally:
        event.remove(partitioned, "before_cursor_execute", capture)
    assert [row["id"] for row in rows] == ["hit"]

    [(statement, parameters)] = [c for c in captured if "bot_dreams" not in c[0]]
    with partitioned.connect() as conn:
        leaf_indexes = conn.execute(text(
            "SELECT c.relname FROM pg_inherits i JOIN pg_class c ON c.oid = i.inhrelid "
            "WHERE i.inhparent = CAST(:parent AS regclass)"), {"parent": messages_revision().SEARCH_INDEX}).scalars().all()
        assert len(leaf_indexes) == 1
        conn.exec_driver_sql("SET enable_seqscan = off")
        plan = "\n".join(row[0] for row in conn.exec_driver_sql(
            "EXPLAIN " + statement, parameters).fetchall())
    assert f"Bitmap Index Scan on {leaf_indexes[0]}" in plan, plan
