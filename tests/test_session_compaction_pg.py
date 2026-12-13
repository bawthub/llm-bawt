"""TASK-3189: turn-end compaction folds only the caller's unsummarized rows, per thread."""

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.memory.session_compaction import compact_messages
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration


class _Summarizer:
    bot_id = "synthetic-bot"

    def __init__(self, engine):
        self._backend = SimpleNamespace(engine=engine, _messages_table_name="messages")
        self.calls: list[tuple] = []

    def summarize_thread(self, session_id, **kwargs):
        self.calls.append((session_id, kwargs["message_ids"], kwargs["use_heuristic_fallback"]))
        return {"summaries_created": 1, "messages_summarized": len(kwargs["message_ids"]),
                "errors": []}


@pytest.fixture(scope="module")
def engine(private_pg, private_module_db):
    engine = create_engine(private_url(private_pg, private_module_db))
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, user_id TEXT)"))
        conn.execute(text("""
            CREATE TABLE messages (
                id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                timestamp FLOAT8, summarized BOOLEAN
            )
        """))
        conn.execute(text("""
            INSERT INTO sessions VALUES
              ('t1', 'synthetic-bot', 'owner'), ('t2', 'synthetic-bot', 'owner'),
              ('other', 'synthetic-bot', 'someone-else'), ('peer', 'another-bot', 'owner')
        """))
        for ident, session, role, stamp, summarized in (
            ("old-q", "t1", "user", 1, False),
            ("old-a", "t1", "assistant", 2, False),
            ("done", "t1", "user", 3, True),
            ("tool", "t1", "system", 4, False),
            ("new-q", "t2", "user", 5, False),
            ("new-a", "t2", "assistant", 6, False),
            ("foreign", "other", "user", 7, False),
            ("wrong-bot", "peer", "user", 8, False),
        ):
            conn.execute(text("""
                INSERT INTO messages (id, session_id, role, content, timestamp, summarized)
                VALUES (:id, :session, :role, 'text', :stamp, :summarized)
            """), {"id": ident, "session": session, "role": role, "stamp": stamp,
                   "summarized": summarized})
    yield engine
    engine.dispose()


def test_folds_owned_unsummarized_conversation_rows_thread_by_thread(engine):
    summarizer = _Summarizer(engine)
    result = compact_messages(
        summarizer,
        ["old-q", "old-a", "done", "tool", "new-q", "new-a", "foreign", "wrong-bot", "missing"],
        "owner",
    )
    assert summarizer.calls == [
        ("t1", ["old-q", "old-a"], False),
        ("t2", ["new-q", "new-a"], False),
    ]
    assert result == {"summaries_created": 2, "messages_summarized": 4, "errors": []}


def test_another_users_ids_fold_nothing(engine):
    summarizer = _Summarizer(engine)
    assert compact_messages(summarizer, ["old-q", "old-a"], "someone-else")["summaries_created"] == 0
    assert summarizer.calls == []
