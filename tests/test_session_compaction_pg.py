"""TASK-3189: turn-end compaction folds one owned thread, and never re-folds a row."""

from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.memory.session_compaction import CompactionWindow, compact_thread
from llm_bawt.memory.summarization import HistorySummarizer, Session
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration

BOT = "synthetic-bot"


class _Summarizer:
    bot_id = BOT

    def __init__(self, engine):
        self._backend = SimpleNamespace(engine=engine, _messages_table_name="messages")
        self.calls: list[tuple] = []

    def summarize_thread(self, session_id, **kwargs):
        self.calls.append((session_id, kwargs["message_ids"], kwargs["use_heuristic_fallback"]))
        return {"summaries_created": 1, "messages_summarized": len(kwargs["message_ids"]),
                "errors": []}


def _rows(conn, session, prefix, turns, *, start, summarized=False):
    for i in range(turns):
        for j, role in enumerate(("user", "assistant")):
            conn.execute(text("""
                INSERT INTO messages (id, session_id, role, content, timestamp, summarized,
                                      recalled_history)
                VALUES (:id, :session, :role, :content, :stamp, :summarized, FALSE)
            """), {"id": f"{prefix}{i}{role[0]}", "session": session, "role": role,
                   "content": " ".join(["word"] * 50), "stamp": start + 2 * i + j,
                   "summarized": summarized})


@pytest.fixture(scope="module")
def engine(private_pg, private_module_db):
    engine = create_engine(private_url(private_pg, private_module_db))
    with engine.begin() as conn:
        conn.execute(text("""
            CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, user_id TEXT,
                                   status TEXT, ended_at FLOAT8, started_at FLOAT8,
                                   is_private BOOLEAN NOT NULL DEFAULT FALSE)
        """))
        conn.execute(text("""
            CREATE TABLE messages (
                id TEXT PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
                timestamp FLOAT8, summarized BOOLEAN, recalled_history BOOLEAN,
                summary_metadata JSONB, created_at TIMESTAMP
            )
        """))
        conn.execute(text("""
            INSERT INTO sessions (id, bot_id, user_id, status, ended_at, started_at) VALUES
              ('closed', :bot, 'owner', 'closed', 50, 1),
              ('live', :bot, 'owner', 'active', NULL, 100),
              ('other', :bot, 'someone-else', 'active', NULL, 100)
        """), {"bot": BOT})
        _rows(conn, "closed", "c", 6, start=1)
        _rows(conn, "live", "l", 6, start=100)
        _rows(conn, "other", "o", 6, start=100)
        conn.execute(text("""
            INSERT INTO messages (id, session_id, role, content, timestamp, summarized)
            VALUES ('tool', 'live', 'system', 'tool evidence', 99, FALSE)
        """))
    yield engine
    engine.dispose()


WINDOW = CompactionWindow(threshold=100, target=60)


def test_folds_only_the_users_active_thread(engine):
    summarizer = _Summarizer(engine)
    result = compact_thread(summarizer, "owner", None, WINDOW, protected_recent_turns=1)

    assert len(summarizer.calls) == 1
    thread, ids, heuristic = summarizer.calls[0]
    assert thread == "live" and heuristic is False
    assert ids[0] == "l0u" and all(i.startswith("l") for i in ids)
    assert "l5u" not in ids and "tool" not in ids
    assert result["session_id"] == "live" and result["summaries_created"] == 1


def test_explicit_thread_wins_and_stays_owner_scoped(engine):
    summarizer = _Summarizer(engine)
    compact_thread(summarizer, "owner", "closed", WINDOW, protected_recent_turns=1)
    assert summarizer.calls[0][0] == "closed"
    assert all(i.startswith("c") for i in summarizer.calls[0][1])

    # Another user's thread named explicitly reads no rows, so folds nothing.
    stranger = _Summarizer(engine)
    result = compact_thread(stranger, "owner", "other", WINDOW, protected_recent_turns=1)
    assert stranger.calls == [] and result["summaries_created"] == 0


def test_under_threshold_folds_nothing(engine):
    summarizer = _Summarizer(engine)
    roomy = CompactionWindow(threshold=10**6, target=10**5)
    assert compact_thread(summarizer, "owner", None, roomy, 1)["summaries_created"] == 0
    assert summarizer.calls == []


def test_summary_is_refused_when_another_run_folded_a_source_first(engine):
    real = object.__new__(HistorySummarizer)
    real._backend = SimpleNamespace(engine=engine, _messages_table_name="messages")
    real.bot_id = BOT
    with engine.begin() as conn:
        conn.execute(text("UPDATE messages SET summarized = TRUE WHERE id = 'o1u'"))
    session = Session(start_timestamp=100, end_timestamp=103,
                      messages=[{"id": i, "role": "user", "content": "x", "timestamp": 100}
                                for i in ("o0u", "o0a", "o1u", "o1a")],
                      message_ids=["o0u", "o0a", "o1u", "o1a"], session_id="other")

    result = real.summarize_session(session, summary_text_override="[HISTORICAL SUMMARY]\nx")

    assert result["created"] is False and result["method"] == "already-folded"
    with engine.connect() as conn:
        folded = conn.execute(text(
            "SELECT id FROM messages WHERE summarized AND session_id = 'other'")).scalars().all()
        summaries = conn.execute(text(
            "SELECT count(*) FROM messages WHERE role = 'summary'")).scalar()
    assert folded == ["o1u"] and summaries == 0
