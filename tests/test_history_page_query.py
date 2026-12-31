"""Page SQL parity and bounded hydration, without a live DB or MCP server."""

from types import SimpleNamespace

import pytest
from fastapi import HTTPException
from sqlalchemy import create_engine, event, text
from sqlalchemy.pool import StaticPool

from llm_bawt.service.routes import history_page_query, history_pages
from llm_bawt.service.routes.history_page_query import load_history_page


@pytest.fixture
def page_db(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool)
    rows = [
        dict(id=f"m{i:02}", role="user" if i % 2 else "assistant",
             content=f"row {i}", timestamp=100.0 + i // 2,
             session_id="a" if i % 3 else "b", summarized=i < 4)
        for i in range(20)
    ]
    rows += [
        dict(id="hidden", role="system", content="", timestamp=120.0, session_id="a", summarized=False),
        dict(id="summary", role="summary", content="", timestamp=121.0, session_id="a", summarized=False),
        dict(id="orphan", role="user", content="", timestamp=122.0, session_id="missing", summarized=False),
    ]
    with engine.begin() as conn:
        conn.execute(text(
            "CREATE TABLE messages_p_bot (id TEXT, role TEXT, content TEXT, timestamp REAL, "
            "session_id TEXT, summarized BOOLEAN, author_entity_type TEXT, author_entity_id TEXT, "
            "tells_message_id TEXT)"
        ))
        conn.execute(text("CREATE TABLE sessions (id TEXT, bot_id TEXT, user_id TEXT, is_private BOOLEAN DEFAULT FALSE)"))
        conn.execute(text("INSERT INTO sessions (id, bot_id, user_id) VALUES ('a','bot','owner'),('b','bot','other')"))
        conn.execute(text(
            "INSERT INTO messages_p_bot (id,role,content,timestamp,session_id,summarized) "
            "VALUES (:id,:role,:content,:timestamp,:session_id,:summarized)"
        ), rows)
    hydrated = []
    statements = []
    event.listen(engine, "before_cursor_execute",
                 lambda conn, cursor, sql, params, context, many: statements.append((sql, params)))
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: engine)
    monkeypatch.setattr(history_pages, "_hydrate_window_authors",
                        lambda page, bot: hydrated.append(page) or page)
    yield SimpleNamespace(config=None), rows, statements, hydrated
    engine.dispose()


@pytest.mark.parametrize("session", [None, "a", "b", "missing"])
@pytest.mark.parametrize("user", [None, "owner", "other"])
@pytest.mark.parametrize("before,after", [(None, None), ("105", None), (None, "105"), ("m13", None), (None, "m12"), (None, " ")])
def test_page_matches_legacy_visibility_and_pagination(page_db, session, user, before, after):
    service, rows, statements, hydrated = page_db
    visible = [
        row for row in rows if row["role"] not in ("system", "summary")
        and (row["session_id"] == session if session else not row["summarized"])
        and (user is None or row["session_id"] == {"owner": "a", "other": "b"}[user])
    ]
    visible.sort(key=lambda row: (row["timestamp"], row["id"]))
    try:
        cursor = history_pages._resolve_cursor(after or before, visible) if after or before else None
    except HTTPException:
        with pytest.raises(HTTPException) as error:
            load_history_page(service, "bot", 3, before, after, session, user)
        assert error.value.status_code == 400
        return
    forward = bool(after and cursor is not None)
    candidates = [r for r in visible if cursor is None or cursor.includes(r, after=forward)]
    expected = candidates[:3] if forward else candidates[-3:]
    page, older, newer = load_history_page(service, "bot", 3, before, after, session, user)
    assert [r["id"] for r in page] == [r["id"] for r in expected]
    assert (older, newer) == (len(candidates) > 3 and not forward, len(candidates) > 3 and forward)
    assert len(hydrated) == 1 and len(hydrated[0]) <= 3
    assert len(statements) <= 3  # One scoped cursor lookup at most, where the page ends, then the page.
    assert "LIMIT 1 OFFSET" in statements[-2][0]
    # A page with more past it is bounded there, never read to the end of history.
    assert (("m.id <" if forward else "m.id >") in statements[-1][0]) == (len(candidates) > 3)


def test_page_brings_every_line_narrator_said_about_its_replies(page_db, monkeypatch):
    """TASK-4865: a sentence is a row, shown inside the reply it tells. TASK-5128: also without the page query."""
    service, _, _, _ = page_db
    from llm_bawt.utils.db import get_shared_engine
    engine = get_shared_engine(None)
    rows = []
    for turn in range(4):  # Prompt, three lines, the reply, then a last line about it.
        start = 1000.0 + turn * 10
        rows.append(dict(id=f"p{turn}", role="user", timestamp=start, tells=None))
        rows += [dict(id=f"n{turn}{n}", role="assistant", timestamp=start + 1 + n, tells=f"p{turn}") for n in range(3)]
        rows.append(dict(id=f"r{turn}", role="assistant", timestamp=start + 5, tells=None))
        rows.append(dict(id=f"n{turn}9", role="assistant", timestamp=start + 6, tells=f"p{turn}"))
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM messages_p_bot"))
        conn.execute(text("INSERT INTO messages_p_bot (id,role,content,timestamp,session_id,summarized,tells_message_id) "
                          "VALUES (:id,:role,'',:timestamp,'a',0,:tells)"), rows)

    monkeypatch.setattr(history_pages, "get_service", lambda: service)
    monkeypatch.setattr(history_pages, "require_known_bot", lambda *_: None)
    monkeypatch.setattr(history_pages, "_load_sorted_visible_messages", lambda *_, **__: [
        {key: row[key] for key in ("id", "role", "timestamp")} for row in rows])
    monkeypatch.setattr(history_pages, "_told_replies_for_page", lambda *_: {
        row["id"]: (row["tells"], None) for row in rows if row["tells"]})
    monkeypatch.setattr(history_pages, "_build_history_response", lambda *args, **flags: (
        [row["id"] for row in args[3]], flags["has_older"], flags["has_newer"]))

    def page(limit, before=None, after=None):
        got, older, newer = load_history_page(service, "bot", limit, before, after, None, "owner")
        assert all("tells_message_id" not in row for row in got)
        monkeypatch.setattr(history_page_query, "load_history_page", lambda *_: None)  # The query failed.
        assert history_pages.get_history("bot", limit, "owner", before, after, None, None) == (
            [row["id"] for row in got], older, newer)
        return [row["id"] for row in got], older, newer

    turn = lambda n: [f"p{n}", f"n{n}0", f"n{n}1", f"n{n}2", f"r{n}", f"n{n}9"]
    # Starts at a prompt: the line after the reply above it stays with that reply.
    assert page(2) == (turn(3), True, False)
    assert page(2, before="p3") == (turn(2), True, False)
    # Starts at a reply: every line about it comes too.
    assert page(3) == (turn(2)[1:] + turn(3), True, False)
    assert page(3, before="n20") == (turn(1) + ["p2"], True, False)
    assert page(2, after="n09") == (turn(1), False, True)
    assert page(50) == (turn(0) + turn(1) + turn(2) + turn(3), False, False)
    # Opened at one message: the same rule on both sides.
    window, older, newer = history_pages._load_window_via_sql(service, "bot", "p2", 1, 1, user_id="owner")
    assert ([row["id"] for row in window], older, newer) == (turn(1)[1:] + turn(2), True, True)


@pytest.mark.parametrize("cursor", ["hidden", "summary", "m00", "nonexistent"])
def test_continuous_cursor_cannot_resolve_hidden_or_summarized_row(page_db, cursor):
    service, _, _, _ = page_db
    with pytest.raises(HTTPException) as error:
        load_history_page(service, "bot", 10, cursor, None, None, "owner")
    assert error.value.status_code == 400


@pytest.mark.parametrize("cursor", ["105", "1970-01-01T00:01:45Z", " 105 "])
def test_timestamp_formats_preserve_strict_time_boundary(page_db, cursor):
    service, _, _, _ = page_db
    page, _, _ = load_history_page(service, "bot", 50, None, cursor, None, None)
    assert page and all(row["timestamp"] > 105 for row in page)


def test_route_uses_bounded_page_and_existing_response_hydrator(page_db, monkeypatch):
    service, _, _, hydrated = page_db
    monkeypatch.setattr(history_pages, "get_service", lambda: service)
    monkeypatch.setattr(history_pages, "require_known_bot", lambda *a: None)
    monkeypatch.setattr(history_pages, "_load_sorted_visible_messages",
                        lambda *a, **kw: pytest.fail("Unbounded legacy loader must not run"))
    calls = []
    monkeypatch.setattr(history_pages, "_build_history_response",
                        lambda *a, **kw: calls.append((a, kw)) or "response")
    assert history_pages.get_history("bot", 3, "owner", None, None, None) == "response"
    args, kwargs = calls[0]
    assert len(args[3]) == 3 and len(hydrated[0]) == 3
    assert kwargs == dict(candidate_count=None, has_older=True, has_newer=False, origin_user_id="owner")


@pytest.mark.parametrize("limit", [0, -1])
def test_unlimited_legacy_contract_falls_back_without_query(page_db, limit):
    service, _, statements, _ = page_db
    assert load_history_page(service, "bot", limit, None, None, None, None) is None
    assert statements == []


def test_unavailable_engine_falls_back(monkeypatch):
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: None)
    assert load_history_page(SimpleNamespace(config=None), "bot", 10, None, None, None, None) is None
