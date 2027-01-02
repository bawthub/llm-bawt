"""TASK-3893: cutting a spoken reply never loses text, and the cut can be undone."""

from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from sqlalchemy import text

from llm_bawt.memory.heard_cut import INTERRUPTION_MARK as MARK
from llm_bawt.memory.heard_cut import PENDING_CUTS, heard_segments, heard_text
from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
from llm_bawt.service.heard_reply import keep_full_reply, segments_for_page
from llm_bawt.service.routes import history_pages
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.test_turn_wipe_pg import Chat

FULL = "Hello there.\n\nThis is the **whole** reply, with a tail.\n"


def parts(segments):
    return [(s["heard"], s["text"]) for s in segments]


@pytest.mark.parametrize("offset", range(len(FULL.rstrip())))
def test_segments_join_back_to_the_exact_reply(offset):
    cut = heard_text(FULL, offset)
    segments = heard_segments(cut, FULL)
    assert "".join(s["text"] for s in segments) == FULL
    assert "".join(s["text"] for s in segments if s["heard"]).strip() == cut.removesuffix(MARK)
    assert not segments[-1]["heard"]


def test_segments_keep_text_said_after_the_cut():
    full = "One two three.\n\nAfter your note."
    assert parts(heard_segments(f"One{MARK}\n\nAfter your note.", full)) == [
        (True, "One"), (False, " two three.\n\n"), (True, "After your note.")]


@pytest.mark.parametrize("stored,full", [
    (FULL, FULL), (f"It says {MARK}", f"It says {MARK}"), ("Other" + MARK, FULL), ("Hello" + MARK, None),
    ("Hello" + MARK, ""), ("plain", FULL)])
def test_a_row_that_is_not_a_cut_of_the_log_has_no_segments(stored, full):
    assert heard_segments(stored, full) is None


@pytest.fixture
def chat(private_app_pg):  # noqa: F811
    c = Chat(private_app_pg)
    c.config = private_app_pg
    c.owner = f"sample-{uuid.uuid4().hex[:6]}"

    def reply(logged=FULL):
        mid = c.say(f"r-{uuid.uuid4().hex[:6]}", "assistant")
        tid = c.turn(None, mid)
        with c.engine.begin() as conn:
            conn.execute(text("UPDATE messages SET content = :c WHERE id = :id"), {"c": FULL, "id": mid})
            conn.execute(text("UPDATE turn_logs SET response_text = :c, user_id = :u, latency_ms = 1 WHERE id = :id"),
                         {"c": logged, "u": c.owner, "id": tid})
        return mid

    def stored(mid):
        with c.engine.connect() as conn:
            return conn.execute(text("SELECT content FROM messages WHERE id = :id"), {"id": mid}).scalar()

    c.reply, c.stored = reply, stored
    return c


@pytest.mark.integration
def test_cut_twice_then_undo_gives_the_exact_original(chat):
    mid, other = chat.reply(), chat.reply()
    first = chat.backend.truncate_message_to_heard(mid, 30)
    second = chat.backend.truncate_message_to_heard(mid, 7)
    assert first != second == chat.stored(mid) == f"Hello{MARK}"

    # What the bot is given is the heard part; the chat gets all of it.
    service = SimpleNamespace(_turn_log_store=SimpleNamespace(engine=chat.engine))
    page = [{"id": i, "role": "assistant", "content": chat.stored(i)} for i in (mid, other)]
    shown = segments_for_page(service, chat.bot, page)
    assert set(shown) == {mid} and "".join(s["text"] for s in shown[mid]) == FULL
    context = PostgreSQLShortTermManager(chat.config, bot_id=chat.bot)
    assert [m.content for m in context.get_messages() if m.db_id == mid] == [f"Hello{MARK}"]

    assert keep_full_reply(chat.engine, chat.bot, mid, "someone-else") is None
    assert chat.stored(mid) == f"Hello{MARK}"
    PENDING_CUTS.put(mid, 7)  # still held for a reply that is being saved
    for _ in range(2):
        assert keep_full_reply(chat.engine, chat.bot, mid, chat.owner) == {"content": FULL, "user_id": chat.owner}
        assert chat.stored(mid) == FULL
        assert PENDING_CUTS.take(mid) is None
    assert [m.content for m in context.get_messages() if m.db_id == mid] == [FULL]
    assert chat.stored(other) == FULL


@pytest.mark.integration
@pytest.mark.parametrize("logged", [None, "", "Something else", FULL[:20]])
def test_no_cut_when_the_log_has_no_full_copy(chat, logged):
    mid = chat.reply(logged)
    assert chat.backend.truncate_message_to_heard(mid, 7) == FULL == chat.stored(mid)
    if logged:
        assert keep_full_reply(chat.engine, chat.bot, mid, None) is None
        assert chat.stored(mid) == FULL


@pytest.mark.integration
def test_no_cut_until_the_log_is_final(chat):
    mid = chat.reply()
    with chat.engine.begin() as conn:
        conn.execute(text("UPDATE turn_logs SET latency_ms = NULL WHERE assistant_message_id = :id"), {"id": mid})
    assert chat.backend.truncate_message_to_heard(mid, 7) == FULL == chat.stored(mid)


def test_undo_route_tells_open_chats(monkeypatch):
    cached = MagicMock()
    service = MagicMock(config=None, _llm_bawt_cache={("m", "b", "sample-user"): cached})
    published = []
    monkeypatch.setattr(history_pages, "get_service", lambda: service)
    monkeypatch.setattr(history_pages, "require_known_bot", lambda *a: None)
    monkeypatch.setattr("llm_bawt.service.dependencies.get_turn_log_store", lambda: SimpleNamespace(engine=object()))
    monkeypatch.setattr(history_pages, "publish_reply_heard", lambda *a: published.append(a))
    monkeypatch.setattr(history_pages, "keep_full_reply",
                        lambda engine, bot, mid, user: {"content": FULL, "user_id": user} if mid == "m1" else None)
    assert history_pages.keep_full("m1", "b", "sample-user") == {"ok": True, "content": FULL}
    cached.invalidate_history_cache.assert_called_once_with()
    assert published == [("b", "sample-user", "m1", FULL, None)]
    with pytest.raises(history_pages.HTTPException) as missing:
        history_pages.keep_full("m2", "b", "sample-user")
    assert missing.value.status_code == 404
    assert len(published) == 1
