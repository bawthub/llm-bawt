"""TASK-5072: a private conversation ends when the last page in it goes, even a page that is gone."""

import threading
import time

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.service.routes import session_presence as route
from llm_bawt.service.routes import sessions
from llm_bawt.sessions import persistence, private_presence

RELOAD = 0.2


@pytest.fixture
def chat(monkeypatch):
    """Say what a page did; ``chat.ended`` lists the conversations deleted."""
    ended = []

    class Rows:
        async def get_session(self, session_id, bot_id=None):
            status = "deleted" if session_id in ended else "archived"
            return {"id": session_id, "bot_id": "bot", "user_id": "user", "status": status}

        async def set_session_status(self, session_id, status, bot_id=None):
            ended.append(session_id)
            return True

    class Storage:
        sessions = Rows()

    async def published(*_):
        return None

    presence = private_presence.PrivatePresence(RELOAD)
    monkeypatch.setattr(private_presence, "PRIVATE_PRESENCE", presence)
    monkeypatch.setattr(route, "PRIVATE_PRESENCE", presence)
    monkeypatch.setattr(sessions, "get_storage", lambda: Storage)
    monkeypatch.setattr(sessions, "publish_session_updated", published)
    for module in (sessions, route):
        monkeypatch.setattr(module, "get_effective_bot_id", lambda bot: bot)
        monkeypatch.setattr(module, "_resolve_user", lambda user: user)
    monkeypatch.setattr(persistence, "end_private_session", lambda *_: None)
    monkeypatch.setattr(persistence, "is_private_session", lambda sid: sid.startswith("priv"))
    monkeypatch.setattr(route, "is_private_session", lambda sid: sid.startswith("priv"))
    app = FastAPI()
    app.include_router(route.router)
    app.include_router(sessions.router)
    with TestClient(app) as client:
        def say(page, state, session="priv-1", user="user", **more):
            return client.post(f"/v1/sessions/{session}/presence", params={"bot_id": "bot", "user": user},
                               json={"page": page, "state": state, **more})
        say.ended, say.client = ended, client
        yield say


def test_going_elsewhere_ends_it_at_once(chat):
    assert chat("a", "open").json()["ended"] is False
    assert chat("a", "left").json()["ended"] is True
    assert chat.ended == ["priv-1"]
    assert chat("b", "open").status_code == 410


def test_a_closed_page_ends_it_without_anyone_coming_back(chat):
    chat("a", "open")
    assert chat("a", "closing").json()["ended"] is False
    assert chat.ended == []
    time.sleep(RELOAD * 2)
    assert chat.ended == ["priv-1"]


def test_a_reload_keeps_it(chat):
    chat("a", "open")
    chat("a", "closing")
    chat("reloaded", "open")
    time.sleep(RELOAD * 2)
    assert chat.ended == []
    # And closing that one still ends it.
    chat("reloaded", "closing")
    time.sleep(RELOAD * 2)
    assert chat.ended == ["priv-1"]


def test_another_open_page_keeps_it(chat):
    chat("a", "open")
    chat("b", "open")
    assert chat("a", "left").json()["ended"] is False
    chat("a", "closing")
    time.sleep(RELOAD * 2)
    assert chat.ended == []
    assert chat("b", "left").json()["ended"] is True


def test_leaving_waits_for_another_page_that_is_reloading(chat):
    chat("a", "open")
    chat("b", "open")
    chat("b", "closing")
    assert chat("a", "left").json()["ended"] is False
    chat("b2", "open")
    time.sleep(RELOAD * 2)
    assert chat.ended == []


def test_a_page_closing_later_gets_its_own_full_wait(chat):
    chat("a", "closing")
    time.sleep(RELOAD * 0.75)
    chat("b", "closing")
    time.sleep(RELOAD * 0.5)
    assert chat.ended == []
    time.sleep(RELOAD)
    assert chat.ended == ["priv-1"]


def test_deleting_it_leaves_no_wait_behind(chat):
    chat("a", "closing")
    assert chat.client.delete("/v1/sessions/priv-1", params={"bot_id": "bot", "user": "user"}).status_code == 200
    time.sleep(RELOAD * 2)
    assert chat.ended == ["priv-1"]


def test_a_saved_conversation_and_someone_elses_are_refused(chat):
    assert chat("a", "left", session="saved-1").status_code == 409
    assert chat("a", "left", user="other").status_code == 404
    assert chat.ended == []


def test_a_page_opening_while_it_is_being_deleted_is_told_it_is_over(chat, monkeypatch):
    deleting, finish = threading.Event(), threading.Event()

    def purge(*_):
        deleting.set()
        finish.wait(5)

    monkeypatch.setattr(persistence, "end_private_session", purge)
    chat("a", "open")
    chat("a", "closing")
    assert deleting.wait(5)
    assert chat.ended == []  # the saved row still says it is live
    assert chat("reloaded", "open").status_code == 410
    finish.set()
    time.sleep(RELOAD)
    assert chat.ended == ["priv-1"]


def test_a_delete_that_failed_can_be_tried_again(chat, monkeypatch):
    def fail(*_):
        raise RuntimeError("down")

    monkeypatch.setattr(persistence, "end_private_session", fail)
    chat("a", "closing")
    time.sleep(RELOAD * 2)
    assert chat.ended == []
    monkeypatch.setattr(persistence, "end_private_session", lambda *_: None)
    assert chat("a", "left", seq=1).json()["ended"] is True


def test_leaving_keeps_it_for_a_tab_the_app_never_heard_from(chat):
    chat("a", "closing", seq=1)  # a refresh, whose wait is still running below
    chat("b", "open", seq=1)
    assert chat("b", "left", seq=2, others={"c": 2}).json() == {"session_id": "priv-1", "ended": False, "open": True}
    time.sleep(RELOAD * 2)
    assert chat.ended == []
    assert chat("c", "left", seq=3).json()["ended"] is True


def test_what_a_page_said_since_it_came_in_counts_over_what_another_saw(chat):
    chat("a", "open", seq=1)
    chat("c", "left", seq=3)
    assert chat("a", "left", seq=2, others={"c": 2}).json()["ended"] is True


def test_a_tab_that_left_and_came_back_unheard_keeps_it(chat):
    chat("a", "open", seq=1)
    chat("c", "left", seq=3)
    assert chat("a", "left", seq=2, others={"c": 5}).json()["ended"] is False


def test_an_open_that_arrives_after_its_page_left_is_ignored(chat):
    chat("b", "open", seq=1)
    chat("a", "left", seq=2)
    chat("a", "open", seq=1)
    assert chat("b", "left", seq=2).json()["ended"] is True


def test_looking_joins_nobody_and_deletes_nothing_on_the_spot(chat):
    chat("a", "open")
    assert chat("new", "look").json() == {"session_id": "priv-1", "ended": False, "open": True}
    chat("a", "closing")
    assert chat("new", "look").json()["open"] is False
    chat("a2", "open")
    time.sleep(RELOAD * 2)
    assert chat.ended == []


def test_looking_at_one_nobody_is_in_ends_it_after_the_wait(chat):
    assert chat("new", "look").json() == {"session_id": "priv-1", "ended": False, "open": False}
    time.sleep(RELOAD * 0.6)
    chat("new", "look", seq=1)  # looking again doesn't put it off
    assert chat.ended == []
    time.sleep(RELOAD)
    assert chat.ended == ["priv-1"]
