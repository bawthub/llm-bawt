"""TASK-2064: generated titles against real SQL in a private PostgreSQL cluster.

Run: pytest -m integration tests/test_generated_title_pg.py
"""
import json
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.sessions import generated_title as gt
from llm_bawt.sessions.generated_title import generate_session_title
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration


@pytest.fixture()
def engine(private_pg, private_module_db):
    engine = create_engine(private_url(private_pg, private_module_db))
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS sessions, messages"))
        conn.execute(text("CREATE TABLE sessions (id text, bot_id text, user_id text, status text, session_metadata jsonb)"))
        conn.execute(text("""CREATE TABLE messages (
            bot_id text, id text, role text, content text, timestamp float8,
            session_id text, author_entity_type text, author_entity_id text
        )"""))
    try:
        yield engine
    finally:
        engine.dispose()


def _session(engine, sid, meta, messages):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO sessions VALUES (:id,'bot-a','operator','active',CAST(:m AS jsonb))"),
                     {"id": sid, "m": json.dumps(meta)})
        for i, (mid, role, content) in enumerate(messages):
            conn.execute(text("INSERT INTO messages VALUES ('bota',:id,:role,:c,:ts,:s)"),
                         {"id": mid, "role": role, "c": content, "ts": float(i), "s": sid})


def _meta(engine, sid):
    with engine.connect() as conn:
        return conn.execute(text("SELECT session_metadata FROM sessions WHERE id=:id"), {"id": sid}).scalar_one()


class Model:
    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, request):
        self.calls.append(request)
        return SimpleNamespace(content=self.reply, model="test")


def test_first_message_gets_generated_title(engine):
    _session(engine, "s1", {}, [("c", "user", "/new"), ("m0", "user", "###"),
                                ("m1", "user", "how do I rebase onto master?")])
    model = Model('"Git rebase question."')
    assert generate_session_title(engine, "s1", "bot-a", "operator", model) == "Git rebase question"
    assert _meta(engine, "s1") == {"title": "Git rebase question", "title_source": "generated"}
    assert "how do I rebase onto master?" in model.calls[0].prompt


def test_setup_cue_does_not_generate_a_title(engine):
    _session(engine, "setup", {}, [("cue", "user", "Internal first-chat instructions")])
    with engine.begin() as conn:
        conn.execute(text("""UPDATE messages SET author_entity_type='system',
                             author_entity_id='setup-orientation' WHERE id='cue'"""))
    model = Model("Unused")
    assert generate_session_title(engine, "setup", "bot-a", "operator", model) is gt.NO_ELIGIBLE
    assert model.calls == []


def test_given_names_are_left_alone(engine):
    model = Model("Anything")
    _session(engine, "s3", {"title": "My name", "title_source": "user"}, [("m1", "user", "hello there")])
    _session(engine, "s4", {"title": "Daily brief", "title_source": "automation"}, [("m1", "user", "brief")])
    assert generate_session_title(engine, "s3", "bot-a", "operator", model) is None
    assert generate_session_title(engine, "s4", "bot-a", "operator", model) is None
    assert model.calls == []
    assert _meta(engine, "s3")["title"] == "My name"
    assert _meta(engine, "s4")["title"] == "Daily brief"


def test_rename_during_generation_wins(engine):
    _session(engine, "s5", {}, [("m1", "user", "plan a trip")])

    def renaming_model(request):
        with engine.begin() as conn:
            conn.execute(text("""UPDATE sessions SET session_metadata = session_metadata
                || '{"title": "Renamed", "title_source": "user"}'::jsonb WHERE id='s5'"""))
        return SimpleNamespace(content="Trip planning", model="test")

    assert generate_session_title(engine, "s5", "bot-a", "operator", renaming_model) is None
    assert _meta(engine, "s5") == {"title": "Renamed", "title_source": "user"}


def test_auto_copy_is_replaced_and_refusal_stores_nothing(engine):
    _session(engine, "s6", {"title": "plan a tr…", "title_source": "auto"}, [("m1", "user", "plan a trip")])
    assert generate_session_title(engine, "s6", "bot-a", "operator", Model("Trip planning")) == "Trip planning"
    _session(engine, "s7", {}, [("m1", "user", "something")])
    assert generate_session_title(engine, "s7", "bot-a", "operator", Model("I'm sorry, I can't help")) is None
    assert _meta(engine, "s7") == {}


def test_wrong_user_is_not_touched(engine):
    _session(engine, "s8", {}, [("m1", "user", "hello")])
    assert generate_session_title(engine, "s8", "bot-a", "someone-else", Model("Hello")) is None
    assert _meta(engine, "s8") == {}


def test_marker_only_session_reports_no_eligible(engine):
    _session(engine, "s9", {}, [("m0", "user", "###")])
    model = Model("Unused")
    assert generate_session_title(engine, "s9", "bot-a", "operator", model) is gt.NO_ELIGIBLE
    assert model.calls == []


class Deferred:
    """Threads that start only when the test runs them."""
    queue = []

    def __init__(self, target, args=(), **_):
        self.target, self.args = target, args

    def start(self):
        Deferred.queue.append(self)

    @classmethod
    def drain(cls):
        while cls.queue:
            t = cls.queue.pop(0)
            t.target(*t.args)


@pytest.fixture()
def scheduler(monkeypatch):
    import llm_bawt.service.dependencies as deps
    Deferred.queue = []
    monkeypatch.setattr(gt.threading, "Thread", Deferred)
    monkeypatch.setattr(deps, "_service", object())
    monkeypatch.setattr(gt, "_attempted", set())
    monkeypatch.setattr(gt, "_pending", set())
    monkeypatch.setattr(gt, "_triggers", {})
    monkeypatch.setattr(gt, "_running", set())
    real = gt.generate_session_title
    monkeypatch.setattr(gt, "generate_session_title",
                        lambda *a, **kw: real(*a, **{**kw, "complete": Model("Git rebase question")}))
    return lambda sid, mid, content: gt.schedule_session_title(
        engine_holder[0], session_id=sid, bot_id="bot-a", user_id="operator",
        message_id=mid, content=content)


engine_holder = [None]


def _add(engine, sid, mid, content, ts):
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO messages VALUES ('bota',:id,'user',:c,:ts,:s)"),
                     {"id": mid, "c": content, "ts": ts, "s": sid})


def test_eligible_write_before_marker_worker_reads(engine, scheduler):
    """Codex r2: ### worker deferred until after the real question lands."""
    engine_holder[0] = engine
    _session(engine, "s10", {}, [("q0", "user", "###")])
    scheduler("s10", "q0", "###")
    _add(engine, "s10", "q1", "How do I rebase?", 5)
    scheduler("s10", "q1", "How do I rebase?")
    Deferred.drain()
    assert _meta(engine, "s10")["title"] == "Git rebase question"


def test_eligible_write_after_marker_worker_reads(engine, scheduler, monkeypatch):
    """The question lands after the worker saw no eligible message but before it released."""
    engine_holder[0] = engine
    _session(engine, "s11", {}, [("q0", "user", "###")])
    scheduler("s11", "q0", "###")
    real = gt.generate_session_title
    state = {"first": True}

    def racing(*a, **kw):
        out = real(*a, **kw)
        if state.pop("first", False):
            _add(engine, "s11", "q1", "How do I rebase?", 5)
            scheduler("s11", "q1", "How do I rebase?")
        return out

    monkeypatch.setattr(gt, "generate_session_title", racing)
    Deferred.drain()
    assert _meta(engine, "s11")["title"] == "Git rebase question"


def test_sequential_marker_then_question(engine, scheduler):
    engine_holder[0] = engine
    _session(engine, "s12", {}, [("q0", "user", "###")])
    scheduler("s12", "q0", "###")
    Deferred.drain()
    assert gt._attempted == set()
    _add(engine, "s12", "q1", "How do I rebase?", 5)
    scheduler("s12", "q1", "How do I rebase?")
    Deferred.drain()
    assert _meta(engine, "s12")["title"] == "Git rebase question"


def test_new_message_in_old_unnamed_chat_is_not_backfilled(engine, scheduler):
    """Codex r3: a later message must not title an old chat from its history."""
    engine_holder[0] = engine
    _session(engine, "s13", {}, [("old", "user", "Old question from last month")])
    _add(engine, "s13", "new", "today's follow-up", 9)
    scheduler("s13", "new", "today's follow-up")
    Deferred.drain()
    assert _meta(engine, "s13") == {}
    assert gt._triggers == {} and gt._running == set()


def test_unrelated_first_message_is_skipped_by_generator(engine):
    _session(engine, "s14", {}, [("old", "user", "Old question")])
    model = Model("Unused")
    assert generate_session_title(engine, "s14", "bot-a", "operator", model,
                                  trigger_ids={"other"}) is gt.NOT_TRIGGERED
    assert model.calls == []


def test_stored_title_publishes_to_the_session_owner(engine, monkeypatch):
    """TASK-3174: open windows get the title from the stream, not a refetch."""
    from llm_bawt.sessions import session_events

    sent = []
    monkeypatch.setattr(session_events, "publish_title_sync",
                        lambda *args: sent.append(args))
    _session(engine, "s20", {}, [("m1", "user", "plan a trip to the coast")])
    assert generate_session_title(engine, "s20", "bot-a", None, Model("Coast trip")) == "Coast trip"
    assert sent == [("bot-a", "operator", "s20", "Coast trip", gt.TITLE_SOURCE)]
    _session(engine, "s21", {"title": "Mine", "title_source": "user"}, [("m2", "user", "hi")])
    generate_session_title(engine, "s21", "bot-a", None, Model("Other"))
    assert len(sent) == 1
