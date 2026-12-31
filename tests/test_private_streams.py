"""TASK-4038: a private session's text leaves Redis however the session ends."""

import asyncio
import json
from contextlib import aclosing
from types import SimpleNamespace

import fakeredis
import pytest
from fastapi import HTTPException
from redis.exceptions import ConnectionError as RedisDown

from agent_bridge.consumer_group import GroupReader
from agent_bridge.events import AgentEvent, AgentEventKind
from agent_bridge.subscriber import RedisSubscriber
from agent_bridge.ui_stream import UiStreamReader
from llm_bawt.sessions import persistence as sp
from llm_bawt.sessions import private_streams as ps
from tests.service_stub import ServiceStub
from tests.support.turn_context import turn_context

MARKER = "hush-marker"
EVENTS = "events:bot:user"


@pytest.fixture
def redis(monkeypatch):
    server = fakeredis.FakeServer()

    def connect(config=None):
        return fakeredis.FakeRedis(server=server, decode_responses=True)

    now = [0.0]
    monkeypatch.setattr(ps, "app_redis", connect)
    monkeypatch.setattr(sp, "_lookup_private", lambda sid: sid.startswith("priv"))
    monkeypatch.setattr(sp, "PRIVATE_HISTORY", sp.PrivateHistoryStore(clock=lambda: now[0]))
    monkeypatch.setattr(sp, "_publish_command", lambda *a: None)
    sp._private_cache.clear()
    sp._turn_sinks.clear()
    ps._unsaved.clear()
    client = connect()
    client.server, client.now = server, now
    yield client
    sp._private_cache.clear()
    sp._turn_sinks.clear()
    ps._unsaved.clear()


def say(redis, turn, text=MARKER, **event):
    event = {"_type": "text_delta", "turn_id": turn, "text": text, **event}
    return redis.xadd(EVENTS, {"payload": json.dumps(event)})


def run_entry(redis, request_id, kind=AgentEventKind.ASSISTANT_DELTA, text=MARKER):
    event = AgentEvent(event_id="e", session_key="k", run_id=request_id, kind=kind, origin="system", text=text)
    return redis.xadd(f"agent:run:{request_id}", {"payload": json.dumps(event.to_dict())})


def start(redis, turn="t1", session="priv-1"):
    sp.bind_turn_for_session(turn, session, "bot", "user")
    ps.note_run(f"run-{turn}", session, turn)
    say(redis, turn, _type="turn_start")
    say(redis, turn)
    run_entry(redis, f"run-{turn}")
    redis.xadd(f"agent:run:run-{turn}", {"done": "1"})


def dump(redis):
    out = []
    for key in redis.keys("*"):
        kind = redis.type(key)
        out.append(key + repr(redis.xrange(key) if kind == "stream" else redis.hgetall(key)))
    return "\n".join(out)


def _explicit(redis):
    sp.end_private_session("priv-1", "bot")


def _left(redis):
    sp.bind_turn_for_session("t2", "ordinary", "bot", "user")


def _idle(redis):
    redis.now[0] += sp.PRIVATE_IDLE_SECONDS + 1
    ps.sweep_quietly()


def _restart(redis):
    sp.PRIVATE_HISTORY = sp.PrivateHistoryStore()
    ps.sweep_quietly()


@pytest.mark.parametrize("end", [_explicit, _left, _idle, _restart])
def test_every_ending_removes_the_text_and_leaves_other_sessions(redis, end):
    other = say(redis, "ordinary-turn", "kept")
    start(redis)
    last = say(redis, "ordinary-turn", "kept too")
    ps.sweep_quietly()
    assert dump(redis).count(MARKER) == 3  # still open: everything is there

    end(redis)

    assert MARKER not in dump(redis)
    assert [entry for entry, _ in redis.xrange(EVENTS)] == [other, last]
    assert [fields for _, fields in redis.xrange("agent:run:run-t1")] == [{"done": "1"}]


def test_text_written_after_the_end_goes_at_the_next_sweep(redis):
    start(redis)
    _explicit(redis)
    say(redis, "t1")
    run_entry(redis, "run-t1")
    bare = {name: None for name in sp.PRIVATE_COMPLETION_FIELDS}
    kept = say(redis, "t1", **{**bare, "_type": "turn_complete", "turn_id": "t1", "response_text": "",
                               "error_text": sp.PRIVATE_REPLY_LOST, "text": None})
    # ``say`` always adds a text field, which a bare completion never has.
    assert ps.sweep() == 3 and kept
    bare.update(_type="turn_complete", turn_id="t1", response_text="", error_text=sp.PRIVATE_REPLY_LOST)
    redis.xadd(EVENTS, {"payload": json.dumps(bare)})
    assert ps.sweep() == 0
    assert redis.xlen(EVENTS) == 1  # it ends the turn in open windows
    assert MARKER not in dump(redis)


def test_a_reopened_session_keeps_its_new_turn(redis):
    start(redis)
    _left(redis)
    start(redis, "t3")
    ps.sweep()
    assert dump(redis).count(MARKER) == 3
    _explicit(redis)
    assert MARKER not in dump(redis)


def test_an_ended_turn_is_forgotten_after_a_day(redis):
    start(redis)
    _explicit(redis)
    assert redis.hlen(ps.REGISTRY) == 2
    import time

    ps.sweep(clock=lambda: time.time() + ps.KEEP_S + 60)
    assert redis.hlen(ps.REGISTRY) == 0


def test_a_redis_outage_is_made_up_for(redis, monkeypatch):
    connect = ps.app_redis

    def down(config=None):
        raise RedisDown("down")

    monkeypatch.setattr(ps, "app_redis", down)
    sp.bind_turn_for_session("t1", "priv-1", "bot", "user")
    say(redis, "t1")
    _explicit(redis)  # nothing can be deleted yet, and ending still works
    assert MARKER in dump(redis)
    monkeypatch.setattr(ps, "app_redis", connect)
    ps.sweep_quietly()
    assert MARKER not in dump(redis)


def turn_worker(publish, turn="t1"):
    from llm_bawt.service.turn_stream_publish import TurnStreamPublishMixin

    worker = TurnStreamPublishMixin()
    worker.ctx = turn_context(redis_sub=SimpleNamespace(publish_tool_event=publish), turn_log_id=turn)
    return worker


def test_a_private_turn_says_so_on_its_events_and_rows(redis, monkeypatch):
    """TASK-4075: a window shows them only in that conversation."""
    from datetime import datetime, timezone

    from llm_bawt.service.routes import turn_logs as route

    sent = []

    async def publish(bot, user, event):
        sent.append(event)

    async def scenario():
        for turn in ("t1", "ordinary-turn"):
            await turn_worker(publish, turn)._publish_unified({"_type": "text_delta", "turn_id": turn})

    start(redis)
    asyncio.run(scenario())
    marked = {"private": True, "session_id": "priv-1"}
    assert sent == [{"_type": "text_delta", "turn_id": "t1", **marked},
                    {"_type": "text_delta", "turn_id": "ordinary-turn"}]

    rows = {turn: SimpleNamespace(
        id=turn, created_at=datetime.now(timezone.utc), request_id=None, path="/", stream=True, model=None,
        bot_id="bot", user_id="user", status="streaming", latency_ms=None, user_prompt=None, response_text=None,
        error_text=None, request_json=None, ended_at=None) for turn in ("t1", "ordinary-turn")}
    monkeypatch.setattr(route, "get_service", lambda: ServiceStub(config=None))
    monkeypatch.setattr(route, "get_turn_log_store", lambda: SimpleNamespace(
        engine=object(), get_turn=rows.get, list_turns=lambda **_: (list(rows.values()), 2),
        changed_files_summaries_for_turns=lambda _ids: {}))
    for name, empty in (("_live_tool_call_counts", {}), ("_in_flight_steer_caps", {}), ("_live_tool_calls", []),
                        ("_turn_responses", {}), ("_turn_workers", {}), ("_turn_egress", [])):
        monkeypatch.setattr(route, name, lambda *_args, _empty=empty: _empty)
    listed = route.list_turn_logs(
        bot_id=None, user_id=None, model=None, request_id=None, status=None,
        active_only=True, stream=None, has_tools=None, since_hours=168, limit=100, offset=0).turns
    for found in (listed, [route.get_turn_log(turn) for turn in rows]):
        assert [(row.private, row.session_id) for row in found] == [(True, "priv-1"), (False, None)]

    # TASK-4084: a reload gets the reply so far, for the turn's own user only.
    sp.persistence_for_turn("t1").store_partial("t1", {"response_text": MARKER, "reasoning": "why"})
    mine = route.get_turn_log("t1", signed_in="user")
    assert (mine.response, mine.reasoning) == (MARKER, "why")
    assert route.get_turn_log("t1").response is None
    for turn in rows:  # TASK-4204: another person's turn, private or not, isn't there at all.
        with pytest.raises(HTTPException) as refused:
            route.get_turn_log(turn, signed_in="someone-else")
        assert refused.value.status_code == 404
    sp.PRIVATE_HISTORY.end("priv-1")
    assert route.get_turn_log("t1", signed_in="user").response is None


def test_a_reload_gets_the_open_conversation_back(redis, monkeypatch):
    """TASK-4084: from app memory, for its own user, until it ends."""
    from llm_bawt.service.routes import history_page_query, history_pages

    monkeypatch.setattr(history_pages, "get_service", lambda: ServiceStub(config=None))
    monkeypatch.setattr(history_pages, "require_known_bot", lambda *_: None)
    monkeypatch.setattr(history_pages, "_hydrate_window_authors", lambda rows, _bot: rows)
    monkeypatch.setattr(history_page_query, "load_history_page", lambda *_: ([], False, False))
    monkeypatch.setattr(history_pages, "_build_history_response", lambda *args, **flags: (
        [(row["id"], row["content"]) for row in args[3]], flags["has_older"]))

    def read(session="priv-1", signed_in="user", limit=50, before=None):
        return history_pages.get_history("bot", limit, "user", before, None, session, signed_in)

    start(redis)
    sink = sp.persistence_for_turn("t1")
    for number, role in enumerate(("user", "system", "assistant", "user")):
        sink.add_memory_message(None, role, f"{MARKER} {number}", message_id=f"m{number}", turn_id="t1")
    said = [(f"m{number}", f"{MARKER} {number}") for number in (0, 2, 3)]
    assert read() == (said, False)
    assert read(limit=2) == (said[1:], True)
    assert read(limit=2, before="m2") == (said[:1], False)
    for other in ({"signed_in": "someone-else"}, {"signed_in": None}, {"session": None}):
        assert read(**other) == ([], False)
    sp.PRIVATE_HISTORY.end("priv-1")
    assert read() == ([], False)


def test_a_reload_puts_narrators_lines_back_in_their_reply(redis, monkeypatch):
    """TASK-5128: no database row says where they go, and they don't use up the page."""
    from llm_bawt.calls import live_voice
    from llm_bawt.service.routes import history_pages

    shown = []
    service = ServiceStub(config=None, get_memory_client=lambda *_: object(), _turn_log_store=SimpleNamespace(engine=None))
    monkeypatch.setattr(history_pages, "get_service", lambda: service)
    monkeypatch.setattr(history_pages, "require_known_bot", lambda *_: None)
    monkeypatch.setattr(history_pages, "_hydrate_window_authors", lambda rows, _bot: rows)
    monkeypatch.setattr("llm_bawt.sessions.session_events.publish_call_line",
                        lambda _bot, _user, message, **_: shown.append(message))
    start(redis)
    sp.bind_turn_for_session(live_voice.call_turn("priv-1"), "priv-1", "bot", "user")
    sink = sp.persistence_for_turn("t1")

    def told(number, tells, written, **extra):
        live_voice.save_line(service, bot_id="bot", user_id="user", session_id="priv-1", message_id=f"lv-own-{number:028}",
                             role="assistant", content="Told", timestamp=0.0, tells=tells, written=written, **extra)

    for turn in range(2):
        sink.add_memory_message(None, "user", "Go", message_id=f"p{turn}", turn_id="t1")
        for n in range(4):
            told(turn * 10 + n, f"p{turn}", n * 5)
        sink.add_memory_message(None, "assistant", "Done", message_id=f"r{turn}", turn_id="t1")
    told(13, "p1", 99)  # a repeat doesn't move it
    live_voice.save_line(service, bot_id="bot", user_id="user", session_id="priv-1", message_id="lv-app-" + "0" * 28,
                         role="user", content="Open it", timestamp=0.0, joins=("p1", 7))

    def read(limit, before=None):
        page = history_pages.get_history("bot", limit, "user", before, None, "priv-1", "user")
        return [(m.id, m.tells_message_id, m.interrupt_source_message_id, m.interrupt_content_offset)
                for m in page.messages], page.has_older

    def turn(n):
        return [(f"p{n}", None, None, None),
                *((f"lv-own-{n * 10 + k:028}", f"p{n}", None, k * 5) for k in range(4)), (f"r{n}", None, None, None)]

    asked = ("lv-app-" + "0" * 28, None, "p1", 7)
    assert read(3) == ([*turn(1), asked], True)
    assert read(3, before="p1") == (turn(0), False)
    assert shown[-2]["interrupt_content_offset"] == 15


def test_only_the_web_server_can_say_who_is_signed_in(monkeypatch):
    """TASK-4084: naming the owner is not enough, over real HTTP and API keys."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.api_auth import keys
    from llm_bawt.api_auth.middleware import ApiAuthMiddleware, Principal
    from llm_bawt.service.routes import history_pages, turn_logs

    monkeypatch.setattr(history_pages, "get_service", lambda: ServiceStub(config=None))
    monkeypatch.setattr(history_pages, "require_known_bot", lambda *_: None)
    seen = []
    monkeypatch.setattr(history_pages, "_open_private_messages", lambda _bot, _session, user: seen.append(user) or [])
    row = SimpleNamespace(id="t1", user_id="user", request_json=None, response_text=None)
    monkeypatch.setattr(turn_logs, "get_service", lambda: ServiceStub(config=None))
    monkeypatch.setattr(turn_logs, "get_turn_log_store", lambda: SimpleNamespace(engine=object(), get_turn=lambda _id: row))
    monkeypatch.setattr(turn_logs, "_live_tool_calls", lambda *_: [])
    asked = []

    class Reached(Exception):
        pass

    def partial(_turn):
        asked.append(True)
        raise Reached

    monkeypatch.setattr(turn_logs, "persistence_for_turn", partial)
    root = lambda: b"r" * 32  # noqa: E731
    bot = lambda headers: Principal("bot:al", "bot") if b"x-bot" in headers else None  # noqa: E731

    def reads(mode, headers):
        app = FastAPI()
        app.include_router(history_pages.read_router)
        app.include_router(turn_logs.router)
        app.add_middleware(ApiAuthMiddleware, checkers=[bot], root=root, resolver=SimpleNamespace(
            mode=lambda: mode, denylist=lambda: ()))
        client = TestClient(app, raise_server_exceptions=False)
        seen.clear(), asked.clear()
        client.get("/v1/history", params={"bot_id": "bot", "session_id": "priv-1", "user_id": "user"}, headers=headers)
        client.get("/v1/turn-logs/t1", params={"user_id": "user"}, headers=headers)
        return seen == ["user"], bool(asked)

    web = {"X-LLM-Bawt-Key": keys.header_value("bawthub-web", root=root)}
    voice = {"X-LLM-Bawt-Key": keys.header_value("bawthub-voice", root=root)}
    named = {"X-BawtHub-User": "user"}
    assert reads("enforce", {**web, **named}) == (True, True)
    assert reads("log", {**web, **named}) == (True, True)
    for mode, headers in (("off", named), ("off", {**web, **named}), ("log", named), ("enforce", web),
                          ("enforce", {**voice, **named}), ("enforce", {**web, **named, "x-bot": "1"}),
                          ("enforce", {**web, "X-BawtHub-User": "someone-else"})):
        assert reads(mode, headers) == (False, False), (mode, sorted(headers))


def test_an_unlisted_private_turn_writes_nothing(redis, monkeypatch):
    """Its text would outlive the only record that it must be deleted."""
    connect = ps.app_redis

    def down(config=None):
        raise RedisDown("down")

    async def publish(bot, user, event):
        say(redis, event["turn_id"])

    async def scenario():
        sp.bind_turn_for_session("t1", "priv-1", "bot", "user")
        await turn_worker(publish)._publish_unified({"turn_id": "t1"})
        await turn_worker(publish, "ordinary-turn")._publish_unified({"turn_id": "ordinary-turn"})
        assert redis.xlen(EVENTS) == 1  # only the ordinary turn's
        with pytest.raises(ps.NotListed):
            ps.note_run("run-t1", "priv-1", "t1")
        ps.note_run("run-t1", "priv-1", "t1", resumed=True)
        monkeypatch.setattr(ps, "app_redis", connect)
        await turn_worker(publish)._publish_unified({"turn_id": "t1"})  # lists itself first
        assert redis.xlen(EVENTS) == 2 and redis.hexists(ps.REGISTRY, "turn:t1")

    monkeypatch.setattr(ps, "app_redis", down)
    asyncio.run(scenario())


def test_a_write_the_session_end_overtook_is_removed(redis):
    """One write is in flight and one waits for its turn when the session ends
    and is swept; neither may leave its text behind."""

    async def scenario():
        sending, go_on = asyncio.Event(), asyncio.Event()
        written = []

        async def publish(bot, user, event):
            sending.set()
            await go_on.wait()
            say(redis, "t1")
            written.append(event["n"])

        sp.bind_turn_for_session("t1", "priv-1", "bot", "user")
        worker = turn_worker(publish)
        first = asyncio.create_task(worker._publish_unified({"n": 1}))
        await sending.wait()
        second = asyncio.create_task(worker._publish_unified({"n": 2}))
        await asyncio.sleep(0)
        await asyncio.to_thread(_explicit, redis)
        go_on.set()
        await asyncio.gather(first, second)
        assert written == [1]  # the waiting one was never sent

    asyncio.run(scenario())
    assert MARKER not in dump(redis)


def test_a_running_turn_publishes_nothing_once_its_session_ended(redis):
    sent = []

    async def publish(bot, user, event):
        sent.append(event["n"])

    async def scenario():
        worker = turn_worker(publish)
        sp.bind_turn_for_session("t1", "priv-1", "bot", "user")
        await worker._publish_unified({"n": 1})
        sp.PRIVATE_HISTORY.end("priv-1")
        await worker._publish_unified({"n": 2})
        worker.ctx.turn_log_id = "ordinary-turn"
        await worker._publish_unified({"n": 3})

    asyncio.run(scenario())
    assert sent == [1, 3]


@pytest.mark.parametrize("private", [True, False])
def test_a_private_runs_entries_are_deleted_as_they_are_read(redis, private):
    run_entry(redis, "r", AgentEventKind.RUN_ACCEPTED, None)
    for _ in range(3):
        run_entry(redis, "r")
    redis.xadd("agent:run:r", {"done": "1", "request_id": "r"})

    async def read():
        sub = object.__new__(RedisSubscriber)
        sub._redis = fakeredis.FakeAsyncRedis(server=redis.server, decode_responses=True)
        extra = {"forget_read": True} if private else {}
        return [event.text async for event in sub.subscribe_run("r", timeout_s=5, **extra)]

    assert asyncio.run(read()).count(MARKER) == 3  # the reader still gets all of it
    assert redis.xlen("agent:run:r") == (2 if private else 5)
    assert (MARKER in dump(redis)) is not private


def test_a_window_that_was_away_is_told_it_missed_something(redis, monkeypatch):
    """Deleted entries can't be replayed, so the window has to refresh."""
    monkeypatch.setattr("agent_bridge.ui_stream.READ_BLOCK_MS", 20)  # an idle read ends each verdict

    async def verdict(resume):
        client = fakeredis.FakeAsyncRedis(server=redis.server, decode_responses=True)
        reader = UiStreamReader(client, "window", [EVENTS])
        await reader.claim({EVENTS: resume}, replay_verdict=True)
        covered = None
        async with aclosing(reader.events(timeout_s=5)) as events:
            async for event in events:
                if event is None:  # read to the end, so the window's position moved on
                    return covered
                if event.get("_type") == "_since_replay":
                    covered = event["covered"]

    seen = say(redis, "ordinary-turn", "kept")
    asyncio.run(verdict(seen))  # stores this window's cursor
    assert asyncio.run(verdict(seen)) is True
    start(redis)
    _explicit(redis)
    assert asyncio.run(verdict(seen)) is False
    last = say(redis, "ordinary-turn", "after")
    asyncio.run(verdict(last))
    assert asyncio.run(verdict(last)) is True


def test_a_deleted_bots_streams_are_not_brought_back(redis, monkeypatch):
    from llm_bawt import bot_reference_sweep
    from llm_bawt.bot_reference_sweep import clear_redis_streams

    monkeypatch.setattr(bot_reference_sweep, "app_redis", ps.app_redis)
    # What Redis 7 answers when XREADGROUP names a deleted stream; fakeredis words it differently.
    monkeypatch.setattr(fakeredis._msgs, "XGROUP_KEY_NOT_FOUND_MSG",
                        "NOGROUP No such key 'events:gone:user' or consumer group 'persist:tools' "
                        "in XREADGROUP with GROUP option")

    redis.xadd("events:gone:user", {"payload": "{}"})
    redis.xadd("events:gone-not:user", {"payload": "{}"})
    run_entry(redis, "gone-run")

    async def scenario():
        client = fakeredis.FakeAsyncRedis(server=redis.server, decode_responses=True)
        reader = GroupReader(client, "persist:tools", "w", [], initial_id="0", recreate_streams=False)
        await reader.follow(["events:gone:user", "events:gone-not:user"])
        await reader.read(count=10, block=1)
        assert clear_redis_streams("gone", run_ids=["gone-run"]) == 2
        await reader.read(count=10, block=1)
        assert reader.streams == ["events:gone-not:user"]
        entry = redis.xadd("events:gone-not:user", {"payload": "{}"})
        return entry, await reader.read(count=10, block=1)

    entry, results = asyncio.run(scenario())
    assert results[0][1][0][0] == entry
    assert redis.keys("events:gone:*") == [] and not redis.exists("agent:run:gone-run")
