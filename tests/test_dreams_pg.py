"""TASK-4061: one dream per quiet stretch, readable as a dream, never as talk."""

from __future__ import annotations

import json
import uuid
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import text

from llm_bawt.bots import invalidate_bots_cache
from llm_bawt.memory import dreams
from llm_bawt.memory.postgresql import PostgreSQLMemoryBackend
from llm_bawt.runtime_settings import BotProfileStore, RuntimeSettingsStore
from llm_bawt.service import background_clients
from llm_bawt.service.jobs import dreams as job
from llm_bawt.user_time_zone import spoken_time
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = pytest.mark.integration

DAY = 86400
QUIET = 6 * 3600


class Chat:
    """One bot with a hyphenated slug, so its partition key differs."""

    def __init__(self, config):
        self.config = config
        self.bot = f"dreamer-{uuid.uuid4().hex[:12]}"
        BotProfileStore(config).upsert({"slug": self.bot, "name": self.bot, "system_prompt": "You are wry."})
        invalidate_bots_cache()
        self.backend = PostgreSQLMemoryBackend(config, bot_id=self.bot)
        self.engine = self.backend.engine
        self.now = datetime(2026, 11, 10, 3, tzinfo=ZoneInfo("America/New_York")).timestamp()

    def session(self, user="sam", private=False):
        sid = str(uuid.uuid4())
        with self.engine.begin() as conn:
            conn.execute(text("INSERT INTO sessions (id, bot_id, user_id, status, is_private)"
                              " VALUES (:i, :b, :u, 'archived', :p)"),
                         {"i": sid, "b": self.bot, "u": user, "p": private})
        return sid

    def say(self, sid, ago, content="the garden gate is stuck again", role="user", author="user"):
        mid = uuid.uuid4().hex
        with self.engine.begin() as conn:
            conn.execute(text("INSERT INTO messages (bot_id, id, role, content, session_id, timestamp,"
                              " author_entity_type, author_entity_id) VALUES (:b, :i, :r, :c, :s, :t, :k, 'x')"),
                         {"b": self.backend.bot_id_sanitized, "i": mid, "r": role, "c": content, "s": sid,
                          "t": self.now - ago, "k": author})
        return mid

    def summarize(self, sid, ago, *covers):
        """A summary of the messages ``covers``, dated ``ago`` like its last one."""
        mid = self.say(sid, ago, "we talked", role="summary", author=None)
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE messages SET summary_metadata = CAST(:m AS jsonb) WHERE id = :i"),
                         {"i": mid, "m": json.dumps({"message_ids": list(covers)})})
        return mid

    def due(self, now=None):
        with self.engine.connect() as conn:
            return dreams.quiet_users(conn, self.bot, quiet_seconds=QUIET, now=now or self.now)

    def claim(self, last, now=None):
        with self.engine.begin() as conn:
            return dreams.claim(conn, self.bot, last, now=now or self.now)

    def publish(self, held, now=None, **over):
        with self.engine.begin() as conn:
            return dreams.publish(conn, held, now=now or self.now, **{
                "content": "I carry a gate.", "gist": "I carried a gate.",
                "recipe": {"shape": "one scene"}, **over})

    def dream(self, now=None):
        [last] = self.due(now)
        held = self.claim(last, now)
        assert self.publish(held, now)
        return held

    def read(self, **kw):
        with self.engine.connect() as conn:
            return dreams.for_context(conn, self.bot, "sam", **kw)


@pytest.fixture
def chat(private_app_pg):  # noqa: F811
    return Chat(private_app_pg)


def test_one_dream_per_quiet_stretch(chat):
    sid = chat.session()
    chat.say(sid, 5 * 3600)
    assert chat.due() == []
    chat.say(sid, 60, role="assistant", author="bot")  # the bot's own talk doesn't restart the clock
    later = chat.now + 2 * 3600
    chat.dream(later)
    assert chat.due(later + 90 * DAY) == []
    chat.say(sid, -3 * 3600)
    assert chat.due(chat.now + 4 * 3600) == []
    assert len(chat.due(chat.now + 10 * 3600)) == 1


def test_private_talk_and_other_bots_do_not_count_as_the_user(chat):
    sid = chat.session()
    chat.say(chat.session(private=True), 10 * 3600)
    chat.say(sid, 9 * 3600, author="bot")
    assert chat.due() == []


def test_a_claim_has_one_holder_until_its_lease_runs_out(chat):
    chat.say(chat.session(), 8 * 3600)
    [last] = chat.due()
    first = chat.claim(last)
    assert first and chat.claim(last) is None and chat.due() == []
    after = chat.now + dreams.LEASE_SECONDS + 1
    second = chat.claim(chat.due(after)[0], after)
    assert second.attempts == 2
    assert not chat.publish(first, after)
    assert chat.publish(second, after)


def test_failures_back_off_and_then_stop(chat):
    chat.say(chat.session(), 8 * 3600)
    now, waits = chat.now, []
    for _ in range(dreams.MAX_ATTEMPTS):
        held = chat.claim(chat.due(now)[0], now)
        with chat.engine.begin() as conn:
            dreams.give_up(conn, held, "no", now=now)
        assert chat.due(now + 60) == []
        waits.append(dreams.RETRY_BASE_SECONDS * 2 ** (held.attempts - 1))
        now += waits[-1]
    assert waits == sorted(set(waits))
    assert chat.due(now + 365 * DAY) == []


def test_a_user_who_comes_back_mid_dream_ends_it(chat):
    sid = chat.session()
    chat.say(sid, 8 * 3600)
    held = chat.claim(chat.due()[0])
    chat.say(sid, -5)
    assert not chat.publish(held, chat.now + 10)
    assert chat.read() == []


def test_a_dream_shows_only_while_the_message_before_it_is_there(chat):
    chat.say(chat.session(), 8 * 3600)
    held = chat.dream()
    assert [d.content for d in chat.read()] == ["I carry a gate."]
    with chat.engine.begin() as conn:
        assert not dreams.any_dream(conn, chat.bot, "kim")
        conn.execute(text("DELETE FROM messages WHERE id = :i"), {"i": held.anchor_message_id})
        assert not dreams.any_dream(conn, chat.bot, "sam")


def test_its_line_goes_to_the_summary_of_the_talk_that_followed(chat):
    sid = chat.session()
    before = chat.say(sid, 8 * 3600)
    chat.summarize(sid, 8 * 3600, before)
    chat.dream()
    assert chat.read()[0].summary_id is None
    back, later = chat.say(sid, -3600), chat.say(sid, -7200)
    assert chat.read()[0].summary_id is None
    chat.summarize(sid, -7200, later)
    assert chat.read()[0].summary_id is None
    wanted = chat.summarize(sid, -3600, back)
    assert chat.read()[0].summary_id == wanted


def test_another_threads_summary_does_not_take_its_line(chat):
    here, there = chat.session(), chat.session()
    old = chat.say(there, 9 * 3600)
    chat.say(here, 8 * 3600)
    chat.dream()
    # ``there`` was underway before the dream and is summarized first.
    reply = chat.say(there, -60, role="assistant", author="bot")
    chat.summarize(there, -60, old, reply)
    assert chat.read()[0].summary_id is None
    elsewhere = chat.say(there, -600)
    back = chat.say(here, -3600)
    chat.summarize(there, -600, elsewhere)
    assert chat.read()[0].summary_id is None
    wanted = chat.summarize(here, -3600, back)
    assert chat.read()[0].summary_id == wanted


def test_a_thread_never_reopened_leaves_its_line_where_the_user_came_back(chat):
    chat.say(chat.session(), 8 * 3600)
    chat.dream()
    fresh = chat.session()
    wanted = chat.summarize(fresh, -60, chat.say(fresh, -60))
    assert chat.read()[0].summary_id == wanted


def test_wiping_a_source_message_wipes_the_dream(chat):
    sid = chat.session()
    chat.say(sid, 8 * 3600)
    held = chat.claim(chat.due()[0])
    chat.publish(held, recipe={"source_message_ids": ["told-1"]})
    with chat.engine.begin() as conn:
        assert dreams.wipe_for_messages(conn, [chat.bot], ["else"]) == 0
        assert dreams.wipe_for_messages(conn, [chat.bot], ["told-1"]) == 1


def test_wiping_follows_a_dream_through_every_later_one_it_reached(chat):
    def night(after, **recipe):
        chat.say(sid, -after)
        held = chat.claim(chat.due(chat.now + after + QUIET)[0], chat.now + after + QUIET)
        assert chat.publish(held, chat.now + after + QUIET, recipe=recipe)
        return held.id

    sid = chat.session()
    first = night(0, source_message_ids=["told-1"])
    second = night(DAY, source_message_ids=["told-2"], recent_dream_ids=[first])
    night(2 * DAY, source_message_ids=["told-3"], recent_dream_ids=[second])
    kept = night(3 * DAY, source_message_ids=["told-4"], recent_dream_ids=[])
    with chat.engine.begin() as conn:
        assert dreams.wipe_for_messages(conn, [chat.bot], ["told-1"]) == 3
    assert [d.id for d in chat.read()] == [kept]


def _service(chat, reply):
    calls = []

    def query(**kw):
        calls.append(kw)
        return reply(kw["messages"][-1].content)

    def client(model_override, job, bot_id):
        calls.append(model_override)
        return SimpleNamespace(query=query), model_override

    return SimpleNamespace(config=chat.config, _get_background_client=client,
                           _resolve_request_model=lambda *_: ("own-model", [])), calls


@pytest.fixture
def quiet_chat(chat, monkeypatch):
    """A bot nobody touched the Dreams setting of, whose user has gone quiet."""
    _tell_time(chat, monkeypatch)
    chat.say(chat.session(), 8 * 3600)
    return chat


def _tell_time(chat, monkeypatch, zone="America/New_York"):
    """The job reads ``chat.now`` as the time, and everyone lives in ``zone``."""
    monkeypatch.setattr(background_clients, "has_background_client", lambda _config, ref: ref == "own-model")
    monkeypatch.setattr(job, "time", SimpleNamespace(time=lambda: chat.now))
    monkeypatch.setattr(job, "user_time_zone", lambda _config, _user: zone)


def _setting(chat, value, scope="bot"):
    RuntimeSettingsStore(chat.config).set_value(scope, chat.bot if scope == "bot" else "*", "dreams", value)


def test_the_job_dreams_once_on_the_bots_own_model(quiet_chat):
    chat = quiet_chat
    old = chat.say(chat.session(), 60 * DAY, "we repaired the old accordion in May")
    chat.say(chat.session(private=True), 9 * 3600, "nobody may ever hear about this one")
    chat.say(chat.session("kim"), 2 * DAY, "kim talks about a different garden")  # too long ago for a dream
    chat.summarize(chat.session(), 50 * DAY, old)
    service, calls = _service(chat, lambda _: "I hold a gate.")
    assert job.run_dreams(service, chat.bot)["dreamed"] == 1
    assert {c for c in calls if isinstance(c, str)} == {"own-model"}
    asked = [c["messages"] for c in calls if isinstance(c, dict)]
    assert len(asked) == 2 and all(m[0].content == "You are wry." for m in asked)
    carried = "\n".join(m.content for m in asked[0][1:-1])
    assert "the garden gate is stuck again" in carried and "accordion" in carried
    assert "nobody may ever" not in carried and "kim" not in carried
    assert all(set(c) == {"messages", "plaintext_output", "stream", "max_tokens", "temperature"}
               for c in calls if isinstance(c, dict))
    assert chat.read()[0].content == "I hold a gate."
    assert job.run_dreams(service, chat.bot)["dreamed"] == 0
    with chat.engine.begin() as conn:  # the message behind the summary, whatever became of the summary
        assert dreams.wipe_for_messages(conn, [chat.bot], [old]) == 1


@pytest.mark.parametrize("wiped", ["message", "summary", "dream"])
def test_a_dream_is_not_saved_once_something_it_was_made_with_is_wiped(quiet_chat, wiped):
    chat = quiet_chat
    before = chat.claim({"id": "long-ago", "user_id": "sam", "session_id": chat.session(), "at": chat.now - 3 * DAY},
                        chat.now - 3 * DAY)
    assert before is not None
    with chat.engine.begin() as conn:
        conn.execute(text("UPDATE bot_dreams SET status = 'done', content = 'x', gist = 'x', recipe = '{}'"
                          " WHERE id = :i"), {"i": before.id})
    older = chat.say(chat.session(), 9 * 3600, "the kettle whistles twice")
    summary = chat.summarize(chat.session(), 50 * DAY, chat.say(chat.session(), 60 * DAY, "the accordion"))
    table, gone = {"message": ("messages", older), "summary": ("messages", summary),
                   "dream": ("bot_dreams", before.id)}[wiped]

    def wipe_meanwhile(_prompt):
        with chat.engine.begin() as conn:
            conn.execute(text(f"DELETE FROM {table} WHERE id = :i"), {"i": gone})
        return "I hold a gate."

    result = job.run_dreams(_service(chat, wipe_meanwhile)[0], chat.bot)
    assert result["dreamed"] == 0 and result["failed"] == ["something it was dreamed with is gone"]
    assert chat.read() == []


class Nights:
    """Talk and dreams at times on New York's clock: ``"10 23:00"`` is November 10, 11 PM."""

    def __init__(self, chat, monkeypatch):
        _tell_time(chat, monkeypatch)
        self.chat, self.sid = chat, chat.session()
        self.service, _ = _service(chat, lambda _: "I hold a gate.")

    def at(self, when):
        self.chat.now = datetime.strptime(f"2026 11 {when}", "%Y %m %d %H:%M").replace(
            tzinfo=ZoneInfo("America/New_York")).timestamp()

    def say(self, when):
        self.at(when)
        self.chat.say(self.sid, 0)

    def dreams(self, when):
        self.at(when)
        owed = self.chat.bot in job.bots_owed_a_dream(self.service)
        dreamed = job.run_dreams(self.service, self.chat.bot)["dreamed"]
        assert owed == bool(dreamed)
        return dreamed


@pytest.fixture
def nights(chat, monkeypatch):
    return Nights(chat, monkeypatch)


def test_a_dream_comes_at_night_and_only_after_a_day_with_talk(nights):
    nights.say("10 09:00")
    assert [nights.dreams(t) for t in ("10 16:41", "10 23:59", "11 01:59", "11 02:00")] == [0, 0, 0, 1]
    assert [nights.dreams(t) for t in ("11 05:00", "11 16:00", "12 02:00")] == [0, 0, 0]
    nights.say("12 12:00")
    assert nights.dreams("13 02:00") == 1


def test_someone_silent_since_the_night_before_gets_none(nights):
    nights.say("10 01:59")
    assert nights.dreams("11 02:00") == 0


def test_a_late_chat_dreams_once_it_stops_and_only_once_that_night(nights):
    nights.say("11 01:55")
    assert nights.dreams("11 02:00") == 0
    nights.say("11 02:10")
    assert [nights.dreams(t) for t in ("11 02:39", "11 02:40")] == [0, 1]
    nights.say("11 03:00")
    assert nights.dreams("11 04:00") == 0
    # What they said after that dream is talk for the next night.
    assert nights.dreams("12 02:00") == 1


def test_a_missed_night_is_caught_up_before_six_or_skipped(nights):
    nights.say("10 20:00")
    assert nights.dreams("11 06:00") == 0
    assert nights.dreams("12 02:00") == 0
    nights.say("12 20:00")
    assert nights.dreams("13 05:59") == 1


def test_nobody_dreams_where_the_time_is_unknown(quiet_chat, monkeypatch):
    _tell_time(quiet_chat, monkeypatch, zone=None)
    service, _ = _service(quiet_chat, lambda _: "x")
    assert quiet_chat.bot not in job.bots_owed_a_dream(service)


@pytest.mark.parametrize("zone,day,starts", [
    ("America/New_York", (2026, 3, 8), "07:00"),  # 2 AM is skipped: the clock jumps to 3
    ("America/New_York", (2026, 11, 1), "07:00"),
    ("Europe/Berlin", (2026, 10, 25), "00:00"),  # 2 AM comes twice: the first
    ("Asia/Tokyo", (2026, 3, 8), "17:00"),
])
def test_a_clock_change_moves_no_night(zone, day, starts):
    tz = ZoneInfo(zone)
    start = datetime(*day, 2, tzinfo=tz).timestamp()
    assert datetime.fromtimestamp(start, UTC).strftime("%H:%M") == starts
    assert job._night(start - 1, zone) is None
    assert job._night(start, zone) == (
        (datetime(*day, 2, tzinfo=tz) - timedelta(days=1)).timestamp(), start)
    assert job._night(datetime(*day, 6, tzinfo=tz).timestamp(), zone) is None


def test_a_model_that_cannot_be_called_alone_means_no_dream(quiet_chat):
    service, _ = _service(quiet_chat, lambda _: "")
    service._get_background_client = lambda **_: (None, None)
    result = job.run_dreams(service, quiet_chat.bot)
    assert result["dreamed"] == 0 and "own-model" in result["error"]
    assert quiet_chat.read() == []


def test_a_bot_dreams_unless_told_not_to(quiet_chat):
    service, _ = _service(quiet_chat, lambda _: "x")
    assert quiet_chat.bot in job.bots_owed_a_dream(service)
    _setting(quiet_chat, False)
    assert quiet_chat.bot not in job.bots_owed_a_dream(service)


def test_a_bot_whose_model_cannot_dream_is_left_alone(quiet_chat, monkeypatch):
    service, calls = _service(quiet_chat, lambda _: "x")
    service._resolve_request_model = lambda *_: ("subscription-model", [])
    assert quiet_chat.bot not in job.bots_owed_a_dream(service)

    def no_model(*_):
        raise ValueError("no model")

    service._resolve_request_model = no_model
    assert quiet_chat.bot not in job.bots_owed_a_dream(service)
    assert calls == []
    with quiet_chat.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM bot_dreams WHERE bot_id = :b"),
                            {"b": quiet_chat.bot}).scalar_one() == 0


def test_a_bot_with_dreams_off_never_dreams(quiet_chat):
    chat = quiet_chat
    _setting(chat, False)
    service, calls = _service(chat, lambda _: "x")
    assert job.run_dreams(service, chat.bot)["skipped"] and calls == []


def test_an_opened_thread_keeps_its_own_dreams_and_other_threads_lines(chat, monkeypatch):
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
    from llm_bawt.models.message import Message
    from llm_bawt.memory.history import HistoryManager

    monkeypatch.setattr("llm_bawt.memory.history.user_time_zone", lambda _config, user: {"sam": "Asia/Tokyo"}[user])
    here, there = chat.session(), chat.session()
    chat.say(there, 40 * 3600)
    elsewhere = chat.dream(chat.now - 30 * 3600)
    line = chat.summarize(there, 20 * 3600, chat.say(there, 20 * 3600))
    chat.say(here, 18 * 3600)
    mine = chat.dream(chat.now - 9 * 3600)

    def held(session_id, messages=()):
        manager = HistoryManager.__new__(HistoryManager)
        manager._db_backend = PostgreSQLShortTermManager(chat.config, chat.bot)
        manager.config, manager.user_id, manager.bot_id = chat.config, "sam", chat.bot
        manager._loaded_thread, manager.messages = (session_id, None), list(messages)
        dreams = manager._dreams()
        assert all(d.when == spoken_time(datetime.fromtimestamp(d.at, UTC), "Asia/Tokyo") for d in dreams)
        return [(d.id, d.summary_id) for d in dreams]

    summary = Message("summary", "we talked about the shed", chat.now - 20 * 3600, db_id=line, session_id=there)
    everything = [(elsewhere.id, line), (mine.id, None)]
    assert held(None) == everything
    assert held(here) == [(mine.id, None)]
    assert held(here, [summary]) == everything


def test_a_dream_on_request_is_told_and_leaves_no_trace(nights):
    chat = nights.chat
    _setting(chat, False)  # asked for, so the nightly setting doesn't matter
    nights.say("10 20:00")
    service, calls = _service(chat, lambda _: f"I hold gate {len(calls)}.")
    told = [job.dream_on_request(service, chat.bot, "sam")["dream"] for _ in range(3)]
    assert len(set(told)) == 3
    with chat.engine.connect() as conn:
        assert not dreams.any_dream(conn, chat.bot, "sam")
        assert conn.execute(text("SELECT count(*) FROM bot_dreams WHERE bot_id = :b"), {"b": chat.bot}).scalar() == 0
    assert chat.read() == []
    _setting(chat, True)
    assert nights.dreams("11 02:00") == 1


def test_a_bot_that_cannot_be_called_alone_is_given_the_prompt(quiet_chat):
    service, calls = _service(quiet_chat, lambda _: "x")
    service._resolve_request_model = lambda *_: ("subscription-model", [])
    prompt = job.dream_on_request(service, quiet_chat.bot, "sam")["prompt"]
    assert "you are asleep" in prompt and "{" not in prompt
    assert calls == []


def test_the_tool_lists_and_reads_night_dreams_newest_first(chat, monkeypatch):
    from llm_bawt.mcp_server import dream_tools

    monkeypatch.setattr("llm_bawt.utils.config.Config", lambda: chat.config)
    monkeypatch.setattr("llm_bawt.user_time_zone.user_time_zone", lambda *_a, **_k: "America/New_York")
    assert dream_tools._read(chat.bot, "sam", "latest")["error"]
    sid = chat.session()
    chat.say(sid, 60 * 3600)
    old = chat.dream(chat.now - 48 * 3600)
    chat.say(sid, 30 * 3600)
    new = chat.dream()
    listed = dream_tools._read(chat.bot, "sam", None)
    assert listed["total"] == 2 and listed["dreams"][1]["id"] == old.id[:8]
    assert listed["dreams"][:1] == [{"id": new.id[:8], "gist": "I carried a gate.",
                                              "dreamed": "Tuesday, November 10, 2026 at 3:00 AM EST"}]
    assert dream_tools._read(chat.bot, "sam", "latest")["id"] == new.id[:8]
    assert dream_tools._read(chat.bot, "sam", old.id[:8])["dream"] == "I carry a gate."
    assert "error" in dream_tools._read(chat.bot, "sam", "nope")
    assert dream_tools._read(chat.bot, "kim", None) == {"total": 0, "dreams": []}
