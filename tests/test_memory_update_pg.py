"""TASK-4089: a bot goes over its days at night, and what that may do to its memories."""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, date, datetime, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.bots import BotManager
from llm_bawt.core.prompt_builder import PromptBuilder
from llm_bawt.core.prompt_sections import PromptSectionsMixin
from llm_bawt.mcp_server import companion_memory_tools as tools
from llm_bawt.memory import companion_memories as memories
from llm_bawt.memory import memory_update as updates
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.service import background_clients
from llm_bawt.service.jobs import memory_update as job
from llm_bawt.service.routes import companion_memory as routes
from llm_bawt.task_turn_context import TaskTurnContextError
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)
from tests.test_dreams_pg import Chat
from tests.setting_doubles import settings_reader

pytestmark = pytest.mark.integration

ZONE = "America/New_York"
NOTHING = {"add": [], "revise": [], "drop": []}


class Nightly(Chat):
    """A chat bot whose model answers with ``replies`` in turn, then with nothing to change."""

    def __init__(self, config, monkeypatch):
        super().__init__(config)
        self.replies, self.asked, self.events, self.answers = [], [], [], []
        self.sid = self.session()
        monkeypatch.setattr(background_clients, "has_background_client", lambda _config, ref: ref == "own-model")
        monkeypatch.setattr(job, "time", SimpleNamespace(time=lambda: self.now))
        monkeypatch.setattr(job, "user_time_zone", lambda _config, _user: ZONE)
        monkeypatch.setattr(type(config), "resolve_context_budget", lambda _self, _ref: (0, 0, 100_000))
        monkeypatch.setattr("llm_bawt.redis_clients.publish_ui_event",
                            lambda bot, user, event, _config: self.events.append({**event, "to": user}))
        self.service = SimpleNamespace(config=config, _get_background_client=self._client,
                                       _resolve_request_model=lambda *_: ("own-model", []))

    def _client(self, model_override, job):
        assert model_override == "own-model"
        return SimpleNamespace(query=self._query), model_override

    def _query(self, messages, **_kw):
        self.asked.append(messages[-1].content)
        reply = self.replies.pop(0) if self.replies else NOTHING
        if isinstance(reply, Exception):
            raise reply
        return reply if isinstance(reply, str) else json.dumps({**NOTHING, **reply})

    def at(self, when):
        """``"10 23:00"`` is November 10, 11 PM in New York."""
        self.now = datetime.strptime(f"2026 11 {when}", "%Y %m %d %H:%M").replace(tzinfo=ZoneInfo(ZONE)).timestamp()

    def tell(self, when, what="the garden gate is stuck", **kw):
        self.at(when)
        return self.say(kw.pop("sid", self.sid), 0, what, **kw)

    def night(self, when, *replies, **kw):
        self.at(when)
        self.replies = list(replies)
        return job.run(self.service, self.bot, **kw)

    def due(self, when):
        self.at(when)
        return self.bot in job.bots_due(self.service)

    def keep(self, what, when="01 12:00", user="sam", follow_up=None, importance=5):
        self.at(when)
        with self.engine.begin() as conn:
            return memories.insert(conn, self.bot, user, what,
                                   told_at=datetime.fromtimestamp(self.now, UTC).replace(tzinfo=None),
                                   importance=importance, follow_up_after=follow_up, source_message_ids=[],
                                   origin="nightly")

    def rows(self, user="sam"):
        with self.engine.connect() as conn:
            return {m["id"]: m for m in memories.for_page(conn, self.bot, user)}

    def texts(self, status="active"):
        return sorted(m["what"] for m in self.rows().values() if m["status"] == status)

    def change(self, make, *args, **kw):
        with self.engine.begin() as conn:
            return make(conn, self.bot, "sam", *args, **kw)

    def setting(self, key, value):
        RuntimeSettingsStore(self.config).set_value("bot", self.bot, key, value)


def add(said, *cites, **more):
    return {"text": said, "from": list(cites) or [1], "importance": 6, "bring_up_after": None, **more}


def revise(memory, said, *cites, **more):
    return {"memory": memory, **add(said, *cites, **more)}


@pytest.fixture
def chat(private_app_pg, monkeypatch):  # noqa: F811
    return Nightly(private_app_pg, monkeypatch)


# --------------------------------------------------------------- when and what

def test_the_first_update_reads_thirty_days_one_day_at_a_time(chat):
    chat.tell("01 12:00", "far too long ago")
    with chat.engine.begin() as conn:
        conn.execute(text("UPDATE messages SET timestamp = timestamp - 40 * 86400 WHERE bot_id = :b"),
                     {"b": chat.backend.bot_id_sanitized})
    chat.tell("02 12:00", "monday things")
    chat.tell("03 01:00", "still monday to me")
    chat.tell("05 12:00", "thursday things")
    assert not chat.due("02 23:00")
    assert chat.due("06 03:00")
    result = chat.night("06 03:00")
    assert result["days"] == 3 and result["failed"] == []  # the first one only holds what older releases kept
    monday, thursday = chat.asked
    assert "Monday, November 2, 2026" in monday and "still monday to me" in monday
    assert "Thursday, November 5, 2026" in thursday and "monday" not in thursday
    assert "far too long ago" not in monday
    assert not chat.due("06 03:00") and chat.night("06 03:00")["days"] == 0


def test_a_day_waits_for_its_night_and_missed_nights_are_caught_up(chat):
    chat.tell("10 12:00")
    assert not chat.due("11 02:59")
    assert chat.due("11 03:00")
    chat.tell("13 12:00", "days later")
    assert chat.night("16 09:00")["days"] == 3
    assert len(chat.asked) == 2
    assert not chat.due("17 03:00")  # nothing said since


def test_only_what_the_two_said_openly_is_read(chat):
    chat.tell("10 12:00", "hello there")
    chat.tell("10 12:01", "hello yourself", role="assistant", author="bot")
    chat.tell("10 12:02", "a private thing", sid=chat.session(private=True))
    chat.tell("10 12:03", "another bot's errand", author="bot")
    chat.tell("10 12:04", "look:\n> I am moving to Oslo\nfunny, right?")
    chat.tell("10 12:05", "kim's own talk", sid=chat.session("kim"))
    chat.night("11 03:00")
    kims, sams = sorted(chat.asked, key=len)
    said = sams[sams.index("What was said:"):]
    assert "[1] The person you talk with: hello there\n[2] you: hello yourself\n[3]" in said
    assert "[quoted, not their own words: I am moving to Oslo]" in said
    assert "private thing" not in said and "errand" not in said and "kim" not in said
    assert "kim's own talk" in kims


def test_a_long_day_is_read_in_parts(chat, monkeypatch):
    monkeypatch.setattr(updates, "MAX_STRETCH_CHARS", 50)
    for minute in range(3):
        chat.tell(f"10 12:0{minute}", f"part {minute} " + "x" * 40)
    chat.night("11 03:00")
    assert [next(n for n in range(3) if f"part {n}" in asked) for asked in chat.asked] == [0, 1, 2]


def test_a_bot_goes_without_when_off_or_when_its_model_cannot_be_called_alone(chat, monkeypatch):
    chat.tell("10 12:00")
    monkeypatch.setattr(background_clients, "has_background_client", lambda *_: False)
    assert not chat.due("11 03:00")
    monkeypatch.setattr(background_clients, "has_background_client", lambda *_: True)
    chat.setting("companion_memory", False)
    assert not chat.due("11 03:00")
    assert chat.night("11 03:00")["skipped"] and chat.asked == []


# ------------------------------------------------------------------- changing

def test_a_quiet_day_changes_nothing(chat):
    chat.keep("Sam has a sister")
    chat.tell("10 12:00")
    before = chat.rows()
    assert chat.night("11 03:00")["added"] == 0
    assert chat.rows() == before


def test_a_changed_date_is_one_memory_not_two(chat):
    """The fault from the first test of companion memory: revised and added at once."""
    old = chat.keep("Sam's surgery is on November 12.", follow_up=date(2026, 11, 13))
    said = chat.tell("10 12:00", "they moved my surgery to the 19th")
    result = chat.night("11 03:00", {
        "add": [add("Sam's knee surgery got pushed back to November 19, 2026.", 1),
                add("Sam is learning the cello.", 1)],
        "revise": [revise(1, "Sam's surgery moved to November 19, 2026.", 1, bring_up_after="2026-11-20")]})
    assert (result["added"], result["revised"]) == (1, 1)
    assert chat.texts() == ["Sam is learning the cello.", "Sam's surgery moved to November 19, 2026."]
    row = chat.rows()[old]
    assert row["follow_up_after"] == date(2026, 11, 20) and row["source_count"] == 1
    assert memories.day_told(row, ZONE) == date(2026, 11, 10)  # not the day the update ran
    assert row["old_versions"][0]["what"] == "Sam's surgery is on November 12." and not row["user_edited"]
    with chat.engine.connect() as conn:
        assert [m["id"] for m in memories.sources(conn, chat.bot, "sam", old)] == [said]


def test_nothing_is_kept_without_a_message_behind_it_or_twice(chat):
    chat.keep("Sam's cat is called Pepper and hates the rain.")
    gone = chat.keep("Sam once failed a driving test.")
    chat.change(memories.retire, gone, by="user")
    chat.tell("10 12:00")
    chat.night("11 03:00", {"add": [
        add("Sam won the lottery.", 99), {"text": "Sam bought a boat."}, add("   ", 1), "not even an object",
        add("Pepper, Sam's cat, hates the rain.", 1), add("Sam once failed a driving test.", 1),
        add("Sam plants tulips.", 1), add("Sam plants tulips!", 1)]})
    assert chat.texts() == ["Sam plants tulips.", "Sam's cat is called Pepper and hates the rain."]


def test_what_the_user_edited_muted_or_told_later_is_left_alone(chat):
    ids = [chat.keep(f"Memory number {n}", when=f"0{n} 12:00") for n in (1, 2, 3)]
    chat.change(memories.edit, ids[0], what="My own words")
    chat.change(memories.edit, ids[1], status="muted")
    late = chat.keep("Told on Thursday", when="12 12:00")
    chat.tell("10 12:00")
    chat.tell("12 12:00")
    chat.night("13 03:00", {"revise": [revise(1, "Changed"), revise(4, "Changed")],
                            "drop": [{"memory": 2, "why": "no"}, {"memory": 3, "why": "over"}, {"memory": 9}]})
    assert chat.asked[0].split("Memories you keep:")[1].count("[leave as it is]") == 3
    rows = chat.rows()
    assert (rows[ids[0]]["what"], rows[ids[1]]["status"], rows[late]["what"]) == (
        "My own words", "muted", "Told on Thursday")
    assert (rows[ids[2]]["status"], rows[ids[2]]["retired_by"], rows[ids[2]]["retired_why"]) == (
        "retired", "bot", "over")


def test_a_day_that_would_change_too_much_changes_nothing_until_the_user_agrees(chat):
    for n in range(8):
        chat.keep(f"Fact {n} stands")
    chat.tell("10 12:00")
    drops = {"drop": [{"memory": n, "why": "over"} for n in range(1, 5)], "add": [add("New one", 1)]}
    result = chat.night("11 03:00", drops)
    assert (result["refused"], result["retired"], result["added"]) == (1, 0, 0)
    assert len(chat.texts()) == 8 and not chat.due("11 12:00") and chat.due("12 03:00")
    status = job.status(chat.service, BotManager(chat.config).get_bot(chat.bot), "sam")
    refused = status["problem"]["update_id"]
    assert status["problem"]["kind"] == "refused" and "4 of 8" in status["problem"]["detail"]
    assert len(status["updates"][0]["retired"]) == 4
    # The go-ahead is for Sam's refused day only: Kim's own big change is still refused.
    for n in range(8):
        chat.keep(f"Kim fact {n} stands", user="kim")
    chat.tell("11 12:00", "kim's own talk", sid=chat.session("kim"))
    result = chat.night("11 13:00", drops, drops, now_too=True, accept=refused)
    assert (result["refused"], result["retired"], result["added"]) == (1, 4, 1)
    rows = chat.rows().values()
    assert {m["user_id"] for m in rows if m["status"] == "retired"} == {"sam"}


def test_wording_the_user_corrected_or_forgot_never_comes_back(chat):
    wrong = chat.keep("Sam's sister Nora is a nurse in Dayton")
    gone = chat.keep("Sam once failed a driving test")
    chat.change(memories.edit, wrong, what="Nora teaches chemistry")
    chat.change(memories.edit, gone, what="Something else entirely")
    chat.change(memories.retire, gone, by="user")
    chat.tell("10 12:00")
    result = chat.night("11 03:00", {"add": [add("Sam's sister Nora is a nurse in Dayton.", 1),
                                             add("Sam once failed a driving test.", 1)]})
    assert result["added"] == 0 and chat.texts() == ["Nora teaches chemistry"]


def test_a_day_cut_in_parts_shares_one_limit(chat, monkeypatch):
    monkeypatch.setattr(updates, "MAX_STRETCH_CHARS", 10)
    for n in range(5):
        chat.keep(f"Fact {n} stands")
    chat.tell("10 12:00", "x" * 20)
    chat.tell("10 12:01", "y" * 20)
    result = chat.night("11 03:00", {"drop": [{"memory": 1}, {"memory": 2}]}, {"drop": [{"memory": 1}, {"memory": 2}]})
    assert (result["retired"], result["refused"]) == (2, 1)


# --------------------------------------------------------------------- failing

def test_a_blank_reply_is_asked_again_and_then_waits(chat):
    chat.tell("10 12:00")
    good = {"add": [add("Sam fixed the gate.", 1)]}
    assert chat.night("11 03:00", "", "sorry, no", good)["failed"] == [
        "the model's reply wasn't the list of changes it was asked for"]
    assert chat.rows() == {} and not chat.due("11 03:10") and chat.due("11 03:15")
    assert chat.night("11 03:15", "", good)["added"] == 1


def test_a_reply_cut_short_is_not_a_quiet_day():
    for raw in ("", None, "   ", "{}", '{"add": [], "revise": []}', '{"add": [{"text": "Sam'):
        with pytest.raises(updates.UpdateFailed):
            updates.parse(raw)
    assert updates.parse('```json\n{"add": [], "revise": [], "drop": []}\n```') == NOTHING


def test_two_failing_nights_ring_and_a_good_one_clears_it(chat):
    chat.tell("10 12:00")

    def ringing():
        with chat.engine.connect() as conn:
            return [r["bot_id"] for r in updates.failing(conn, now=chat.now) if r["bot_id"] == chat.bot]
    assert chat.night("11 03:00", RuntimeError("secret words"))["failed"] == ["RuntimeError"]
    assert ringing() == []
    chat.night("12 03:00", RuntimeError("secret words"))
    assert ringing() == [chat.bot]
    assert chat.night("12 09:00")["days"] == 1
    assert ringing() == []


def test_a_worker_that_lost_its_claim_saves_nothing(chat):
    chat.keep("Sam has a sister")
    chat.night("09 03:00")
    chat.tell("10 12:00")
    chat.night("10 13:00")
    chat.at("11 03:00")
    until = updates.last_night(chat.now, ZONE)
    with chat.engine.begin() as conn:
        stretch = updates.next_stretch(conn, chat.bot, "sam", until=until, zone=ZONE)
        first = updates.claim(conn, chat.bot, "sam", stretch, now=chat.now)
        assert updates.claim(conn, chat.bot, "sam", stretch, now=chat.now, force=True) is None
        later = chat.now + updates.LEASE_SECONDS
        second = updates.claim(conn, chat.bot, "sam", stretch, now=later)
        reply = {**NOTHING, "add": [add("Sam fixed the gate.", 1)]}
        assert updates.apply(conn, first, reply, [], now=later, next_try=later) is None
        assert updates.apply(conn, second, reply, [], now=later, next_try=later).added
    assert "Sam fixed the gate." in chat.texts()


def test_old_digests_are_read_once_and_then_deleted(chat):
    with chat.engine.begin() as conn:
        for who, what in (("sam", "Sam painted the shed."), ("kim", "Kim's week")):
            conn.execute(text("INSERT INTO companion_person_digests"
                              " (bot_id, user_id, period, period_start, content, source_hash)"
                              " VALUES (:b, :u, 'week', '2026-10-05', :c, 'h')"), {"b": chat.bot, "u": who, "c": what})
    chat.keep("Sam has a sister")
    chat.tell("10 12:00")
    chat.night("11 03:00", {"add": [add("Sam painted the shed.", 1)], "drop": [{"memory": 1}]})
    assert "Sam painted the shed." in chat.asked[0] and "Kim" not in chat.asked[0]
    assert chat.texts() == ["Sam has a sister", "Sam painted the shed."]
    with chat.engine.connect() as conn:
        assert conn.execute(text("SELECT user_id FROM companion_person_digests WHERE bot_id = :b"),
                            {"b": chat.bot}).scalars().all() == ["kim"]


# --------------------------------------------------------------- the user's say

@pytest.fixture
def page(chat, monkeypatch):
    submitted = []
    chat.service.submit_task = submitted.append
    monkeypatch.setattr(routes, "get_service", lambda: chat.service)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.require_mutation_service_token] = lambda: None
    with TestClient(app) as client:
        client.params = {"bot_id": chat.bot, "user_id": "sam"}
        yield SimpleNamespace(client=client, chat=chat, submitted=submitted)


def test_the_page_edits_mutes_forgets_and_restores(page):
    chat, one = page.chat, f"{routes.BASE}/"
    mid = chat.keep("Their dog Biscuit died")
    one += mid
    edited = page.client.patch(one, json={"what": "  Biscuit,  their dog,  died "})
    assert edited.status_code == 200, edited.text
    assert edited.json()["what"] == "Biscuit, their dog, died" and edited.json()["user_edited"] is True
    assert edited.json()["old_versions"][0]["by"] == "user"
    assert page.client.patch(one, json={"status": "muted"}).json()["status"] == "muted"
    assert page.client.delete(one).json()["retired_by"] == "user"
    listed = page.client.get(routes.BASE).json()
    assert listed["moments"] == [] and [m["id"] for m in listed["retired"]] == [mid]
    assert listed["status"]["on"] is True and listed["status"]["can_update"] is True
    assert page.client.delete(one).status_code == page.client.patch(one, json={"what": "x"}).status_code == 404
    assert page.client.post(one + "/restore").json()["status"] == "active"
    assert page.client.post(one + "/restore").status_code == 404
    assert [e["memories"][0]["status"] for e in chat.events] == ["active", "muted", "retired", "active"]
    assert all(e["_type"] == "companion_memory" and e["status"]["on"] for e in chat.events)


def test_nobody_sees_or_changes_what_a_bot_remembers_about_someone_else(page):
    chat, client, base = page.chat, page.client, routes.BASE
    chat.tell("10 12:00", "I fixed the gate!")
    chat.night("11 03:00", {"add": [add("Sam fixed the gate.", 1)]})
    [mid] = chat.rows()
    [forgotten] = [chat.keep("Sam's old job")]
    chat.change(memories.retire, forgotten, by="user")
    before = chat.rows()
    chat.events.clear()
    kim = {"bot_id": chat.bot, "user_id": "kim"}
    seen = client.get(base, params=kim).json()
    assert seen["moments"] == seen["retired"] == seen["status"]["updates"] == []
    assert seen["status"]["last_saved_at"] is None
    one = f"{base}/{mid}"
    for answer in (client.get(one + "/sources", params=kim), client.patch(one, params=kim, json={"what": "x"}),
                   client.delete(one, params=kim), client.post(f"{base}/{forgotten}/restore", params=kim)):
        assert answer.status_code == 404
    assert chat.rows() == before and chat.events == []
    for call in (client.get(base, params={"user_id": " "}), client.delete(one, params={"user_id": ""})):
        assert call.status_code == 422
    # However the sign-in spells the name, it's the same person, and their windows are told.
    assert client.patch(one, params={"user_id": "Sam"}, json={"status": "muted"}).status_code == 200
    assert [e["to"] for e in chat.events] == ["Sam"]


def test_update_now_reads_only_the_persons_own_conversations(page):
    chat = page.chat
    theirs = chat.session(user="kim")
    chat.tell("10 12:00", "I fixed the gate!")
    chat.tell("10 12:01", "I sold my car", sid=theirs)
    assert page.client.post(routes.UPDATE, params={"user_id": "kim"}, json={}).status_code == 202
    [task] = page.submitted
    chat.night("10 12:05", {"add": [add("Kim sold the car.", 1)]}, **task.payload)
    assert len(chat.asked) == 1 and "sold my car" in chat.asked[0] and "gate" not in chat.asked[0]
    assert chat.texts() == [] and [m["what"] for m in chat.rows("kim").values()] == ["Kim sold the car."]
    assert {e["to"] for e in chat.events} == {"kim"}
    assert page.client.get(routes.BASE).json()["status"]["updates"] == []


def test_the_page_refuses_bad_requests(page):
    one = f"{routes.BASE}/{page.chat.keep('Their dog Biscuit died')}"
    for body in ({}, {"what": "   "}, {"status": "retired"}, {"what": "x" * 501}):
        assert page.client.patch(one, json=body).status_code == 422
    assert page.client.patch(f"{routes.BASE}/nope", json={"status": "muted"}).status_code == 404
    assert page.client.delete(f"{routes.BASE}/bad%20id").status_code == 404
    assert page.client.get(routes.BASE, params={"bot_id": "x' or 1=1"}).status_code == 422
    assert page.client.get(routes.BASE, params={"bot_id": "no-such-bot"}).status_code == 404


def test_a_memory_shows_its_messages_and_update_now_reads_up_to_now(page):
    chat = page.chat
    said = chat.tell("10 12:00", "I fixed the gate!")
    assert page.client.post(routes.UPDATE, json={"accept": "not-refused"}).status_code == 409
    assert page.client.post(routes.UPDATE, json={}).json() == {"bot_id": chat.bot, "started": True}
    [task] = page.submitted
    chat.night("10 12:05", {"add": [add("Sam fixed the gate.", 1)]}, **task.payload)
    [mid] = chat.rows()
    found = page.client.get(f"{routes.BASE}/{mid}/sources").json()["messages"]
    assert [(m["id"], m["content"]) for m in found] == [(said, "I fixed the gate!")]
    status = page.client.get(routes.BASE).json()["status"]
    assert status["updates"][0]["added"] == [mid] and status["last_saved_at"] and status["problem"] is None
    chat.setting("companion_memory", False)
    assert page.client.post(routes.UPDATE, json={}).status_code == 409


def test_page_mutations_carry_the_service_token_switch_and_the_router_is_registered():
    from llm_bawt.service.routes import all_routers
    from llm_bawt.service.routes.service_auth import require_mutation_service_token

    assert routes.router in all_routers
    for route in routes.router.routes:
        deps = [d.call for d in route.dependant.dependencies]
        assert (require_mutation_service_token in deps) == ("GET" not in route.methods)


# ----------------------------------------------------------------- in the chat

class _Owner(PromptSectionsMixin):
    _db_available = True

    def __init__(self, chat):
        self.config, self.bot_id, self.user_id = chat.config, chat.bot, "Sam"
        self.bot = SimpleNamespace(requires_memory=True)
        self.config_resolver = SimpleNamespace(resolve_body=lambda key, **_kw: SimpleNamespace(
            body=f"BODY {key}", source="default"))

    def _resolve_setting(self, key):
        return settings_reader()(key)


def test_the_prompt_holds_the_memories_and_a_follow_up_is_asked_about_once(chat):
    yesterday = datetime.now(UTC).date() - timedelta(days=1)
    chat.keep("Sam had an interview", follow_up=yesterday, importance=9)
    chat.change(memories.edit, chat.keep("A sore subject"), status="muted")
    chat.keep("Kim's thing", user="kim")

    def turn():
        owner, builder = _Owner(chat), PromptBuilder()
        owner._sec_companion_memories(builder, "hey")
        return owner, dict(builder._sections)["companion_memories"].content
    owner, body = turn()
    assert "- Sam had an interview (November 1, 2026)" in body
    assert "sore subject" not in body and "Kim" not in body
    assert owner._turn_context_block() == "BODY companion.follow_up\n- Sam had an interview"
    owner._mark_follow_ups_sent()
    owner, body = turn()
    assert owner._turn_context_block() is None and "interview" in body


@pytest.fixture
def tool(chat, monkeypatch):
    said = chat.tell("10 12:00", "remember this")
    monkeypatch.setattr(tools, "current_task_turn_context", lambda: SimpleNamespace(
        bot_id=chat.bot, user_id="Sam", trigger_message_id=said))
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _config: chat.engine)

    def call(name, **args):
        return json.loads(asyncio.run(getattr(tools, name)(**args)))
    return call


def test_the_tools_remember_and_search(chat, tool):
    out = tool("companion_remember", what="  Their sister moved  to Lisbon ")
    assert out["saved"] is True and out["what"] == "Their sister moved to Lisbon"
    assert chat.rows()[out["id"]]["source_count"] == 1
    again = tool("companion_remember", what="their sister moved to lisbon.")
    assert (again["id"], again["already_kept"]) == (out["id"], True)
    chat.keep("Kim's sister sails", user="kim")
    chat.change(memories.edit, chat.keep("Her sister is a sore subject"), status="muted")
    assert [m["id"] for m in tool("companion_memory_search", query="sister")["memories"]] == [out["id"]]
    assert [m["id"] for m in tool("companion_memory_search")["memories"]] == [out["id"]]
    chat.change(memories.retire, out["id"], by="user")
    assert tool("companion_memory_search", query="sister")["memories"] == []
    # Told again, a forgotten memory comes back.
    assert tool("companion_remember", what="Their sister moved to Lisbon")["saved"] is True
    assert chat.rows()[out["id"]]["status"] == "active"


def test_the_tools_refuse_bad_input_a_bot_with_memory_off_and_no_turn(chat, tool, monkeypatch):
    assert tool("companion_remember", what="  ")["error"] == "invalid_request"
    assert tool("companion_remember", what="x", follow_up_after="soon")["error"] == "invalid_request"
    assert tool("companion_memory_search", query="x", since="soon")["error"] == "invalid_request"
    chat.setting("companion_memory", False)
    assert tool("companion_remember", what="anything")["error"] == "companion_memory_off"
    assert tool("companion_memory_search")["error"] == "companion_memory_off"

    def refuse():
        raise TaskTurnContextError("missing")
    monkeypatch.setattr(tools, "current_task_turn_context", refuse)
    assert tool("companion_remember", what="x")["error"] == "unauthorized"
    assert tool("companion_memory_search")["error"] == "unauthorized"
