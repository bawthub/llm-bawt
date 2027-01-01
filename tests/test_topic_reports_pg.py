"""TASK-4073, TASK-4786: topic reports on PostgreSQL. The bot's turns are written by the tests."""
from __future__ import annotations

import json
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.delivery import user_stop_hold
from llm_bawt.delivery.store import InterBotDeliveryStore
from llm_bawt.service import first_run
from llm_bawt.service.jobs import topic_reports as job
from llm_bawt.topic_reports import gather, history, store
from llm_bawt.topic_reports.match import Event
from llm_bawt.topic_reports.sources import Story
from llm_bawt.utils.db import get_shared_engine
from llm_bawt.utils.usage_call import ROWS
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("one_connection_at_a_time")]
BOT, USER = "reporter", "sam"
USAGE = {"input_tokens": 100, "cache_read_tokens": 900, "output_tokens": 50, "total_cost_usd": 0.02,
         "turn_request_totals": {"input_tokens": 3000, "output_tokens": 200, "cache_read_tokens": 1000}}


CALL = {"input_tokens": 30, "cache_read_tokens": 10, "cache_write_tokens": 0, "output_tokens": 10, "cost_usd": 0.001}


def link(title):
    return f"https://news.example/{title.replace(' ', '-')}"


class Env:
    """One watch on space, for the bot ``reporter``."""

    def __init__(self, config):
        self.engine = get_shared_engine(config)
        self.store = InterBotDeliveryStore(config)
        self.service = SimpleNamespace(config=config, dispatcher=SimpleNamespace(
            store=self.store, wake=lambda bot: None, announce_admitted=lambda record: None))
        self.titles, self.down, self.events, self.turns = ["Station loses a cooling loop"], False, [], 0
        self.calls = [CALL]

    async def gather(self, config, topic, *, now, cadence, ask, look_for, seen_keys, seen_titles):
        for call in self.calls:
            ROWS.get().append(call)
        if self.down:
            return gather.Gathered(sources=[gather.SourceUse("brave", "Brave", "used", True, 2, 0, "Brave is down.")])
        events = [Event(Story("Example", title, "", link(title), now)) for title in self.titles]
        fresh, told = gather._unseen(events, frozenset(seen_keys), list(seen_titles))
        return gather.Gathered(fresh, told, [
            gather.SourceUse("brave", "Brave", "used", True, 3, len(events)),
            gather.SourceUse("reddit", "Reddit", "not_connected")], True)

    def sql(self, query, **values):
        with self.engine.begin() as conn:
            return conn.execute(text(query), values)

    def view(self):
        with self.engine.connect() as conn:
            return job.view(conn, BOT, USER)

    @property
    def report(self):
        return self.view()["report"]

    def due(self):
        with self.engine.begin() as conn:
            store.make_due(conn, BOT, USER, now=datetime.now(UTC))

    def ask(self):
        """The app asks for the report; the request the bot got, or None."""
        if not job.ask_for_report(self.service, BOT, USER):
            return None
        row = self.sql("SELECT d.* FROM inter_bot_deliveries d JOIN topic_reports r ON r.delivery_id = d.id"
                       " ORDER BY r.slot DESC LIMIT 1").mappings().first()
        return row and dict(row)

    def turn(self, request):
        """The bot begins on ``request``."""
        self.turns += 1
        turn = f"turn-{self.turns}"
        self.sql("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, lane, model)"
                 " VALUES (:id, now(), '/test', false, :bot, :user, 'streaming', 'main', 'big-model@example')",
                 id=turn, bot=BOT, user=USER)
        self.sql("UPDATE inter_bot_deliveries SET status = 'DELIVERED', target_turn_id = :turn, turn_id = :turn"
                 " WHERE id = :id", turn=turn, id=request["id"])
        return turn

    def end(self, turn, reply, *, status="ok", error=None, usage=USAGE):
        self.sql("UPDATE turn_logs SET status = :status, response_text = :reply, error_text = :error, ended_at = now(),"
                 " latency_ms = 8000, assistant_message_id = :message, token_usage_json = :usage WHERE id = :id",
                 id=turn, status=status, reply=reply, error=error, message=f"said-{turn}", usage=json.dumps(usage))
        return job.settle(self.service)

    def make(self, reply=None, **ending):
        """A whole report. ``reply`` tells every story it was given unless said otherwise."""
        turn = self.turn(self.ask())
        found = job.find_stories(self.service, BOT, USER, turn)
        if reply is None:
            reply = "\n".join(f"{s['n']}. {s['title']} [{s['source']}]({s['url']})" for s in found["stories"])
        self.end(turn, reply, **ending)
        return found


@pytest.fixture
def env(private_app_pg, monkeypatch):  # noqa: F811
    env = Env(private_app_pg)
    for table in ("topic_watches", "inter_bot_deliveries", "turn_logs", "utility_usage"):
        env.sql(f"DELETE FROM {table}")
    monkeypatch.setattr(job, "gather", env.gather)
    monkeypatch.setattr(job, "_calls_tools", lambda service, bot: True)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda slug: SimpleNamespace(slug=slug, name="Rowan", agent_backend="claude-code")))
    monkeypatch.setattr("llm_bawt.sessions.session_events.publish_topic_report",
                        lambda bot, user, report: env.events.append(report))
    now = datetime.now(UTC)
    # Half a day from now, so the next report's time is never near a retry or passed during a test.
    with env.engine.begin() as conn:
        store.start(conn, bot_id=BOT, user_id=USER, topic="space", local_time=f"{now + timedelta(hours=12):%H:%M}",
                    timezone="UTC", now=now)
    return env


# ---- a report is a turn of the bot ---------------------------------------------


def test_a_report_is_the_bots_own_reply_to_a_request_it_got(env):
    request = env.ask()
    assert (request["target_bot_id"], request["message_kind"]) == (BOT, "TOPIC_REPORT")
    assert request["message"].startswith("[Daily report] Space, ") and "find_stories=true" in request["message"]
    assert "cooling loop" not in request["message"], "it looks for the stories itself"
    assert env.report["status"] == "collecting" and job.settle(env.service) == 0
    turn = env.turn(request)
    found = job.find_stories(env.service, BOT, USER, turn)
    assert found["stories"][0]["url"] == link(env.titles[0]) and env.report["status"] == "writing"
    assert env.report["items"] == [], "nothing is shown as the report until the bot wrote it"
    assert job.settle(env.service) == 0
    assert env.end(turn, f"A loop failed. [Example]({link(env.titles[0])})") == 1
    report = env.report
    assert (report["status"], report["message_id"]) == ("written", f"said-{turn}")
    assert report["items"][0]["text"] == env.titles[0]
    assert [source["label"] for source in report["sources"]] == ["Brave"]
    assert env.events[-1]["report"] == report and env.view()["next_at"]
    assert env.ask() is None and env.sql("SELECT count(*) FROM messages WHERE bot_id = :b", b=BOT).scalar_one() == 0, \
        "the app itself never says a word in the chat"


@pytest.mark.parametrize("ending", [{"status": "error", "error": "The model is down."}, {"reply": "  "}])
def test_a_failed_turn_is_a_failed_report_and_is_asked_for_again(env, ending):
    env.make(**{"reply": "", **ending})
    failed = env.report
    assert (failed["status"], failed["items"], failed["message_id"]) == ("failed", [], None)
    wait = datetime.fromisoformat(env.view()["next_at"]) - datetime.now(UTC)
    assert timedelta(minutes=14) < wait <= store.RETRY
    env.due()
    env.make()
    assert (env.report["id"], env.report["status"]) == (failed["id"], "written")
    keys = env.sql("SELECT idempotency_key FROM inter_bot_deliveries ORDER BY ordinal").scalars().all()
    assert keys == [f"topic-report:{failed['id']}:1", f"topic-report:{failed['id']}:2"]


def test_a_turn_the_person_stopped_is_not_asked_for_again(env):
    env.make(reply="Half a", status="cancelled")
    assert env.report["status"] == "failed"
    shown = env.view()
    assert f"{datetime.fromisoformat(shown['next_at']):%H:%M}" == shown["local_time"]


@pytest.mark.parametrize("delivery, again", [("FAILED", True), ("CANCELLED", False)])
def test_a_request_that_never_became_a_turn_ends_the_report(env, delivery, again):
    request = env.ask()
    env.sql("UPDATE inter_bot_deliveries SET status = :status WHERE id = :id", status=delivery, id=request["id"])
    assert job.settle(env.service) == 1 and env.report["status"] == "failed"
    assert (datetime.fromisoformat(env.view()["next_at"]) - datetime.now(UTC) <= store.RETRY) is again


def test_a_request_held_after_stop_says_so_until_it_starts_or_is_cancelled(env):
    """What the page says comes from this request, not from the bot being paused."""
    env.sql("INSERT INTO bot_profiles (slug, name, description, system_prompt, requires_memory, voice_optimized, uses_tools,"
            " uses_search, uses_home_assistant, bot_type, harness, created_at, updated_at) VALUES (:bot, :bot, '', '', false,"
            " false, false, false, false, 'agent', 'claude-code', now(), now()) ON CONFLICT (slug) DO NOTHING", bot=BOT)
    request = env.ask()
    moved = lambda: job.request_moved(env.service, request["id"]) or env.events[-1]["report"]  # noqa: E731
    assert moved()["waiting"] is None, "with nothing in its way it starts at once"
    env.sql("INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, lane, model)"
            " VALUES ('chat', now(), '/test', false, :bot, :user, 'streaming', 'main', 'm')", bot=BOT, user=USER)
    assert moved()["waiting"] == {"kind": "turn_running", "gate": None, "until": None}
    env.sql("UPDATE turn_logs SET status = 'cancelled', ended_at = now() WHERE id = 'chat'")
    with env.engine.begin() as conn:
        gate = user_stop_hold.open_or_extend(conn, BOT, 300, USER)
    held = {"kind": "system_hold", "gate": "user_stop", "until": gate.expires_at.astimezone(UTC).isoformat()}
    assert moved()["waiting"] == held and env.report["waiting"] == held
    assert user_stop_hold.resume(env.engine, BOT, user_id=USER)
    env.turn(request)
    assert (moved()["status"], env.report["waiting"]) == ("collecting", None)

    env.sql("UPDATE inter_bot_deliveries SET status = 'QUEUED', turn_id = 'unstarted', target_turn_id = NULL")
    env.sql("UPDATE turn_logs SET status = 'cancelled', ended_at = now()")
    with env.engine.begin() as conn:
        user_stop_hold.open_or_extend(conn, BOT, 300, USER)
    assert moved()["waiting"]["gate"] == "user_stop"
    user_stop_hold.cancel_all(env.engine, BOT, user_id=USER)
    assert (moved()["status"], env.report["waiting"]) == ("failed", None), "it never says it is collecting"
    user_stop_hold.resume(env.engine, BOT)


def test_a_request_lost_between_the_queue_and_the_turn_ends_too(env):
    request = env.ask()
    env.sql("UPDATE inter_bot_deliveries SET status = 'DELIVERED' WHERE id = :id", id=request["id"])
    assert not job.any_due(env.service)
    env.sql("UPDATE topic_reports SET updated_at = now() - interval '1 hour'")
    assert job.any_due(env.service) and job.settle(env.service) == 1 and env.report["status"] == "failed"


def test_a_request_sent_again_after_a_restart_answers_for_the_report(env):
    first = env.ask()
    turn = env.turn(first)
    env.sql("UPDATE inter_bot_deliveries SET metadata_json = metadata_json || '{\"restart_retry_pending\": true}'"
            " WHERE id = :id", id=first["id"])
    assert env.end(turn, None, status="error", error="The app restarted.") == 0, "the resend is still coming"
    again, _ = env.store.enqueue(sender_bot_id="system", target_bot_id=BOT, message=first["message"],
                                 idempotency_key="resend", message_kind="TOPIC_REPORT", payload={}, metadata={})
    env.sql("UPDATE inter_bot_deliveries SET resent_from_id = :first WHERE id = :id", first=first["id"], id=again.id)
    turn = env.turn({"id": again.id})
    found = job.find_stories(env.service, BOT, USER, turn)
    assert env.end(turn, f"A loop failed. {found['stories'][0]['url']}") == 1 and env.report["status"] == "written"


def test_a_bot_that_cannot_call_a_tool_gets_the_stories_with_the_request(env, monkeypatch):
    monkeypatch.setattr(job, "_calls_tools", lambda service, bot: False)
    request = env.ask()
    assert link(env.titles[0]) in request["message"] and "find_stories" not in request["message"]
    turn = env.turn(request)
    assert env.end(turn, "- Station loses a cooling loop, says NASA.") == 1
    assert env.report["status"] == "written" and env.report["items"][0]["url"] == link(env.titles[0])


def test_a_bot_that_never_looked_made_no_report(env):
    env.end(env.turn(env.ask()), "Space is big, and there is always news about it.")
    assert env.report["status"] == "failed"


def test_a_crash_while_asking_leaves_no_request_and_is_tried_later(env, monkeypatch):
    monkeypatch.setattr(job, "_request", lambda *args, **kwargs: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        env.ask()
    assert env.report["status"] == "failed", "an open page stops saying it is on its way"
    assert datetime.now(UTC) < datetime.fromisoformat(env.view()["next_at"]) <= datetime.now(UTC) + store.RETRY
    assert env.sql("SELECT count(*) FROM inter_bot_deliveries").scalar_one() == 0


# ---- what counts as told -------------------------------------------------------


def test_a_reported_story_never_comes_back(env):
    env.make()
    env.due()
    found = env.make("Nothing new in space today.")
    assert found["stories"] == [] and found["already_reported"] == env.titles
    assert env.report["status"] == "nothing_new" and env.view()["previous"]["items"][0]["text"] == env.titles[0]


SEVEN = ["Alpha rocket launches", "Bravo probe lands", "Charlie crew returns", "Delta engine tested",
         "Echo telescope opens", "Foxtrot budget passes", "Golf antenna repaired"]


def test_quiet_days_offer_the_stories_left_out_once_each_then_nothing(env):
    env.titles = SEVEN
    env.make("\n".join(f"- {title} {link(title)}" for title in SEVEN[:2]))
    offered = []
    for expected in (3, 2, 0):
        env.due()
        found = env.make()["stories"]
        assert len(found) == expected and all(one["earlier"] for one in found)
        offered += [one["title"] for one in found]
    assert sorted(offered) == SEVEN[2:]


def test_a_left_out_story_stays_out_once_told_old_or_off_the_topic(env):
    env.titles = SEVEN[:4]
    env.make(f"- {SEVEN[0]} {link(SEVEN[0])}")
    with env.engine.begin() as conn:
        watch = store.get(conn, BOT, USER)
        # Another outlet's story of the same event was told since.
        conn.execute(text("INSERT INTO topic_stories (watch_id, story_key, report_id, title)"
                          " SELECT id, 'other', (SELECT id FROM topic_reports LIMIT 1), 'Bravo probe safely lands near crater'"
                          " FROM topic_watches"))
        conn.execute(text("UPDATE topic_stories SET unshown = jsonb_set(unshown, '{published}', '\"2026-01-01T00:00:00Z\"')"
                          " WHERE title = :title"), {"title": SEVEN[2]})
        since = datetime.now(UTC) - timedelta(days=3)
        assert len(store.unshown(conn, watch, since=since)) == 2
        assert store.unshown(conn, {**watch, "topic": "tech"}, since=since) == []
    env.due()
    assert [one["title"] for one in env.make()["stories"]] == [SEVEN[3]]


def test_looking_between_reports_changes_nothing(env):
    env.titles = SEVEN[:1]
    env.make()
    env.titles = SEVEN[:2]
    before = env.report
    for turn in (None, "another-turn"):
        found = job.find_stories(env.service, BOT, USER, turn)
        assert [one["title"] for one in found["stories"]] == SEVEN[1:2]
    assert env.report == before
    env.due()
    assert [one["title"] for one in env.make()["stories"]] == SEVEN[1:2], "the next report still has it"
    assert job.find_stories(env.service, BOT, "someone-else", None) is None


def test_sources_that_do_not_answer_are_never_called_no_news(env):
    env.down = True
    found = env.make("I couldn't get the news just now.")
    assert "isn't working" in found["problem"] and found["sources"]["failed"] == {"Brave": "Brave is down."}
    first = env.report
    assert (first["status"], first["missing"]) == ("no_sources", ["Brave"]) and first["message_id"]
    env.down = False
    env.due()
    env.make()
    assert (env.report["id"], env.report["status"], env.report["missing"]) == (first["id"], "written", [])


# ---- when ----------------------------------------------------------------------


def ended(env, now, status="failed"):
    """One try at ``now`` that found nothing."""
    with env.engine.begin() as conn:
        watch, report = store.begin(conn, BOT, USER, now=now)
        conn.execute(text("UPDATE topic_reports SET created_at = slot WHERE id = :id"), {"id": report["id"]})
        store.finish(conn, report["id"], status=status, now=now, again=status in store.UNANSWERED)
        return report, store.get(conn, BOT, USER)["due_at"]


@pytest.mark.parametrize("cadence, days", [("daily", 1), ("daily", 3), ("weekly", 7), ("weekly", 21)])
def test_a_late_retry_opens_one_report_for_the_time_it_crossed(env, cadence, days):
    nine = datetime(2026, 1, 5, 9, tzinfo=UTC)
    env.sql("UPDATE topic_watches SET local_time = '09:00', cadence = :cadence, updated_at = :at, due_at = :at",
            cadence=cadence, at=nine)
    first, _ = ended(env, nine)
    crossed = nine + timedelta(days=days)
    env.sql("UPDATE topic_watches SET due_at = :at", at=crossed - timedelta(minutes=30))
    late, due = ended(env, crossed + timedelta(minutes=5))
    assert late["id"] != first["id"] and late["slot"] == crossed
    assert ended(env, due)[0]["id"] == late["id"]


def test_a_failing_report_is_tried_three_times_and_then_waits_for_the_next(env):
    """Every try can cost a paid search and a turn."""
    now = seven = datetime(2026, 1, 5, 7, tzinfo=UTC)
    env.sql("UPDATE topic_watches SET local_time = '07:00', due_at = :at", at=seven)
    for day in (1, 2):
        waits = []
        while now < seven + timedelta(days=day):
            _, due = ended(env, now)
            waits.append(due - now)
            now = due
        assert waits[:2] == [timedelta(minutes=15)] * 2 and len(waits) == store.MAX_ATTEMPTS
        assert now == seven + timedelta(days=day)


def test_one_report_is_made_at_a_time_and_a_late_ending_changes_nothing(env):
    env.ask()
    env.due()
    assert env.ask() is None and not job.any_due(env.service)
    with env.engine.begin() as conn:
        report = store.latest(conn, store.get(conn, BOT, USER)["id"])["id"]
        assert store.finish(conn, report, status="written", now=datetime.now(UTC), items=[])
        assert not store.finish(conn, report, status="failed", now=datetime.now(UTC), again=True)
        assert not store.set_gathered(conn, report, gathered={"answered": True, "stories": []}, sources=[])
    assert env.report["status"] == "written" and job.any_due(env.service), "the one asked for meanwhile comes now"


def test_pausing_during_a_run_stops_the_next_one_only(env):
    request = env.ask()
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, state="paused", now=datetime.now(UTC))
    turn = env.turn(request)
    env.end(turn, None, status="error", error="down")
    assert env.report["status"] == "failed" and env.view()["next_at"] is None and not job.any_due(env.service)


def test_changes_take_effect_with_the_next_report(env):
    env.make()
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, topic="tech", local_time="18:00", now=datetime.now(UTC))
    shown = env.view()
    assert shown["topic"] == "tech" and shown["report"]["topic"] == "space"
    assert datetime.fromisoformat(shown["next_at"]).hour == 18


def test_a_topic_changed_after_the_request_is_for_the_next_report(env):
    turn = env.turn(env.ask())
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, topic="tech", now=datetime.now(UTC))
    assert job.find_stories(env.service, BOT, USER, turn)["topic"] == "Space"


def test_a_stopped_report_is_never_due(env):
    with env.engine.begin() as conn:
        assert store.due_watches(conn, datetime.now(UTC)) == [(BOT, USER)]
        store.change(conn, BOT, USER, state="stopped", now=datetime.now(UTC))
        assert store.due_watches(conn, datetime.now(UTC)) == []


def test_only_a_failed_report_is_tried_again_by_hand(env):
    def again():
        with env.engine.begin() as conn:
            store.make_due(conn, BOT, USER, now=datetime.now(UTC), only_unanswered=True)
        return job.any_due(env.service)

    env.make("", status="error", error="down")
    assert again()
    env.make()
    assert not again()


def test_made_weekly_after_todays_report_the_next_one_is_a_week_away(env):
    env.make()
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, now=datetime.now(UTC), cadence="weekly")
    assert datetime.fromisoformat(env.view()["next_at"]) > datetime.now(UTC) + timedelta(days=5)


def test_pausing_or_a_new_time_never_changes_the_topic(env):
    now = datetime.now(UTC)
    with env.engine.begin() as conn:
        for change in ({"topic": "USA Today news"}, {"state": "paused"}, {"state": "on", "local_time": "08:00"},
                       {"topic": "USA Today", "local_time": "09:00"}):
            assert store.change(conn, BOT, USER, now=now, **change)["topic"] == "USA Today"
        # Even a topic today's clean-up would shorten stays as it was saved.
        conn.execute(text("UPDATE topic_watches SET topic = 'Chess news' WHERE bot_id = :bot"), {"bot": BOT})
        for change in ({"state": "paused"}, {"state": "on"}, {"local_time": "10:00"}):
            assert store.change(conn, BOT, USER, now=now, **change)["topic"] == "Chess news"


# ---- what the request adds -----------------------------------------------------


def test_three_unopened_reports_offer_weekly_once(env):
    offers = []
    for number in range(4):
        env.titles = [f"Mission {number} reached a distinct orbit{number}"]
        env.due()
        request = env.ask()
        offers.append("once a week instead" in request["message"])
        turn = env.turn(request)
        job.find_stories(env.service, BOT, USER, turn)
        env.end(turn, link(env.titles[0]))
    env.due()
    offers.append("once a week instead" in env.ask()["message"])
    assert offers == [False, False, False, True, False]


def test_the_first_report_of_a_new_install_comes_with_a_hello_until_one_was_sent(env, monkeypatch):
    monkeypatch.setattr(first_run, "in_first_week", lambda *args: True)
    monkeypatch.setattr(first_run, "get_runtime_settings_store", lambda config: None)
    monkeypatch.setattr(first_run, "_own_model", lambda config, bot: (False, False, False))
    request = env.ask()
    assert "short hello" in request["message"] and "Then give the report." in request["message"]
    env.end(env.turn(request), None, status="error", error="down")
    env.due()
    request = env.ask()
    assert "short hello" in request["message"], "nobody has read one yet"
    turn = env.turn(request)
    job.find_stories(env.service, BOT, USER, turn)
    env.end(turn, link(env.titles[0]))
    env.due()
    assert "short hello" not in env.ask()["message"]


@pytest.mark.parametrize("small", [True, False])
def test_the_hello_with_the_first_report_ends_with_how_to_change_a_very_small_model(env, monkeypatch, small):
    monkeypatch.setattr(first_run, "in_first_week", lambda *args: True)
    monkeypatch.setattr(first_run, "get_runtime_settings_store", lambda config: None)
    monkeypatch.setattr(first_run, "_own_model", lambda config, bot: (True, small, False))
    request = env.ask()
    assert "Then give the report." in request["message"] and first_run.TOO_SMALL not in request["message"]
    assert request["metadata_json"].get("reply_ending") == (first_run.TOO_SMALL if small else None)
    env.end(env.turn(request), link(env.titles[0]))
    env.due()
    assert "reply_ending" not in env.ask()["metadata_json"], "only the hello has it"


# ---- what a report cost --------------------------------------------------------


def week(env, **more):
    with env.engine.connect() as conn:
        return history.week(conn, USER, now=datetime.now(UTC), **more)


def access(vendor, billing):
    return {"access_path": {"key": "x", "vendor": vendor, "billing_mode": billing}}


@pytest.mark.parametrize("path, kind, billing, cost", [
    (access("example", "subscription"), "notional", "subscription", None), (access("local", None), "none", "local", None),
    (access("example", "api"), "billed", "billed", 0.021), ({}, "unknown", "unknown", None)])
def test_a_report_says_what_its_turn_used_and_never_makes_up_a_price(env, path, kind, billing, cost):
    turn = env.turn(env.ask())
    job.find_stories(env.service, BOT, USER, turn)
    env.calls.append({**CALL, "input_tokens": 9000})  # looking again in the same turn searches nothing
    assert job.find_stories(env.service, BOT, USER, turn)["stories"][0]["url"] == link(env.titles[0])
    job.find_stories(env.service, BOT, USER, "another-turn")
    env.end(turn, link(env.titles[0]), usage={**USAGE, **path, "cost_kind": kind})
    (report,) = week(env)
    assert (report["turn_id"], report["message_id"], report["bot_name"]) == (turn, f"said-{turn}", BOT)
    assert report["reply"] == link(env.titles[0]) and report["stories"][0]["text"] == env.titles[0]
    assert report["usage"] == {
        "model": "big-model", "seconds": 8.0, "tokens_in": 3040, "tokens_out": 210, "cached_in": 1000,
        "billing": billing, "cost_usd": cost, "paid_searches": {"Brave": 3}}


def test_the_week_has_failed_reports_but_no_old_ones_or_other_bots(env):
    env.make("", status="error", error="The model is down.")
    (failed,) = week(env)
    assert (failed["status"], failed["reply"], failed["error"]) == ("failed", None, "The model is down.")
    assert week(env, bots={"another"}) == [] and len(week(env, bots={BOT})) == 1
    env.sql("UPDATE topic_reports SET slot = slot - interval '8 days'")
    assert week(env) == []


def test_a_report_kept_from_before_is_still_there(env):
    env.sql("INSERT INTO topic_reports (id, watch_id, topic, slot, status, items) SELECT 'old', id, 'space',"
            " now() - interval '1 day', 'headlines', '[{\"text\": \"Old story\", \"source\": \"NASA\", \"url\": \"https://n.example/1\"}]'"
            " FROM topic_watches")
    report = env.report
    assert report["items"][0]["text"] == "Old story" and report["source_count"] == 4
    (kept,) = week(env)
    assert kept["usage"] is None and kept["reply"] is None
    # Messages are kept under the bot's storage name, which has no hyphen.
    env.sql("UPDATE topic_watches SET bot_id = 'news-bot'")
    for stored, said in (("newsbot", "As it was."), ("reporter", "Another bot's.")):
        env.sql(f"CREATE TABLE IF NOT EXISTS messages_of_{stored} PARTITION OF messages FOR VALUES IN ('{stored}')")
        env.sql("INSERT INTO messages (id, bot_id, role, content, timestamp) VALUES ('m-old', :bot, 'assistant', :said, 0)",
                bot=stored, said=said)
    env.sql("UPDATE topic_reports SET message_id = 'm-old'")
    (kept,) = week(env)
    assert (kept["bot_id"], kept["reply"]) == ("news-bot", "As it was.")


def test_what_collecting_cost_counts_for_a_bot_that_got_its_stories_with_the_request(env, monkeypatch):
    monkeypatch.setattr(job, "_calls_tools", lambda service, bot: False)
    turn = env.turn(env.ask())
    env.end(turn, link(env.titles[0]), usage={**USAGE, **access("example", "api"), "cost_kind": "billed"})
    assert (week(env)[0]["usage"]["tokens_in"], week(env)[0]["usage"]["cost_usd"]) == (3040, 0.021)


def test_a_reply_that_cannot_be_read_ends_its_report_and_holds_up_nobody(env, monkeypatch):
    turn = env.turn(env.ask())
    job.find_stories(env.service, BOT, USER, turn)
    monkeypatch.setattr(job.reply, "told", lambda *_: 1 / 0)
    env.end(turn, "A report.")
    assert env.report["status"] == "failed" and not job.any_due(env.service)
