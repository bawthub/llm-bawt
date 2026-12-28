"""TASK-4073: running topic reports on PostgreSQL."""
from __future__ import annotations

from datetime import UTC, datetime, timedelta
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
from llm_bawt.service import first_run, topic_report_notice
from llm_bawt.service.jobs import topic_reports as job
from llm_bawt.topic_reports import news, packet, sources, store
from llm_bawt.topic_reports.sources import Story
from llm_bawt.utils.db import get_shared_engine
from tests.private_postgres import private_app_pg  # noqa: F401  (pytest fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("one_connection_at_a_time")]
BOT, USER = "reporter", "sam"


@pytest.fixture
def env(private_app_pg, monkeypatch):  # noqa: F811
    engine = get_shared_engine(private_app_pg)
    with engine.begin() as conn:
        for table in ("topic_watches", "messages", "sessions"):
            conn.execute(text(f"DELETE FROM {table}"))
    env = SimpleNamespace(
        engine=engine, service=SimpleNamespace(config=private_app_pg), events=[], down=False, calls=0,
        titles=["Station loses a cooling loop"], age=timedelta(0), answer=None, during=lambda: None)

    def collect(topic, fetch_one=None):
        if env.down:
            return {}, [source.name for source in topic.sources]
        name = topic.sources[0].name
        return {name: [Story(name, title, "", f"https://news.example/{title.replace(' ', '-')}",
                             datetime.now(UTC) - env.age) for title in env.titles]}, []

    def model(service, bot):
        def ask(prompt):
            env.calls += 1
            env.during()
            if env.answer is None:
                raise TimeoutError
            return env.answer
        return ask

    monkeypatch.setattr(sources, "collect", collect)
    monkeypatch.setattr(job, "_own_model", model)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda config: SimpleNamespace(
        get_bot=lambda slug: SimpleNamespace(slug=slug, name="Rowan")))
    monkeypatch.setattr("llm_bawt.sessions.session_events.publish_topic_report",
                        lambda bot, user, report, message=None: env.events.append((report, message)))
    with engine.begin() as conn:
        store.start(conn, bot_id=BOT, user_id=USER, topic="space", local_time="07:00", timezone="UTC",
                    now=datetime.now(UTC))
    return env


def run(env):
    return job.run_watch(env.service, BOT, USER)


def due(env):
    with env.engine.begin() as conn:
        store.make_due(conn, BOT, USER, now=datetime.now(UTC))


def view(env):
    with env.engine.connect() as conn:
        return store.view(conn, BOT, USER)


def chat(env):
    with env.engine.connect() as conn:
        return conn.execute(text("SELECT content FROM messages WHERE bot_id = :b ORDER BY timestamp"),
                            {"b": BOT}).scalars().all()


ONE = '{"items": [{"id": 1, "text": "The station lost a loop.", "update": false}]}'


def test_the_first_report_is_written_and_the_app_says_hello(env, monkeypatch):
    env.answer = ONE
    monkeypatch.setattr("llm_bawt.service.first_run.offer", lambda config, *who: f"Want me to, {who}?")
    assert run(env) == "written"
    assert [e[0]["report"]["status"] for e in env.events] == ["collecting", "writing", "written"]
    assert env.events[1][0]["report"]["items"][0]["text"] == env.titles[0]  # headlines while it writes
    shown = view(env)
    assert shown["first"] and shown["report"]["items"][0]["text"] == "The station lost a loop."
    (hello,) = chat(env)
    assert hello.startswith("Hi, I'm Rowan. Your first space report is ready")
    assert hello.endswith(f"\n\nWant me to, {(BOT, USER)}?")
    assert env.events[-1][1]["content"] == hello
    assert run(env) is None  # nothing due until the next slot


def test_someone_who_wrote_first_gets_the_offer_once_under_the_first_report(env, monkeypatch):
    offer = first_run.OFFERS["graphics"]
    monkeypatch.setattr(first_run, "offer", lambda config, *who: offer)
    session = PostgreSQLShortTermManager(
        env.service.config, BOT, USER, provision_schema=False).get_or_create_active_session()
    with env.engine.begin() as conn:
        job.post_message(conn, bot_id=BOT, session_id=session, content="An ordinary reply")
    env.answer = ONE
    run(env)
    due(env)
    run(env)
    _, report, later = chat(env)
    assert report.startswith("**") and report.endswith(f"\n\n{offer}")
    assert offer not in later


def test_a_recovered_first_report_keeps_the_offer(env, monkeypatch):
    offer = first_run.OFFERS["graphics"]
    monkeypatch.setattr(first_run, "offer", lambda config, *who: offer)
    env.down = True
    run(env)
    env.down, env.answer = False, ONE
    due(env)
    run(env)
    (hello,) = chat(env)
    assert "report is ready" in hello and hello.endswith(offer)


def test_an_offer_they_moved_on_from_is_not_repeated_by_the_recovered_report(env, monkeypatch):
    offer = first_run.OFFERS["graphics"]
    monkeypatch.setattr(first_run, "offer", lambda config, *who: offer)
    env.down = True
    run(env)
    with env.engine.begin() as conn:
        session = conn.execute(text("SELECT session_id FROM messages WHERE bot_id = :b"), {"b": BOT}).scalar_one()
        job.post_message(conn, bot_id=BOT, session_id=session, content="An ordinary reply")
    env.down, env.answer = False, ONE
    due(env)
    run(env)
    assert [offer in said for said in chat(env)] == [True, False, False]


def test_a_reported_story_never_comes_back_and_a_quiet_day_costs_no_model_call(env):
    env.answer = ONE
    run(env)
    due(env)
    assert run(env) == "nothing_new" and env.calls == 1
    shown = view(env)
    assert shown["report"]["items"] == [] and shown["previous"]["items"][0]["text"] == "The station lost a loop."
    assert chat(env)[-1].startswith("Nothing new in space since")


SEVEN = ["Alpha rocket launches", "Bravo probe lands", "Charlie crew returns", "Delta engine tested",
         "Echo telescope opens", "Foxtrot budget passes", "Golf antenna repaired"]
#: Written up beside the first of the seven, so the report is long enough to need no headlines.
TOLD = ["India capsule recovered", "Juliet orbiter refuels"]
THREE = '{"id": 1, "text": "Alpha rocket launches."}, {"id": 8, "text": ""}, {"id": 9, "text": ""}'


def left_out(env, later):
    """A report on the first of seven stories and two more, with ``later`` the ones for a quiet day and the rest repeats."""
    env.titles = SEVEN + TOLD
    repeats = [n for n in range(2, 8) if n not in later]
    env.answer = f'{{"items": [{THREE}], "later": {later}, "repeats": {repeats}}}'
    assert run(env) == "written"


def quiet(env):
    due(env)
    assert run(env) == "nothing_new"
    return [item["text"] for item in view(env)["report"]["items"]]


def test_quiet_days_show_the_stories_left_out_once_each_then_nothing(env):
    left_out(env, [2, 3, 4, 5])
    first = quiet(env)
    assert len(first) == 3 and all(item["earlier"] for item in view(env)["report"]["items"])
    assert "A few earlier stories that didn't make a report:" in chat(env)[-1] and "https://news.example/" in chat(env)[-1]
    second = quiet(env)
    assert len(second) == 1 and sorted(first + second) == SEVEN[1:5], "6 and 7 only repeat another"
    assert quiet(env) == [] and env.calls == 1
    assert chat(env)[-1].startswith("Nothing new in space since your last report. I'll check again")


def test_stories_the_model_never_mentioned_come_after_the_ones_it_kept(env):
    env.titles = SEVEN + TOLD
    env.answer = f'{{"items": [{THREE}], "later": [6], "repeats": [7]}}'
    assert run(env) == "written"
    first = quiet(env)
    assert first[0] == SEVEN[5] and sorted(first + quiet(env)) == SEVEN[1:6]
    assert quiet(env) == [] and env.calls == 1


def test_a_short_report_is_filled_with_headlines_that_then_count_as_told(env):
    env.titles = SEVEN
    env.answer = '{"items": [{"id": 1, "text": "The rocket flew."}], "later": [6], "repeats": [7]}'
    assert run(env) == "written"
    items = view(env)["report"]["items"]
    assert [item["text"] for item in items] == ["The rocket flew.", SEVEN[5], *SEVEN[1:4]], "the ones it kept come first"
    assert [bool(item.get("headline")) for item in items] == [False, True, True, True, True]
    assert quiet(env) == [SEVEN[4]] and quiet(env) == []


def test_stories_past_the_ones_the_model_saw_are_kept_too(env):
    env.titles = [f"{chr(65 + n) * 5} event{n} happened{n}" for n in range(packet.MAX_OFFERED + 1)]
    env.answer = f'{{"items": [{{"id": 1, "text": ""}}], "repeats": {list(range(2, packet.MAX_OFFERED + 1))}}}'
    assert run(env) == "written"
    assert quiet(env) == env.titles[-1:]


def test_headlines_between_reports_are_only_the_new_ones_and_change_nothing(env):
    def now():
        return job.headlines_now(env.service, BOT, USER)
    left_out(env, [2, 3])
    before, said = view(env), chat(env)
    nothing_new = now()
    assert nothing_new["new"] == [] and sorted(item["text"] for item in nothing_new["earlier"]) == SEVEN[1:3]
    env.titles = [*SEVEN, "Hotel module docks safely"]
    found = now()
    assert ([item["text"] for item in found["new"]], found["earlier"]) == (["Hotel module docks safely"], [])
    assert found == now() and (view(env), chat(env), env.calls) == (before, said, 1)
    env.down = True
    assert now()["answered"] is False
    assert job.headlines_now(env.service, BOT, "someone-else") is None


def test_a_day_with_news_leaves_the_earlier_stories_for_later(env):
    left_out(env, [2, 3])
    env.titles, env.answer = ["Hotel module docks safely"], ONE
    due(env)
    assert run(env) == "written" and len(view(env)["report"]["items"]) == 1
    assert sorted(quiet(env)) == SEVEN[1:3]


def test_a_left_out_story_stays_out_once_told_old_or_off_the_topic(env):
    left_out(env, [2, 3, 4])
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
    assert quiet(env) == [SEVEN[3]]


def test_no_sources_says_so_once_and_the_same_report_recovers(env):
    env.down = True
    assert run(env) == "no_sources" and env.calls == 0
    first = view(env)
    assert first["report"]["items"] == [] and "couldn't get today's news" in chat(env)[0]
    assert datetime.fromisoformat(first["next_at"]) <= datetime.now(UTC) + timedelta(hours=1)
    due(env)
    assert run(env) == "no_sources" and len(chat(env)) == 1
    env.down, env.answer = False, ONE
    due(env)
    assert run(env) == "written"
    assert view(env)["report"]["id"] == first["report"]["id"]
    assert len(chat(env)) == 1 and "report is ready" in chat(env)[0]


def test_a_silent_model_leaves_headlines_and_only_those_count_as_told(env):
    env.titles = [f"{word} event happened somewhere {n}" for n, word in enumerate(
        ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot", "Golf"])]
    assert run(env) == "headlines"
    assert len(view(env)["report"]["items"]) == 5
    env.answer = '{"items": [{"id": 1, "text": ""}, {"id": 2, "text": ""}]}'
    due(env)
    assert run(env) == "written"
    assert [i["text"] for i in view(env)["report"]["items"]] == env.titles[5:]


def test_stories_the_model_picked_none_of_stay_and_are_never_denied(env):
    env.titles = [f"{word} event happened somewhere {n}" for n, word in enumerate(
        ["Alpha", "Bravo", "Charlie", "Delta", "Echo", "Foxtrot"])]
    env.answer = '{"items": []}'
    assert run(env) == "nothing_new"
    assert [i["text"] for i in view(env)["report"]["items"]] == env.titles[:5]
    assert "I found some space news" in chat(env)[0] and "found no" not in chat(env)[0]
    due(env)
    assert run(env) == "nothing_new"
    assert [i["text"] for i in view(env)["report"]["items"]] == env.titles[5:], "one not shown yet can still come"
    assert "I found one headline and didn't pick it" in chat(env)[-1] and "https://news.example/Foxtrot" in chat(env)[-1]
    due(env)
    assert run(env) == "nothing_new" and view(env)["report"]["items"] == []
    assert chat(env)[-1].startswith("Nothing new in space since your last report"), "they count as told"
    assert view(env)["previous"]["items"][0]["text"] == env.titles[5]


def test_the_next_report_is_the_one_after_the_one_being_made(env):
    env.answer = ONE
    run(env)
    for shown, _ in env.events:
        at = datetime.fromisoformat(shown["next_at"])
        assert at > datetime.now(UTC) and (at.hour, at.minute) == (7, 0), shown["report"]["status"]


def test_pausing_during_a_run_keeps_the_report_off_the_chat(env):
    env.answer = ONE

    def pause():
        with env.engine.begin() as conn:
            store.change(conn, BOT, USER, state="paused", now=datetime.now(UTC))

    env.during = pause
    assert run(env) == "written"
    assert chat(env) == [] and view(env)["next_at"] is None and view(env)["report"]["status"] == "written"


def test_two_runs_make_one_report_and_a_dead_run_is_taken_over(env):
    now = datetime.now(UTC)
    with env.engine.begin() as conn:
        watch, report = store.claim(conn, BOT, USER, now=now)
    env.answer = ONE
    assert run(env) is None
    with env.engine.begin() as conn:
        _, again = store.claim(conn, BOT, USER, now=now + store.CLAIM + timedelta(seconds=1))
        assert again["id"] == report["id"]
        # The dead run wakes up late and may no longer write.
        assert store.finish(conn, watch, report["id"], status="written", items=[], missing=[], seen=[], now=now) is None


@pytest.mark.parametrize("cadence, days", [("daily", 1), ("daily", 3), ("weekly", 7), ("weekly", 21)])
def test_a_late_retry_opens_one_report_for_the_time_it_crossed(env, cadence, days):
    nine = datetime(2026, 1, 5, 9, tzinfo=UTC)

    def nothing_found(now):
        with env.engine.begin() as conn:
            watch, report = store.claim(conn, BOT, USER, now=now)
            store.finish(conn, watch, report["id"], status="no_sources", items=[], missing=[], seen=[], now=now)
            return report

    with env.engine.begin() as conn:
        conn.execute(text("UPDATE topic_watches SET local_time = '09:00', cadence = :cadence, updated_at = :at,"
                          " due_at = :at"), {"cadence": cadence, "at": nine})
    first = nothing_found(nine)
    crossed = nine + timedelta(days=days)
    with env.engine.begin() as conn:
        conn.execute(text("UPDATE topic_watches SET due_at = :at"), {"at": crossed - timedelta(minutes=30)})
    late = nothing_found(crossed + timedelta(minutes=5))
    assert late["id"] != first["id"] and late["slot"] == crossed
    assert nothing_found(crossed + timedelta(minutes=65))["id"] == late["id"]


def test_another_topic_asked_for_during_a_run_comes_right_after_it(env):
    now = datetime.now(UTC)
    with env.engine.begin() as conn:
        watch, report = store.claim(conn, BOT, USER, now=now)
        store.make_due(conn, BOT, USER, now=now + timedelta(seconds=1))
        store.change(conn, BOT, USER, now=now + timedelta(seconds=1), topic="tech")
        later = now + timedelta(seconds=9)
        after = store.finish(conn, watch, report["id"], status="written", items=[], missing=[], seen=[], now=later)
        assert after["due_at"] == later
        watch, report = store.claim(conn, BOT, USER, now=later)
        assert report["topic"] == "tech"
        # Asking twice for the same one doesn't write it twice.
        store.make_due(conn, BOT, USER, now=later + timedelta(seconds=1))
        after = store.finish(conn, watch, report["id"], status="written", items=[], missing=[], seen=[],
                             now=later + timedelta(seconds=9))
        assert after["due_at"] > later + timedelta(seconds=9)


def test_a_crash_is_released_for_a_later_try(env, monkeypatch):
    monkeypatch.setattr(sources, "collect", lambda topic: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        run(env)
    next_at = datetime.fromisoformat(view(env)["next_at"])
    assert datetime.now(UTC) < next_at <= datetime.now(UTC) + store.CLAIM
    assert env.events[-1][0]["report"]["status"] == "no_sources", "an open page stops saying it's on its way"


@pytest.mark.parametrize("topic, crash, waits", [
    ("space", True, [.25, .25, .5, 1, 2, 4, 8]),
    ("ferrets", True, [.25, .25, .5, 1, 2, 4, 8]),
    ("ferrets", False, [1, 1, 2, 4, 8]),
    ("space", False, [1] * 23),
])
def test_a_report_that_keeps_failing_is_tried_less_and_less_until_the_next_one(env, topic, crash, waits):
    """Every try can cost a paid search; only a ready-made topic's feeds are free."""
    seven = datetime(2026, 1, 5, 7, tzinfo=UTC)
    with env.engine.begin() as conn:
        conn.execute(text("UPDATE topic_watches SET topic = :topic, due_at = :at"), {"topic": topic, "at": seven})
    now = seven
    for day in (1, 2):
        hours = []
        while now < seven + timedelta(days=day):
            with env.engine.begin() as conn:
                watch, report = store.claim(conn, BOT, USER, now=now)
                conn.execute(text("UPDATE topic_reports SET created_at = slot WHERE id = :id"), {"id": report["id"]})
                if crash:
                    store.release(conn, watch, now=now)
                else:
                    store.finish(conn, watch, report["id"], status="no_sources", items=[], missing=[], seen=[],
                                 now=now)
                later = store.get(conn, BOT, USER)["due_at"]
            hours.append((later - now) / timedelta(hours=1))
            now = later
        assert hours[:len(waits)] == waits and now == seven + timedelta(days=day)


def test_changes_take_effect_with_the_next_report(env):
    env.answer = ONE
    run(env)
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, topic="tech", local_time="18:00", now=datetime.now(UTC))
    shown = view(env)
    assert shown["topic"] == "tech" and shown["report"]["topic"] == "space"
    assert datetime.fromisoformat(shown["next_at"]).hour == 18


def test_a_stopped_report_is_never_due(env):
    with env.engine.begin() as conn:
        assert store.due_watches(conn, datetime.now(UTC)) == [(BOT, USER)]
        store.change(conn, BOT, USER, state="stopped", now=datetime.now(UTC))
        assert store.due_watches(conn, datetime.now(UTC)) == []


def test_three_unopened_reports_offer_weekly_once(env):
    env.answer = ONE
    for number in range(4):
        env.titles = [f"Mission {number} reached a distinct orbit{number}"]
        due(env)
        run(env)
    offers = [m for m in chat(env) if "once a week instead" in m]
    assert len(offers) == 1 and "once a week instead" in chat(env)[2]


def test_the_bots_next_turn_sees_the_report_until_it_answers(env, monkeypatch):
    env.answer = ONE
    run(env)
    monkeypatch.setattr("llm_bawt.working_memory.turn.append_to_last_user", lambda messages, body: [*messages, body])
    with env.engine.connect() as conn:
        session = conn.execute(text("SELECT session_id FROM messages WHERE bot_id = :b"), {"b": BOT}).scalar_one()

    def seen(prompt="hello"):
        return topic_report_notice.add_app_messages([], env.engine, bot_id=BOT, user_id=USER,
                                                    session_id=session, user_prompt=prompt)

    assert seen("/compact") == []
    assert "Your first space report is ready" in seen()[0]
    with env.engine.begin() as conn:
        job.post_message(conn, bot_id=BOT, session_id=session, content="An ordinary reply")
    assert seen() == []


def test_made_weekly_after_todays_report_the_next_one_is_a_week_away(env):
    env.answer = ONE
    run(env)
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, now=datetime.now(UTC), cadence="weekly")
    assert datetime.fromisoformat(view(env)["next_at"]) > datetime.now(UTC) + timedelta(days=5)


def test_a_ready_made_topic_still_tells_a_story_missed_for_two_days(env):
    env.age = timedelta(days=2)
    env.answer = '{"items": [{"id": 1, "text": "The station lost a cooling loop.", "update": false}]}'
    assert run(env) == "written"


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


def test_a_typed_topic_is_reported_from_its_search(env, monkeypatch):
    with env.engine.begin() as conn:
        store.change(conn, BOT, USER, topic="AI news in the past 24 hours", now=datetime.now(UTC))
    found = [news.Found([Story("BBC", "AI chip bill passes", "", "https://b.example/1", datetime.now(UTC))], True)]
    monkeypatch.setattr(news, "check", lambda config, topic, **_: found[0])
    env.answer = '{"items": [{"id": 1, "text": "The AI chip bill passed.", "update": false}]}'
    assert run(env) == "written"
    report = view(env)["report"]
    assert (report["label"], report["source_count"], report["items"][0]["source"]) == ("AI", 0, "BBC")
    assert "Your first AI report is ready" in chat(env)[0]
    due(env)
    assert run(env) == "nothing_new", "the same story is never told twice"
    found[0] = news.Found(found[0].stories, False)
    due(env)
    assert run(env) == "no_sources", "the feeds only had the old story, and the search gave nothing"
    assert "may have missed some" in chat(env)[-1]
    found[0] = news.Found([], False)
    due(env)
    assert run(env) == "no_sources" and "may have missed some" not in "".join(chat(env)[:-1]), "said once"
    found[0] = news.Found([Story("BBC", "Robots learn chess", "", "https://b.example/2", datetime.now(UTC))], True)
    env.answer = '{"items": [{"id": 1, "text": "Robots learn chess.", "update": false}]}'
    due(env)
    assert run(env) == "written"
    assert "Robots learn chess" in chat(env)[-1] and "may have missed" not in "".join(chat(env))


def test_the_next_days_report_is_its_own_after_a_day_that_found_nothing(env):
    env.down = True
    assert run(env) == "no_sources"
    first = view(env)["report"]
    with env.engine.begin() as conn:
        conn.execute(text("UPDATE topic_reports SET slot = slot - interval '1 day'"))
    env.down, env.answer = False, ONE
    due(env)
    assert run(env) == "written"
    report = view(env)["report"]
    day_before = datetime.fromisoformat(first["slot"]) - timedelta(days=1)
    assert report["id"] != first["id"] and datetime.fromisoformat(report["slot"]) > day_before
