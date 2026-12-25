"""The one per-user time zone source (TASK-4078)."""
from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine, event
from sqlalchemy.pool import StaticPool

from llm_bawt import runtime_settings, user_time_zone
from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall
from llm_bawt.user_time_zone import save_user_time_zone, spoken_time


@pytest.fixture
def db(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    RuntimeSetting.__table__.create(engine)

    def store(config):
        made = object.__new__(RuntimeSettingsStore)
        made.engine = engine
        return made

    monkeypatch.setattr(runtime_settings, "RuntimeSettingsStore", store)
    monkeypatch.setenv("TZ", "UTC")
    return engine


def zone_of(user):
    return user_time_zone.user_time_zone(None, user)


def test_the_browsers_zone_is_kept_per_user_and_follows_them(db):
    save_user_time_zone(None, "Sam", "America/New_York")
    save_user_time_zone(None, "alex", "Europe/Paris")
    assert (zone_of("sam"), zone_of("alex")) == ("America/New_York", "Europe/Paris")
    save_user_time_zone(None, "sam", "Asia/Tokyo")
    assert (zone_of("SAM"), zone_of("alex")) == ("Asia/Tokyo", "Europe/Paris")


def test_only_a_changed_zone_writes(db):
    save_user_time_zone(None, "sam", "Asia/Tokyo")
    writes = []
    event.listen(db, "before_cursor_execute",
                 lambda _c, _cur, sql, *_: writes.append(sql) if not sql.startswith("SELECT") else None)
    save_user_time_zone(None, "sam", "Asia/Tokyo")
    assert writes == []


@pytest.mark.parametrize("sent", [None, "", "Mars/Base", "../etc/passwd", "UTC", "Etc/UTC", 5, "A" * 200])
def test_a_useless_zone_never_replaces_a_real_one(db, sent):
    save_user_time_zone(None, "sam", "Asia/Tokyo")
    save_user_time_zone(None, "sam", sent)
    assert zone_of("sam") == "Asia/Tokyo"


def test_without_one_the_installations_zone_stands_in_but_utc_is_unknown(db, monkeypatch):
    assert zone_of("sam") is None
    monkeypatch.setenv("TZ", "America/Chicago")
    assert zone_of("sam") == "America/Chicago"
    monkeypatch.setenv("TZ", "Not/AZone")
    assert zone_of("sam") is None


def test_a_settings_outage_never_raises(monkeypatch):
    def down(config):
        raise RuntimeError("down")

    monkeypatch.setattr(runtime_settings, "RuntimeSettingsStore", down)
    monkeypatch.setenv("TZ", "America/Chicago")
    save_user_time_zone(None, "sam", "Asia/Tokyo")
    assert zone_of("sam") == "America/Chicago"


def test_spoken_time():
    at = datetime(2026, 7, 4, 4, 5, tzinfo=timezone.utc)
    assert spoken_time(at, "America/New_York") == "Saturday, July 4, 2026 at 12:05 AM EDT"


def test_a_chat_bots_clock_is_the_users(db):
    save_user_time_zone(None, "sam", "Asia/Tokyo")
    out = ToolExecutor(user_id="sam", bot_id="helper").execute(ToolCall(name="time", arguments={}, raw_text=""))
    assert "JST (Asia/Tokyo)" in out


def test_a_chat_send_saves_the_named_users_zone(db, monkeypatch):
    from llm_bawt.service import chat_response_adapter
    from llm_bawt.service.routes import chat
    from llm_bawt.service.schemas import ChatCompletionRequest

    async def answer(service, request):
        return "ok"

    monkeypatch.setattr(chat, "get_service", lambda: SimpleNamespace(config=SimpleNamespace()))
    monkeypatch.setattr(chat, "_internal_inter_bot_sender", lambda request: None)
    monkeypatch.setattr(chat, "_reject_unknown_bot", lambda service, request: None)
    monkeypatch.setattr(chat_response_adapter, "completion_response", answer)
    for zone in ("Europe/Paris", None):  # a caller that names none changes nothing
        request = ChatCompletionRequest(messages=[], user="sam", bot_id="helper", time_zone=zone)
        assert asyncio.run(chat.chat_completions(request, SimpleNamespace(headers={}))) == "ok"
    assert zone_of("sam") == "Europe/Paris"


def test_a_wakeup_named_before_4078_reads_as_its_label():
    from llm_bawt.service.scheduled_prompts.management import schedule_view
    from llm_bawt.service.scheduled_prompts.models import PromptSchedule

    def name(stored, creator="helper"):
        schedule = PromptSchedule(job_id="s1", owner_user_id="sam", name=stored, prompt="p",
                                  timing_json={}, creator_bot_id=creator)
        job = SimpleNamespace(id="s1", bot_id="helper", enabled=True, next_run_at=None)
        return schedule_view(job, schedule)["name"]

    assert name("wakeup:helper:0123456789abcdef:Call: mom") == "Call: mom"
    assert name("Call mom") == "Call mom"
    # A schedule the user made by hand keeps exactly the name they gave it.
    assert name("wakeup:helper:0123456789abcdef:mine", creator=None) == "wakeup:helper:0123456789abcdef:mine"
