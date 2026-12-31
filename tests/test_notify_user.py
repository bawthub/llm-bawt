"""notify_user contracts (TASK-1531). No live Home Assistant, phones or production DB."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

import httpx
import pytest

from llm_bawt.bot_access import BotAccessError
from llm_bawt.integrations import notify, notify_bell, notify_web_push
from llm_bawt.integrations.ha_credentials import HACredentials
from llm_bawt.providers.connection_secrets import ConnectionUnavailable
from llm_bawt.integrations.notify import (
    MAX_TEXT, Notifier, NotifyNotConfigured, NotifySettings, build_payload, push_text,
    resolve_link,
)
from llm_bawt.integrations.notify_store import NotifyStore
from llm_bawt.mcp_server import bot_access_identity, notify_tools
from tests.sqlite_support import fast_sqlite_engine
from tests.store_tables import create_store_tables

TOKEN = "fixture-secret-token-value"
ORIGIN = "https://app.example.test"
CONFIG = SimpleNamespace(PUBLIC_ORIGIN=ORIGIN)
NOON = datetime(2026, 1, 5, 17, 0, tzinfo=timezone.utc)  # 12:00 in New York


@pytest.fixture
def anyio_backend():
    return "asyncio"


@pytest.fixture
def store(tmp_path):
    return NotifyStore(create_store_tables(fast_sqlite_engine(tmp_path / "notify.db")))


class Rig:
    """Settings, credentials and a recording Home Assistant for one test."""

    def __init__(self, monkeypatch):
        self.setting = {"ha_services": ["mobile_app_fixture"]}
        self.credentials = HACredentials("http://ha.example.test:8123", TOKEN)
        self.statuses: dict[str, int] = {}
        self.requests: list[httpx.Request] = []
        self.unreachable = False
        self.web_push_result = "no_devices"
        self.web_push_bodies: list[dict] = []
        self.rang, self.portrait = 0, "/api/llm/profiles/bot/fixture-bot/portrait"
        rig = self

        async def web_push(body):
            rig.web_push_bodies.append(body)
            return notify_web_push.WebPushReply(rig.web_push_result, rig.rang)

        class Settings:
            def __init__(self, config):
                pass

            def get_scope_settings(self, scope_type, scope_id):
                assert (scope_type, scope_id) == ("global", "*")
                return {} if rig.setting is None else {"notify": rig.setting}

        def credentials(config):
            if isinstance(rig.credentials, Exception):
                raise rig.credentials
            return rig.credentials

        monkeypatch.setattr(notify, "RuntimeSettingsStore", Settings)
        monkeypatch.setattr(notify, "resolve_ha_credentials", credentials)
        monkeypatch.setattr(notify, "sender_name", lambda bot_id: f"Name-{bot_id}")
        monkeypatch.setattr(notify, "sender_portrait", lambda bot_id: rig.portrait)
        monkeypatch.setattr(notify_web_push, "send_web_push", web_push)

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if self.unreachable:
            raise httpx.ConnectError("down", request=request)
        if getattr(self, "response_lost", False):
            raise httpx.ReadTimeout("accepted, response lost", request=request)
        service = request.url.path.rsplit("/", 1)[-1]
        return httpx.Response(self.statuses.get(service, 200), text=f"echo {TOKEN}")

    def http(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(transport=httpx.MockTransport(self.handler))


@pytest.fixture
def rig(monkeypatch):
    return Rig(monkeypatch)


async def send(rig, store, *, at=NOON, bot="fixture-bot", **kwargs):
    kwargs.setdefault("message", "Approval waiting")
    async with rig.http() as http:
        return await Notifier(CONFIG, store, http, now=lambda: at).notify(bot, **kwargs)


# --- payload -------------------------------------------------------------

def test_normal_payload_has_link_and_group_but_no_priority_keys():
    payload = build_payload("Deploy done", title="Deploy", urgency="normal", bot_id="fixture-bot",
                            url=f"{ORIGIN}/tasks/1", sender="Fixture")
    assert payload == {"message": "Deploy\nDeploy done", "title": "Fixture", "data": {
        "group": "bawthub-fixture-bot", "url": f"{ORIGIN}/tasks/1",
        "clickAction": f"{ORIGIN}/tasks/1"}}


def test_high_payload_is_time_sensitive_on_ios_and_immediate_on_android():
    data = build_payload("Deploy failed", title=None, urgency="high", bot_id="fixture-bot",
                         url=None)["data"]
    assert data == {"group": "bawthub-fixture-bot",
                    "push": {"interruption-level": "time-sensitive"},
                    "priority": "high", "ttl": 0}


def test_title_is_the_sender_alone_and_bot_title_leads_the_text():
    def shown(t, sender=None, message="m"):
        payload = build_payload(message, title=t, urgency="normal", bot_id="fixture-bot",
                                url=None, sender=sender)
        return payload["title"], payload["message"]
    assert shown(None, "Fixture") == ("Fixture", "m")
    assert shown("   ", "Fixture") == ("Fixture", "m")
    assert shown("Deploy", "Fixture") == ("Fixture", "Deploy\nm")
    assert shown("Fixture: fake", "Fixture") == ("Fixture", "Fixture: fake\nm")
    assert shown(None) == ("fixture-bot", "m")  # no display name: the verified id


def test_push_text_fits_every_channel():
    title, text = push_text("fixture-bot", "T" * 120, "x" * 1000, "Fixture")
    assert title == "Fixture" and len(text) == MAX_TEXT and text.endswith("…")
    assert text.startswith("T" * 120 + "\nx")


WHY = "\nNone of your devices can ring. Calls need the phone app, up to date and with notifications on."


def test_a_call_no_device_can_ring_says_so_and_never_loses_the_reason():
    assert push_text("fixture-bot", None, "Time to leave.", "Fixture", unrung=True) == (
        "Fixture", "Couldn't ring you. Time to leave." + WHY)
    assert push_text("fixture-bot", "Dentist", "Time to leave.", "Fixture", unrung=True)[1] == (
        "Couldn't ring you. Dentist\nTime to leave." + WHY)
    _, text = push_text("fixture-bot", None, "x" * 1000, "Fixture", unrung=True)
    assert len(text) == MAX_TEXT and text.startswith("Couldn't ring you. x") and text.endswith("x…" + WHY)


def test_sender_name_uses_profile_name_or_falls_back_to_id(monkeypatch):
    import llm_bawt.bots as bots

    class Bot:
        name = "Fixture"

    monkeypatch.setattr(bots, "get_bot", lambda slug: Bot() if slug == "fixture-bot" else None)
    assert notify.sender_name("fixture-bot") == "Fixture"
    assert notify.sender_name("other-bot") == "other-bot"

    def boom(slug):
        raise RuntimeError("db down")

    monkeypatch.setattr(bots, "get_bot", boom)
    assert notify.sender_name("fixture-bot") == "fixture-bot"


def test_link_is_app_relative_or_on_the_public_origin():
    assert resolve_link("/tasks/TASK-1", ORIGIN + "/") == f"{ORIGIN}/tasks/TASK-1"
    assert resolve_link(f"{ORIGIN}/chat", ORIGIN) == f"{ORIGIN}/chat"
    assert resolve_link(None, ORIGIN) is None
    for bad in ("//evil.example/x", "https://evil.example/x", "http://app.example.test/x",
                "https://user@app.example.test/x", "tasks/1"):
        with pytest.raises(ValueError):
            resolve_link(bad, ORIGIN)
    with pytest.raises(ValueError, match="public origin"):
        resolve_link("/tasks", "")


# --- settings ------------------------------------------------------------

def test_settings_defaults_and_validation():
    parsed = NotifySettings.parse({"ha_services": ["mobile_app_a", "mobile_app_a", "mobile_app_b"]})
    assert parsed.services == ("mobile_app_a", "mobile_app_b")
    assert parsed.quiet_hours is None
    assert (parsed.limits.per_bot_interval_seconds, parsed.limits.global_per_hour,
            parsed.limits.dedupe_window_seconds) == (600, 6, 3600)
    # TASK-2812: web push needs no setting; HA services are optional.
    for raw in (None, {}, {"ha_services": []}):
        assert NotifySettings.parse(raw).services == ()
    for raw in ([], {"ha_services": "a"}, {"ha_services": ["notify.mobile_app_a"]},
                {"ha_services": ["Mobile"]}, {"ha_services": ["a"], "global_per_hour": 0},
                {"ha_services": ["a"], "per_bot_interval_seconds": True},
                {"ha_services": ["a"], "quiet_hours": {"start": "22:00", "end": "07:00"}},
                {"ha_services": ["a"], "quiet_hours": {"start": "25:00", "end": "07:00",
                                                        "timezone": "UTC"}},
                {"ha_services": ["a"], "quiet_hours": {"start": "07:00", "end": "07:00",
                                                        "timezone": "UTC"}},
                {"ha_services": ["a"], "quiet_hours": {"start": "22:00", "end": "07:00",
                                                        "timezone": "Not/AZone"}}):
        with pytest.raises(NotifyNotConfigured):
            NotifySettings.parse(raw)


@pytest.mark.anyio
async def test_no_device_and_no_home_assistant_is_not_configured_and_not_counted(rig, store):
    rig.setting = None
    receipt = await send(rig, store)
    assert receipt["result"] == "not_configured" and rig.requests == []
    assert receipt["services"] == {"web_push": "no_devices"}
    assert store.get(receipt["id"])["result"] == "not_configured"
    # Released, not counted: a device enabled a second later gets the next one.
    rig.web_push_result = "sent"
    assert (await send(rig, store, at=NOON + timedelta(seconds=1)))["result"] == "sent"
    rig.setting = {"ha_services": ["Bad Name"]}
    assert (await send(rig, store))["result"] == "not_configured"


@pytest.mark.anyio
async def test_disconnected_home_assistant(rig, store):
    rig.credentials = None
    assert (await send(rig, store))["result"] == "not_configured"
    rig.credentials = ConnectionUnavailable("not_connected", "home-assistant")
    assert (await send(rig, store))["result"] == "ha_error:not_connected"
    assert rig.requests == []


# --- sending -------------------------------------------------------------

@pytest.mark.anyio
async def test_sent_posts_to_each_configured_notify_service(rig, store):
    rig.setting = {"ha_services": ["mobile_app_one", "mobile_app_two"]}
    receipt = await send(rig, store, title="Approval", urgency="high", link="/approvals")
    assert receipt["result"] == "sent"
    assert receipt["services"] == {"web_push": "no_devices", "mobile_app_one": "sent",
                                   "mobile_app_two": "sent"}
    assert [r.url.path for r in rig.requests] == ["/api/services/notify/mobile_app_one",
                                                  "/api/services/notify/mobile_app_two"]
    request = rig.requests[0]
    assert request.headers["authorization"] == f"Bearer {TOKEN}"
    body = json.loads(request.content)
    assert body["title"] == "Name-fixture-bot" and body["message"] == "Approval\nApproval waiting"
    assert body["data"]["url"] == f"{ORIGIN}/approvals"
    assert body["data"]["push"] == {"interruption-level": "time-sensitive"}
    row = store.get(receipt["id"])
    assert (row["bot_id"], row["result"], row["urgency"]) == ("fixture-bot", "sent", "high")
    assert row["message_hash"] != "Approval waiting" and len(row["message_hash"]) == 64


@pytest.mark.anyio
@pytest.mark.parametrize("status", [401, 404, 500, 503])
async def test_ha_http_error_reports_status_without_token_or_body(rig, store, status):
    rig.statuses["mobile_app_fixture"] = status
    receipt = await send(rig, store)
    assert receipt["result"] == f"ha_error:{status}"
    assert TOKEN not in json.dumps(receipt) and "echo" not in json.dumps(receipt)
    assert store.get(receipt["id"])["result"] == f"ha_error:{status}"
    # Nothing reached the phone, so a retry is not rate limited.
    rig.statuses.clear()
    assert (await send(rig, store, at=NOON + timedelta(seconds=1)))["result"] == "sent"


@pytest.mark.anyio
async def test_unreachable_home_assistant(rig, store):
    rig.unreachable = True
    receipt = await send(rig, store)
    assert receipt["result"] == "ha_error:unreachable" and TOKEN not in json.dumps(receipt)


@pytest.mark.anyio
async def test_partial_delivery_still_counts_toward_the_rate_limit(rig, store):
    rig.setting = {"ha_services": ["mobile_app_one", "mobile_app_two"]}
    rig.statuses["mobile_app_two"] = 502
    receipt = await send(rig, store)
    assert receipt["result"] == "partial:ha_error:502"
    assert receipt["services"] == {"web_push": "no_devices", "mobile_app_one": "sent",
                                   "mobile_app_two": "ha_error:502"}
    later = await send(rig, store, at=NOON + timedelta(minutes=1))
    assert later["result"] == "suppressed:rate_limit"


@pytest.mark.anyio
async def test_lost_response_is_unknown_and_blocks_an_immediate_duplicate(rig, store):
    """TASK-2260: HA may have pushed; a same-key retry must not push again."""
    rig.response_lost = True
    receipt = await send(rig, store, dedupe_key="k1")
    assert receipt["result"] == "unknown"
    rig.response_lost = False
    again = await send(rig, store, dedupe_key="k1", at=NOON + timedelta(seconds=5))
    assert again["result"].startswith("suppressed:")
    assert len(rig.requests) == 1


# --- suppression ---------------------------------------------------------

@pytest.mark.anyio
async def test_quiet_hours_let_only_high_urgency_through(rig, store):
    rig.setting = {"ha_services": ["mobile_app_fixture"],
                   "quiet_hours": {"start": "22:00", "end": "07:00",
                                   "timezone": "America/New_York"}}
    night = datetime(2026, 1, 6, 4, 30, tzinfo=timezone.utc)  # 23:30 in New York
    quiet = await send(rig, store, at=night)
    assert quiet["result"] == "suppressed:quiet_hours" and rig.requests == []
    assert store.get(quiet["id"])["result"] == "suppressed:quiet_hours"
    assert (await send(rig, store, at=night, urgency="high"))["result"] == "sent"
    assert (await send(rig, store, at=NOON, bot="other-bot"))["result"] == "sent"


@pytest.mark.anyio
async def test_dedupe_then_per_bot_rate_then_global_cap(rig, store):
    rig.setting = {"ha_services": ["mobile_app_fixture"], "per_bot_interval_seconds": 600,
                   "global_per_hour": 3, "dedupe_window_seconds": 3600}
    assert (await send(rig, store, dedupe_key="deploy:1"))["result"] == "sent"
    # Same key after the per-bot interval: dedupe still holds it.
    assert (await send(rig, store, at=NOON + timedelta(minutes=20),
                       dedupe_key="deploy:1"))["result"] == "suppressed:dedupe"
    # New key inside the interval: per-bot rate limit.
    assert (await send(rig, store, at=NOON + timedelta(minutes=5),
                       dedupe_key="deploy:2"))["result"] == "suppressed:rate_limit"
    # Other bots share the global cap of 3 per hour.
    assert (await send(rig, store, at=NOON + timedelta(minutes=6), bot="bot-b"))["result"] == "sent"
    assert (await send(rig, store, at=NOON + timedelta(minutes=7), bot="bot-c"))["result"] == "sent"
    assert (await send(rig, store, at=NOON + timedelta(minutes=8),
                       bot="bot-d"))["result"] == "suppressed:rate_limit"
    # Same key from another bot is not a duplicate; the hour has rolled over.
    assert (await send(rig, store, at=NOON + timedelta(minutes=61), bot="bot-d",
                       dedupe_key="deploy:1"))["result"] == "sent"
    assert len(rig.requests) == 4


# --- MCP tool: caller and private bots -----------------------------------

class Tags:
    def __init__(self, known=("fixture-bot", "private-bot"), private=("private-bot",),
                 available=True):
        self.known_bots, self.private_bots, self.available = frozenset(known), frozenset(private), available


@pytest.fixture
def tool(monkeypatch, rig, store):
    state = SimpleNamespace(caller=None, tags=Tags())

    def trusted_caller():
        if isinstance(state.caller, Exception):
            raise state.caller
        return state.caller

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted_caller)
    state.trigger = "msg-1"
    monkeypatch.setattr(bot_access_identity, "current_turn_trigger_message_id",
                        lambda bot_id, user_id: state.trigger)
    monkeypatch.setattr(notify_tools, "BotTags", lambda: SimpleNamespace(snapshot=lambda: state.tags))
    monkeypatch.setattr(notify_tools, "Config", lambda: CONFIG)
    monkeypatch.setattr(notify_tools, "_store", lambda config: store)
    monkeypatch.setattr(notify_tools, "_http", rig.http)
    state.bell_requests, state.bell_status, state.bell_down = [], 200, False

    def bell_handler(request: httpx.Request) -> httpx.Response:
        state.bell_requests.append(request)
        if state.bell_down:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(state.bell_status, json={"ok": True})

    monkeypatch.setattr(notify_tools, "_bell_http", lambda: httpx.AsyncClient(
        base_url="http://bell.example.test", transport=httpx.MockTransport(bell_handler)))
    return state


def signed(bot, user="fixture-user"):
    return SimpleNamespace(bot_id=bot, user_id=user)


@pytest.mark.anyio
@pytest.mark.parametrize("bot,caller,tags,expected", [
    ("private-bot", signed("fixture-bot"), Tags(), "refused:caller_mismatch"),
    ("ghost-bot", signed("ghost-bot"), Tags(), "refused:unknown_bot"),
    ("fixture-bot", signed("fixture-bot"), Tags(available=False), "refused:policy_unavailable"),
    ("fixture-bot", BotAccessError("caller_unavailable"), Tags(), "refused:caller_unverified"),
    # An unsigned MCP client can't push by naming a known public bot.
    ("fixture-bot", None, Tags(), "refused:caller_unverified"),
    ("fixture-bot", signed("private-bot"), Tags(), "refused:caller_mismatch"),
])
async def test_tool_refusals_are_audited_and_send_nothing(tool, rig, store, bot, caller, tags,
                                                          expected):
    tool.caller, tool.tags = caller, tags
    receipt = await notify_tools.notify_user(bot_id=bot, message="hello")
    assert receipt["result"] == expected and rig.requests == []
    assert store.get(receipt["id"])["result"] == expected


@pytest.mark.anyio
@pytest.mark.parametrize("bot", ["fixture-bot", "private-bot"])
async def test_tool_sends_for_the_signed_caller(tool, rig, store, bot):
    tool.caller = signed(bot)
    receipt = await notify_tools.notify_user(bot_id=bot.title(), message="Deploy failed",
                                             urgency="high", link="/tasks")
    assert receipt["result"] == "sent" and len(rig.requests) == 1
    assert store.get(receipt["id"])["bot_id"] == bot


@pytest.mark.anyio
async def test_off_origin_link_is_an_audited_refusal(tool, rig, store):
    tool.caller = signed("fixture-bot")
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi",
                                             link="https://evil.example/x")
    assert receipt["result"] == "refused:invalid_link" and rig.requests == []
    assert store.get(receipt["id"])["result"] == "refused:invalid_link"


@pytest.mark.anyio
async def test_push_without_link_opens_the_calling_turns_message(tool, rig, store):
    tool.caller = signed("fixture-bot")
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="Look at this")
    assert receipt["result"] == "sent"
    assert bell_bodies(tool)[0]["link"] == "/chat/fixture-bot?message=msg-1"


@pytest.mark.anyio
async def test_push_with_no_link_and_no_turn_is_refused(tool, rig, store):
    tool.caller, tool.trigger = signed("fixture-bot"), None
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="blind")
    assert receipt["result"] == "refused:no_link" and rig.requests == []
    assert store.get(receipt["id"])["result"] == "refused:no_link"


@pytest.mark.anyio
async def test_the_tool_stands_down_in_a_reminders_turn(tool, rig, store, monkeypatch):
    """TASK-4087: the system already alerts the user with the bot's reply."""
    tool.caller = signed("fixture-bot")
    monkeypatch.setattr(notify_tools, "_is_reminder", lambda *args: True)
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="Call the vet")
    assert receipt["result"] == "suppressed:reminder" and "just reply" in receipt["detail"]
    assert rig.requests == [] and bell_bodies(tool) == []


@pytest.mark.anyio
async def test_a_requested_push_ignores_rate_limits_but_not_dedupe_or_quiet_hours(rig, store):
    rig.setting["quiet_hours"] = {"start": "00:00", "end": "23:59", "timezone": "America/New_York"}
    for i in range(12):
        assert (await send(rig, store, requested=True, urgency="high", dedupe_key=f"r{i}"))["result"] == "sent"
    assert (await send(rig, store, requested=True))["result"] == "suppressed:quiet_hours"
    assert (await send(rig, store, requested=True, urgency="high", dedupe_key="r0"))["result"] == "suppressed:dedupe"


# --- bell history (TASK-2002) ----------------------------------------------

def bell_bodies(tool):
    return [json.loads(request.content) for request in tool.bell_requests]


@pytest.mark.anyio
async def test_delivered_push_records_one_bell_entry(tool, rig, store):
    tool.caller = signed("fixture-bot")
    receipt = await notify_tools.notify_user(
        bot_id="fixture-bot", message="Deploy failed on echo", title="Deploy",
        urgency="high", link=f"{CONFIG.PUBLIC_ORIGIN}/tasks?x=1#top")
    assert receipt["result"] == "sent"
    [request] = tool.bell_requests
    assert request.url.path == "/internal/notifications/push"
    assert bell_bodies(tool) == [{
        "pushId": receipt["id"], "botId": "fixture-bot", "userId": "fixture-user",
        "title": "Name-fixture-bot", "message": "Deploy\nDeploy failed on echo",
        "urgency": "high", "link": "/tasks?x=1#top", "result": "sent"}]


@pytest.mark.anyio
async def test_partial_push_is_recorded_with_its_result(tool, rig, store):
    rig.setting = {"ha_services": ["mobile_app_a", "mobile_app_b"]}
    rig.statuses = {"mobile_app_b": 500}
    tool.caller = signed("fixture-bot")
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi")
    assert receipt["result"] == "partial:ha_error:500"
    [body] = bell_bodies(tool)
    assert body["result"] == "partial:ha_error:500"
    assert body["link"] == "/chat/fixture-bot?message=msg-1"
    assert body["title"] == "Name-fixture-bot" and body["urgency"] == "normal"


@pytest.mark.anyio
@pytest.mark.parametrize("setup,expected", [
    (lambda rig, tool: setattr(tool, "caller", signed("private-bot")), "refused:caller_mismatch"),
    (lambda rig, tool: setattr(rig, "statuses", {"mobile_app_fixture": 503}), "ha_error:503"),
    (lambda rig, tool: setattr(rig, "unreachable", True), "ha_error:unreachable"),
    (lambda rig, tool: setattr(rig, "setting", None), "not_configured"),
])
async def test_undelivered_pushes_never_reach_the_bell(tool, rig, store, setup, expected):
    tool.caller = signed("fixture-bot")
    setup(rig, tool)
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi")
    assert receipt["result"] == expected and tool.bell_requests == []


@pytest.mark.anyio
async def test_quiet_hours_suppression_is_not_a_bell_entry(tool, rig, store, monkeypatch):
    rig.setting = {"ha_services": ["mobile_app_fixture"],
                   "quiet_hours": {"start": "11:00", "end": "13:00",
                                   "timezone": "America/New_York"}}
    monkeypatch.setattr(notify_tools, "Notifier",
                        lambda *a, **k: Notifier(*a, now=lambda: NOON, **k))
    tool.caller = signed("fixture-bot")
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi")
    assert receipt["result"] == "suppressed:quiet_hours" and tool.bell_requests == []


@pytest.mark.anyio
@pytest.mark.parametrize("status,down", [(500, False), (404, False), (200, True)])
async def test_bell_failure_keeps_the_push_result_and_logs_no_text(tool, rig, store, caplog,
                                                                   status, down):
    tool.caller = signed("fixture-bot")
    tool.bell_status, tool.bell_down = status, down
    with caplog.at_level("WARNING"):
        receipt = await notify_tools.notify_user(bot_id="fixture-bot",
                                                 message="secret-ish push text")
    assert receipt["result"] == "sent" and len(tool.bell_requests) == 1
    assert store.get(receipt["id"])["result"] == "sent"
    assert receipt["id"] in caplog.text and "secret-ish" not in caplog.text


@pytest.mark.anyio
async def test_caller_without_user_is_refused(tool, rig, store):
    tool.caller = SimpleNamespace(bot_id="fixture-bot", user_id=None)
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi")
    assert receipt["result"] == "refused:caller_unverified" and tool.bell_requests == []


@pytest.mark.anyio
@pytest.mark.parametrize("bell_status", [200, 400])
async def test_a_notice_is_in_the_bell_before_its_push(tool, rig, store, monkeypatch, bell_status):
    """TASK-4090: BawtHub's pushNotifications.test.ts accepts this same result and id."""
    from llm_bawt.houses.fallback import push_system_notice

    monkeypatch.setattr("llm_bawt.utils.config.Config", lambda: CONFIG)
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda _config: None)
    monkeypatch.setattr("llm_bawt.integrations.notify_store.NotifyStore", lambda _engine: store)
    monkeypatch.setattr(notify_bell, "bell_http", notify_tools._bell_http)
    rig.setting, rig.web_push_result, tool.bell_status = {"ha_services": []}, "sent", bell_status
    sending = push_system_notice(
        bot_id="fixture-bot", user_id="fixture-user", title="No memories saved", message="For 2 nights",
        urgency="normal", link="/bots/memory?bot=fixture-bot",
        dedupe_key="memory-update:3c70fba1-25db-4642-bfb7-5b9f19da9ec8", bell_first=True)
    if bell_status == 400:
        with pytest.raises(RuntimeError):
            await sending
        assert rig.web_push_bodies == []
        return
    assert (await sending)["result"] == "sent"
    title, message = push_text("fixture-bot", "No memories saved", "For 2 nights", None)
    assert bell_bodies(tool) == [{
        "pushId": "memory-update:3c70fba1-25db-4642-bfb7-5b9f19da9ec8", "botId": "fixture-bot",
        "userId": "fixture-user", "title": title, "message": message, "urgency": "normal",
        "link": "/bots/memory?bot=fixture-bot", "result": "notice"}]
    assert len(rig.web_push_bodies) == 1


def test_bell_link_keeps_only_the_app_path():
    assert notify_bell.bell_link(None) is None
    assert notify_bell.bell_link("/chat/nova") == "/chat/nova"
    assert notify_bell.bell_link("https://app.example.test/a/b?c=1") == "/a/b?c=1"
    assert notify_bell.bell_link("https://app.example.test") == "/"
    assert notify_bell.bell_link("/\\evil.example/x") is None
    assert notify_bell.bell_link("/a\tb") is None
    assert notify_bell.bell_link("https://app.example.test//evil.example/x") is None


# --- web push (TASK-2812) ---------------------------------------------------

@pytest.mark.anyio
async def test_web_push_alone_delivers_without_home_assistant(rig, store):
    rig.setting, rig.credentials, rig.web_push_result = None, None, "sent"
    receipt = await send(rig, store, title="Deploy", user_id="fixture-user")
    assert receipt["result"] == "sent" and receipt["services"] == {"web_push": "sent"}
    assert rig.requests == []
    assert rig.web_push_bodies == [{
        "userId": "fixture-user", "botId": "fixture-bot", "title": "Name-fixture-bot",
        "body": "Deploy\nApproval waiting", "url": "/chat/fixture-bot", "tag": "bawthub-fixture-bot",
        "urgency": "normal"}]


@pytest.mark.anyio
async def test_web_push_link_is_the_app_path(rig, store):
    rig.web_push_result = "sent"
    await send(rig, store, link="/tasks/TASK-1")
    assert rig.web_push_bodies[0]["url"] == "/tasks/TASK-1"


@pytest.mark.anyio
async def test_both_channels_and_mixed_results(rig, store):
    rig.web_push_result = "sent"
    receipt = await send(rig, store)
    assert receipt["services"] == {"web_push": "sent", "mobile_app_fixture": "sent"}
    rig.web_push_result = "webpush_error:failed"
    receipt = await send(rig, store, bot="other-bot")
    assert receipt["result"] == "partial:webpush_error:failed"
    # HA broken but a device got it: delivered, and counted toward limits.
    rig.web_push_result, rig.credentials = "sent", ConnectionUnavailable("not_connected", "home-assistant")
    receipt = await send(rig, store, bot="third-bot")
    assert receipt["result"] == "partial:ha_error:not_connected"


@pytest.mark.anyio
async def test_quiet_hours_and_limits_cover_web_push(rig, store):
    rig.setting = {"quiet_hours": {"start": "11:00", "end": "13:00",
                                   "timezone": "America/New_York"}}
    rig.web_push_result = "sent"
    assert (await send(rig, store))["result"] == "suppressed:quiet_hours"
    assert rig.web_push_bodies == []
    assert (await send(rig, store, urgency="high"))["result"] == "sent"
    later = await send(rig, store, urgency="high", at=NOON + timedelta(minutes=1))
    assert later["result"] == "suppressed:rate_limit" and len(rig.web_push_bodies) == 1


def test_web_push_channel_result():
    from llm_bawt.integrations.notify_web_push import channel_result
    assert channel_result({"devices": 0, "sent": 0}) == "no_devices"
    assert channel_result({}) == "no_devices"
    assert channel_result({"devices": 2, "sent": 2}) == "sent"
    assert channel_result({"devices": 2, "sent": 1}) == "partial:webpush_error"
    assert channel_result({"devices": 2, "sent": 0}) == "webpush_error:failed"


@pytest.mark.anyio
@pytest.mark.parametrize("respond,expected", [
    (lambda r: httpx.Response(200, json={"devices": 1, "sent": 1}), ("sent", 0)),
    (lambda r: httpx.Response(200, json={"devices": 2, "sent": 2, "rang": 1}), ("sent", 1)),
    (lambda r: httpx.Response(503, text="Approval waiting"), ("webpush_error:503", 0)),
    (lambda r: (_ for _ in ()).throw(httpx.ConnectError("down", request=r)),
     ("webpush_error:unreachable", 0)),
    (lambda r: (_ for _ in ()).throw(httpx.ReadTimeout("lost", request=r)), ("unknown", 0)),
    (lambda r: httpx.Response(200, text="not json"), ("unknown", 0)),
])
async def test_send_web_push_maps_transport_outcomes(respond, expected, caplog):
    from llm_bawt.integrations.notify_web_push import SEND_PATH, send_web_push
    seen = []

    def handler(request):
        seen.append(request)
        return respond(request)

    async with httpx.AsyncClient(base_url="http://bawthub.test",
                                 transport=httpx.MockTransport(handler)) as http:
        with caplog.at_level("WARNING"):
            assert await send_web_push({"body": "Approval waiting"}, http) == expected
    assert seen[0].url.path == SEND_PATH and "Approval waiting" not in caplog.text


@pytest.mark.anyio
async def test_notify_user_sends_web_push_to_the_callers_user(tool, rig, store):
    rig.web_push_result = "sent"
    tool.caller = signed("fixture-bot")
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi")
    assert receipt["result"] == "sent"
    assert rig.web_push_bodies[0]["userId"] == "fixture-user"


# --- a picture text (TASK-4260) ---------------------------------------------

PICTURE = "ma_" + "1" * 26


@pytest.fixture
def replying(tool, rig, store, monkeypatch):
    """A turn that is writing the reply ``reply-1``, on a phone with web push on."""
    from sqlalchemy import text
    with store.engine.begin() as conn:
        conn.execute(text("CREATE TABLE IF NOT EXISTS turn_logs (id TEXT, assistant_message_id TEXT)"))
        conn.execute(text("INSERT INTO turn_logs (id, assistant_message_id) VALUES ('turn-1', 'reply-1')"))
    monkeypatch.setattr(bot_access_identity, "current_turn_id", lambda bot_id, user_id: "turn-1")
    monkeypatch.setattr(notify_tools, "_is_reminder", lambda *args: False)
    tool.caller = signed("fixture-bot")
    rig.setting, rig.web_push_result = {}, "sent"
    return tool


async def push_picture():
    return await notify_tools.push_picture("fixture-bot", "wish you were here", PICTURE)


@pytest.mark.anyio
async def test_a_picture_is_pushed_from_the_bot_and_opens_its_reply(replying, rig):
    assert await push_picture() == "sent"
    link = "/chat/fixture-bot?message=reply-1"
    assert rig.web_push_bodies == [{
        "userId": "fixture-user", "botId": "fixture-bot", "title": "Name-fixture-bot",
        "body": "wish you were here", "url": link, "tag": f"bawthub-{PICTURE}", "urgency": "normal",
        "image": f"/api/chat/uploads/{PICTURE}/preview",
        "icon": "/api/llm/profiles/bot/fixture-bot/portrait"}]
    (bell,) = bell_bodies(replying)
    assert (bell["message"], bell["link"]) == ("wish you were here", link)


@pytest.mark.anyio
async def test_a_question_opens_its_part_of_the_reply(replying, rig):
    assert await notify_tools.push_question("fixture-bot", "tap", part="page-handoff") == "sent"
    [push] = rig.web_push_bodies
    assert push["url"] == "/chat/fixture-bot?message=reply-1&part=page-handoff" and "image" not in push


@pytest.mark.anyio
async def test_a_picture_from_a_bot_without_a_portrait_names_no_sender_picture(replying, rig):
    rig.portrait = None
    await push_picture()
    assert "icon" not in rig.web_push_bodies[0]


@pytest.mark.anyio
async def test_quiet_hours_reminders_and_a_missing_caller_hold_a_picture(replying, rig, monkeypatch):
    rig.setting = {"quiet_hours": {"start": "00:00", "end": "23:59", "timezone": "UTC"}}
    monkeypatch.setattr(notify.QuietHours, "active", lambda self, now: True)
    assert await push_picture() == "not sent (suppressed:quiet_hours)"
    rig.setting = {}
    monkeypatch.setattr(notify_tools, "_is_reminder", lambda *args: True)
    assert await push_picture() == "not sent (suppressed:reminder)"
    replying.caller = None
    assert await push_picture() == "not sent (refused:caller_unverified)"
    assert rig.web_push_bodies == [] and bell_bodies(replying) == []


# --- whether a push has anywhere to go (TASK-5070) ---------------------------

@pytest.mark.anyio
@pytest.mark.parametrize("setting, credentials, device, expected", [
    (None, None, False, False),
    (None, None, True, True),
    (None, None, None, None),  # BawtHub didn't answer
    ({"ha_services": ["mobile_app_a"]}, HACredentials("http://ha.example.test:8123", TOKEN), False, True),
    ({"ha_services": ["mobile_app_a"]}, None, False, False),  # listed, but Home Assistant isn't connected
    ({"ha_services": ["Bad Name"]}, None, False, None),
])
async def test_can_alert_counts_devices_and_home_assistant(rig, monkeypatch, setting, credentials, device, expected):
    rig.setting, rig.credentials = setting, credentials

    async def has_device(user_id):
        return device

    monkeypatch.setattr(notify_web_push, "has_device", has_device)
    assert await notify.can_alert(CONFIG, "fixture-user") is expected


@pytest.mark.anyio
async def test_devices_are_read_from_bawthubs_answer(monkeypatch):
    reply = {"hasDevice": True, "canRing": False}
    monkeypatch.setattr(notify_web_push, "bell_http", lambda: httpx.AsyncClient(
        base_url="http://bawthub.test", transport=httpx.MockTransport(lambda request: httpx.Response(200, json=reply))))
    assert (await notify_web_push.has_device("u"), await notify_web_push.can_ring("u")) == (True, False)
    del reply["hasDevice"]
    assert await notify_web_push.has_device("u") is None


# --- a call (TASK-4242) -----------------------------------------------------

@pytest.fixture
def asked(tool, rig, monkeypatch):
    """The user's own messages in this turn: what lets a bot ring them."""
    tool.caller, tool.asked = signed("fixture-bot"), "message-1"
    rig.setting = {"quiet_hours": {"start": "00:00", "end": "23:59", "timezone": "UTC"}}
    rig.web_push_result, rig.rang = "sent", 1
    monkeypatch.setattr(notify_tools, "ring_request", lambda *args: tool.asked)
    tool.can_ring = True

    async def can_ring(user_id):
        assert user_id == "fixture-user"
        return tool.can_ring

    monkeypatch.setattr(notify_web_push, "can_ring", can_ring)
    return tool


async def call(**kwargs):
    return await notify_tools.notify_user(bot_id="fixture-bot", message="You asked me to call", ring=True, **kwargs)


@pytest.mark.anyio
async def test_a_call_rings_as_the_bot_through_quiet_hours_and_opens_its_chat(asked, rig):
    receipt = await call(link="/tasks")
    assert receipt["result"] == "sent" and receipt["rang"] is True and "detail" not in receipt
    [body] = rig.web_push_bodies
    assert body["ring"] is True and body["urgency"] == "high" and body["userId"] == "fixture-user"
    assert (body["url"], body["icon"]) == ("/chat/fixture-bot?message=msg-1", rig.portrait)


@pytest.mark.anyio
async def test_a_bot_nobody_asked_cannot_ring(asked, rig, store):
    asked.asked = None
    receipt = await call()
    assert receipt["result"] == "refused:ring_not_asked" and "only the user can ask" in receipt["detail"]
    assert store.get(receipt["id"])["result"] == "refused:ring_not_asked"
    assert rig.web_push_bodies == [] and bell_bodies(asked) == []


@pytest.mark.anyio
async def test_one_message_is_one_ring_however_long_the_turn_runs(asked, rig, store):
    await call()
    with store.engine.begin() as conn:
        conn.exec_driver_sql("UPDATE notify_log SET created_at = created_at - 864000")
    again = await call(dedupe_key="another")
    assert again["result"] == "suppressed:dedupe" and "already has its call" in again["detail"]
    asked.asked = "message-2"
    assert (await call())["result"] == "sent"
    assert len(rig.web_push_bodies) == 2


@pytest.mark.anyio
async def test_the_bot_is_told_when_nothing_could_ring(asked, rig):
    rig.rang = 0
    receipt = await call()
    assert receipt["result"] == "sent" and receipt["rang"] is False
    assert "did not ring" in receipt["detail"] and "normal notification" in receipt["detail"]


@pytest.mark.anyio
async def test_a_call_no_device_can_ring_says_so_on_the_phone_and_in_the_bell(asked, rig):
    asked.can_ring, rig.rang = False, 0
    receipt = await call(title="Dentist")
    shown = "Couldn't ring you. Dentist\nYou asked me to call" + WHY
    [body] = rig.web_push_bodies
    [bell] = bell_bodies(asked)
    assert (body["title"], body["body"], body["urgency"]) == ("Name-fixture-bot", shown, "high") and "ring" not in body
    assert (bell["title"], bell["message"]) == ("Name-fixture-bot", shown)
    assert receipt["rang"] is False and "did not ring" in receipt["detail"]


@pytest.mark.anyio
@pytest.mark.parametrize("can_ring", [True, None])  # a device that can ring missed it, or nobody could check
async def test_a_call_that_did_not_ring_for_another_reason_keeps_its_plain_text(asked, rig, can_ring):
    asked.can_ring, rig.rang = can_ring, 0
    await call()
    assert rig.web_push_bodies[0]["body"] == bell_bodies(asked)[0]["message"] == "You asked me to call"


@pytest.mark.anyio
async def test_an_ordinary_push_never_rings(tool, rig):
    tool.caller, rig.web_push_result = signed("fixture-bot"), "sent"
    receipt = await notify_tools.notify_user(bot_id="fixture-bot", message="hi")
    assert "rang" not in receipt and not {"ring", "icon"} & set(rig.web_push_bodies[0])
