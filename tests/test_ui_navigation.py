"""TASK-2626: ``ui_navigate`` publishes one event and reports what a tab did."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import fakeredis.aioredis
import pytest

from llm_bawt import ui_navigation as nav
from llm_bawt.bot_access import BotAccessError
from llm_bawt.mcp_server import ui_tools

USER = "sample-user"
STREAM = f"events:vex:{USER}"


@pytest.mark.parametrize("raw,expected", [
    ("/tasks", "/tasks"),
    ("  /tasks?view=board#TASK-1  ", "/tasks?view=board#TASK-1"),
    ("/", "/"),
    ("https://example.com/tasks", None),
    ("//example.com/tasks", None),
    ("/\\example.com", None),
    ("tasks", None),
    ("javascript:alert(1)", None),
    ("/api/chat/proxy/v1/x", None),
    ("/api?x=1", None),
    ("/tasks\nx", None),
    ("/tasks/../voice", None),
    ("/tasks/../api/x", None),
    ("/tasks/%2e%2e/api", None),
    ("/tasks/./x", None),
    ("/tasks//x", None),
    ("/tasks%2f..%2fapi", None),
    ("/tasks%5capi", None),
    ("/tasks/%ff", None),
    ("/%61pi/x", None),
    ("/tasks/TASK-1/", "/tasks/TASK-1/"),
    ("/tasks?next=/../api", "/tasks?next=/../api"),
    ("", None),
    ("/" + "a" * nav.MAX_PATH, None),
])
def test_clean_path_accepts_only_in_app_paths(raw, expected):
    assert nav.clean_path(raw) == expected


def _event():
    return nav.new_event(bot_id="vex", user_id=USER, path="/tasks", reason="board")


async def _requested(client) -> dict:
    for _ in range(200):
        rows = await client.xrange(STREAM)
        if rows:
            return json.loads(rows[-1][1]["payload"])
        await asyncio.sleep(0.01)
    raise AssertionError("no event published")


async def _wait_with(acks, monkeypatch, *, first=0.5, upgrade=0.2, confirm=0.2):
    monkeypatch.setattr(nav, "FIRST_ACK_SECONDS", first)
    monkeypatch.setattr(nav, "UPGRADE_ACK_SECONDS", upgrade)
    monkeypatch.setattr(nav, "CONFIRM_SECONDS", confirm)
    client = fakeredis.aioredis.FakeRedis(decode_responses=True)
    event = _event()
    waiter = asyncio.create_task(nav.publish_and_wait(client, event))
    published = await _requested(client)
    for outcome in acks:
        assert await nav.record_ack(client, request_id=published["request_id"], bot_id="vex",
                                    user_id=USER, outcome=outcome)
    return (await waiter)[0], published, client


def test_publishes_one_user_scoped_event_and_returns_navigated(monkeypatch):
    outcome, published, _ = asyncio.run(_wait_with(["navigated"], monkeypatch))
    assert outcome == "navigated"
    assert published["_type"] == "ui_navigate" and published["path"] == "/tasks"
    assert published["bot_id"] == "vex" and published["user_id"] == USER
    assert nav.valid_request_id(published["request_id"])
    assert published["expires_in"] == nav.EVENT_TTL_SECONDS


def test_a_tab_that_navigated_wins_over_one_that_only_offered(monkeypatch):
    outcome, _, _ = asyncio.run(_wait_with(["offered", "navigated"], monkeypatch))
    assert outcome == "navigated"


def test_offered_only(monkeypatch):
    outcome, _, _ = asyncio.run(_wait_with(["offered"], monkeypatch))
    assert outcome == "offered"


@pytest.mark.parametrize("acks,expected", [
    (["claimed", "navigated"], "navigated"),
    # A tab that re-checked after its claim and stayed put: no move is claimed.
    (["claimed", "released"], "offered"),
    (["claimed", "released", "offered"], "offered"),
    # A claim that never confirms is not reported as a move.
    (["claimed"], "unconfirmed"),
    (["offered", "claimed"], "unconfirmed"),
    (["no_page"], "no_page"),
])
def test_only_an_observed_move_counts_as_navigated(monkeypatch, acks, expected):
    outcome, _, _ = asyncio.run(_wait_with(acks, monkeypatch, first=0.3, upgrade=0.1, confirm=0.1))
    assert outcome == expected


def test_a_pending_claim_extends_the_wait_until_it_confirms(monkeypatch):
    async def run():
        monkeypatch.setattr(nav, "FIRST_ACK_SECONDS", 0.1)
        monkeypatch.setattr(nav, "CONFIRM_SECONDS", 1.0)
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        event = _event()
        waiter = asyncio.create_task(nav.publish_and_wait(client, event))
        published = await _requested(client)
        rid = published["request_id"]
        assert await nav.record_ack(client, request_id=rid, bot_id="vex", user_id=USER, outcome="claimed")
        await asyncio.sleep(0.3)  # past FIRST_ACK_SECONDS; the claim keeps it open
        assert await nav.record_ack(client, request_id=rid, bot_id="vex", user_id=USER, outcome="navigated")
        assert await waiter == ("navigated", None)
    asyncio.run(run())


def test_no_answer_means_no_client(monkeypatch):
    outcome, _, _ = asyncio.run(_wait_with([], monkeypatch, first=0.2))
    assert outcome == "no_client"


def test_late_ack_after_the_tool_answered_is_refused(monkeypatch):
    """A tab replaying the event after no_client cannot claim (so cannot make) a move."""
    async def run():
        outcome, published, client = await _wait_with([], monkeypatch, first=0.1)
        assert outcome == "no_client"
        rid = published["request_id"]
        assert not await nav.record_ack(client, request_id=rid, bot_id="vex",
                                        user_id=USER, outcome="navigated")
        assert await client.exists(nav.request_key(rid), nav.ack_key(rid)) == 0
    asyncio.run(run())


def test_late_competing_tab_after_offered_is_refused(monkeypatch):
    async def run():
        outcome, published, client = await _wait_with(["offered"], monkeypatch, upgrade=0.1)
        assert outcome == "offered"
        assert not await nav.record_ack(client, request_id=published["request_id"],
                                        bot_id="vex", user_id=USER, outcome="navigated")
    asyncio.run(run())


def test_ack_landing_just_before_close_is_counted(monkeypatch):
    """An ack accepted after the wait ended but before the close still counts."""
    async def run():
        monkeypatch.setattr(nav, "FIRST_ACK_SECONDS", 0.1)
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        real_delete = client.delete
        event = _event()

        async def delete(*keys):
            if keys == (nav.request_key(event["request_id"]),):
                assert await nav.record_ack(client, request_id=event["request_id"],
                                            bot_id="vex", user_id=USER, outcome="navigated")
            return await real_delete(*keys)

        client.delete = delete
        assert await nav.publish_and_wait(client, event) == ("navigated", None)
    asyncio.run(run())


def test_ack_refuses_another_user_bot_or_unknown_request():
    async def run():
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        event = _event()
        await client.set(nav.request_key(event["request_id"]), nav.owner_value("vex", USER))
        rid = event["request_id"]
        assert not await nav.record_ack(client, request_id=rid, bot_id="vex",
                                        user_id="other-user", outcome="navigated")
        assert not await nav.record_ack(client, request_id=rid, bot_id="byte",
                                        user_id=USER, outcome="navigated")
        assert not await nav.record_ack(client, request_id="0" * 32, bot_id="vex",
                                        user_id=USER, outcome="navigated")
        assert await client.llen(nav.ack_key(rid)) == 0
    asyncio.run(run())


def _caller(monkeypatch, caller=None, error=False):
    from llm_bawt.mcp_server import bot_access_identity

    def trusted():
        if error:
            raise BotAccessError("caller_unavailable")
        return caller

    monkeypatch.setattr(bot_access_identity, "trusted_caller", trusted)


def _tool(monkeypatch, outcome="navigated", on_call=False, page=None, message_id=None):
    sent = []

    async def lookup(user_id, bot_id):
        return on_call

    async def asked_in(caller, live):
        return None, message_id

    async def publish(event):
        sent.append(event)
        return outcome, page

    monkeypatch.setattr(ui_tools, "_publish", publish)
    monkeypatch.setattr(ui_tools, "on_call", lookup)
    monkeypatch.setattr(ui_tools, "asked_in", asked_in)
    return sent


@pytest.mark.parametrize("outcome,phrase", [
    ("navigated", "now shows /tasks"),
    ("offered", "was not moved"),
    ("no_client", "was not moved"),
    ("unconfirmed", "don't assume"),
    ("no_page", "no page at /tasks"),
])
def test_tool_reports_the_outcome_for_the_signed_caller(monkeypatch, outcome, phrase):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch, outcome)
    result = asyncio.run(ui_tools.ui_navigate(bot_id="Vex", path=" /tasks ", reason="board"))
    assert result["outcome"] == outcome and result["path"] == "/tasks"
    assert phrase in result["message"]
    assert sent[0]["user_id"] == USER and sent[0]["bot_id"] == "vex"


@pytest.mark.parametrize("caller,error,expected", [
    (None, False, "caller_unverified"),
    (None, True, "caller_unverified"),
    (SimpleNamespace(bot_id="byte", user_id=USER), False, "caller_mismatch"),
])
def test_tool_refuses_unverified_or_mismatched_callers(monkeypatch, caller, error, expected):
    _caller(monkeypatch, caller, error)
    sent = _tool(monkeypatch)
    assert asyncio.run(ui_tools.ui_navigate(bot_id="vex", path="/tasks")) == {"error": expected}
    assert sent == []


def test_tool_refuses_external_urls_before_publishing(monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch)
    result = asyncio.run(ui_tools.ui_navigate(bot_id="vex", path="https://example.com/"))
    assert "in-app path" in result["error"] and sent == []


def test_tool_reports_publish_failure_without_claiming_a_move(monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))

    _tool(monkeypatch)

    async def broken(event):
        raise ConnectionError("down")

    monkeypatch.setattr(ui_tools, "_publish", broken)
    result = asyncio.run(ui_tools.ui_navigate(bot_id="vex", path="/tasks"))
    assert "not moved" in result["error"]


def test_task_opens_the_card_popup_in_place_without_a_path(monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch, "navigated")
    result = asyncio.run(ui_tools.ui_navigate(bot_id="vex", task=" task-12 ", path="/tasks"))
    assert result["task"] == "TASK-12" and result["path"] is None
    assert "TASK-12 popup" in result["message"]
    assert sent[0]["task"] == "TASK-12" and sent[0]["path"] == ""


def test_tool_refuses_a_bad_task_or_no_target(monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch)
    assert "task must be" in asyncio.run(ui_tools.ui_navigate(bot_id="vex", task="../x"))["error"]
    assert "task=TASK-N" in asyncio.run(ui_tools.ui_navigate(bot_id="vex"))["error"]
    assert sent == []


@pytest.mark.parametrize("path,opened", [
    ("/avatar", "/avatar/vex"), ("/chat", "/chat/vex"), ("/avatar/byte", "/avatar/byte"), ("/tasks", "/tasks"),
])
def test_bare_avatar_and_chat_mean_the_calling_bots_own(monkeypatch, path, opened):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch)
    assert asyncio.run(ui_tools.ui_navigate(bot_id="vex", path=path))["path"] == opened
    assert sent[0]["path"] == opened


@pytest.mark.parametrize("live", [True, False])
def test_the_event_says_whether_the_user_is_on_a_call_with_the_bot(monkeypatch, live):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch, on_call=live)
    asyncio.run(ui_tools.ui_navigate(bot_id="vex", path="/tasks"))
    assert sent[0]["on_call"] is live


@pytest.mark.parametrize("message_id", ["m1", None])
def test_the_event_names_the_message_a_typed_request_came_in(monkeypatch, message_id):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    sent = _tool(monkeypatch, message_id=message_id)
    asyncio.run(ui_tools.ui_navigate(bot_id="vex", path="/chat/byte"))
    assert sent[0]["message_id"] == message_id


def test_the_page_a_tab_ended_on_reaches_the_tool(monkeypatch):
    async def run():
        monkeypatch.setattr(nav, "UPGRADE_ACK_SECONDS", 0.1)
        client = fakeredis.aioredis.FakeRedis(decode_responses=True)
        waiter = asyncio.create_task(nav.publish_and_wait(client, _event()))
        rid = (await _requested(client))["request_id"]
        for ack in (nav.ack_text("offered", "/tasks"), nav.ack_text("claimed", None),
                    nav.ack_text("navigated", "/tasks/relay?q=a b")):
            assert await nav.record_ack(client, request_id=rid, bot_id="vex", user_id=USER, outcome=ack)
        assert await waiter == ("navigated", "/tasks/relay?q=a b")
    asyncio.run(run())


def test_an_ack_keeps_only_an_in_app_page():
    assert nav.ack_text("navigated", "https://example.com/") == "navigated"
    assert nav.ack_text("no_page", None) == "no_page"


def test_tool_reports_the_page_the_user_ended_on_after_a_redirect(monkeypatch):
    _caller(monkeypatch, SimpleNamespace(bot_id="vex", user_id=USER))
    _tool(monkeypatch, page="/settings/phone-app")
    result = asyncio.run(ui_tools.ui_navigate(bot_id="vex", path="/tools/settings/phone-app"))
    assert result["path"] == "/settings/phone-app"
    assert result["message"] == "The user's app view now shows /settings/phone-app."
