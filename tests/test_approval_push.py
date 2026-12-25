"""One phone push for an approval only the person can decide (TASK-4267).

No live phones, Home Assistant or production DB.
"""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace

import pytest

from llm_bawt.integrations import approval_push, notify, notify_web_push
from llm_bawt.integrations.notify_store import NotifyStore
from tests.sqlite_support import fast_sqlite_engine
from tests.store_tables import create_store_tables
from tests.support.turn_context import turn_context

ORIGIN = "https://app.example.test"
CONFIG = SimpleNamespace(PUBLIC_ORIGIN=ORIGIN)
SECRET = "plum-lantern"


def _card(**over):
    return {"_type": "tool_approval_required", "request_id": "req-1", "bot_id": "fixture-bot",
            "user_id": "fixture-user", "tool_name": "ops_run", "label": "Restart fixture",
            "subject": f"run {SECRET}", "prompt": f"Allow {SECRET}?",
            "arguments": {"note": SECRET}, "request_kind": "mcp", "delegated": False, **over}


@pytest.fixture
def pushes(monkeypatch, tmp_path):
    """The real notifier and its log; only the device send is recorded."""
    engine = create_store_tables(fast_sqlite_engine(tmp_path / "push.db"))
    sent: list[dict] = []

    async def web_push(body):
        sent.append(body)
        return notify_web_push.WebPushReply("sent")

    class Settings:
        def __init__(self, config):
            pass

        def get_scope_settings(self, scope_type, scope_id):
            return {"notify": {}}

    monkeypatch.setattr(approval_push, "get_shared_engine", lambda config: engine)
    monkeypatch.setattr(notify, "RuntimeSettingsStore", Settings)
    monkeypatch.setattr(notify, "sender_name", lambda bot_id: "Fixture")
    monkeypatch.setattr(notify_web_push, "send_web_push", web_push)
    return SimpleNamespace(sent=sent, store=NotifyStore(engine))


def test_a_person_only_approval_pushes_once_and_opens_itself(pushes):
    for _ in range(2):
        asyncio.run(approval_push.push_approval(CONFIG, _card()))
    [body] = pushes.sent
    assert body["userId"] == "fixture-user"
    assert "Needs your approval: Restart fixture" in body["body"]
    assert body["url"].endswith("/chat/fixture-bot?approval=req-1")
    assert SECRET not in json.dumps(body)


def test_every_approval_gets_through_after_other_pushes(pushes):
    """TASK-4274: past both rate limits, each once, none replacing another on the phone."""
    log = pushes.store
    for i in range(8):
        log.record("fixture-bot", "normal", f"selfie {i}", None, "sent")
    for request_id in ("req-1", "req-2", "req-2", "req-3"):
        asyncio.run(approval_push.push_approval(CONFIG, _card(request_id=request_id)))
    assert [body["url"].rpartition("=")[2] for body in pushes.sent] == ["req-1", "req-2", "req-3"]
    assert len({body["tag"] for body in pushes.sent} | {"bawthub-fixture-bot"}) == 4


def test_two_approvals_from_one_bot_link_to_their_own_card():
    assert approval_push.approval_link("a b", "x/1&y") == "/chat/a%20b?approval=x%2F1%26y"


def test_an_approval_a_bot_will_decide_never_pushes(pushes):
    asyncio.run(approval_push.push_approval(CONFIG, _card(delegated=True)))
    assert pushes.sent == []


@pytest.mark.parametrize("tool,expected", [
    ("Bash", "Needs your approval: run a command"),
    ("Write", "Needs your approval: use Write"),
    ("", "Needs your approval: use a tool"),
])
def test_a_harness_tool_never_quotes_its_command(tool, expected):
    card = _card(tool_name=tool, label=f"rm {SECRET}")
    del card["request_kind"]
    assert approval_push.approval_message(card) == expected


def test_a_failed_push_is_logged_not_raised(pushes, monkeypatch, caplog):
    def broken(config):
        raise RuntimeError("no database")

    monkeypatch.setattr(approval_push, "get_shared_engine", broken)
    asyncio.run(approval_push.push_approval(CONFIG, _card()))
    assert "Could not push approval req-1" in caplog.text


def test_an_mcp_card_is_pushed_and_still_published(monkeypatch):
    from llm_bawt.mcp_server import approval_interceptor

    seen = []

    async def push(config, card):
        seen.append(("push", config, card))

    monkeypatch.setattr(approval_push, "push_approval", push)
    monkeypatch.setattr(approval_interceptor, "publish_ui_event",
                        lambda bot, user, payload, config: seen.append(("event", config, payload)))
    server = approval_interceptor.ApprovalAwareFastMCP("test")
    server._approval_config = CONFIG
    card = _card()
    asyncio.run(server._publish_approval_required(card))
    assert sorted(kind for kind, *_ in seen) == ["event", "push"]
    assert all(config is CONFIG and payload is card for _, config, payload in seen)


def test_a_harness_card_is_pushed_from_the_worker_thread(monkeypatch):
    from llm_bawt.service import turn_stream_publish

    pushed, events = [], []

    async def push(config, card):
        pushed.append((config, card))

    monkeypatch.setattr(turn_stream_publish, "push_approval", push)

    async def run():
        store = SimpleNamespace(requests=SimpleNamespace(record_request=lambda **_kw: None))
        publisher = turn_stream_publish.TurnStreamPublishMixin()
        publisher.ctx = turn_context(
            svc=SimpleNamespace(_tool_approval_policy_store=store, config=CONFIG),
            request=SimpleNamespace(session_id=None), loop=asyncio.get_running_loop())
        publisher._publish_event_direct = events.append
        chunk = {"tool_use_id": "t1", "tool_name": "Bash", "arguments": {"command": SECRET}}
        for _ in range(2):
            await asyncio.to_thread(publisher._persist_publish_approval, chunk)
        await asyncio.sleep(0)

    asyncio.run(run())
    assert [(config, card["request_id"]) for config, card in pushed] == [(CONFIG, "t1")]
    assert [event["request_id"] for event in events] == ["t1"]
