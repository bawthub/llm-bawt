"""TASK-2836 path C: the failed-turn follow-up enqueue."""
from types import SimpleNamespace

import pytest

from llm_bawt.service import quota_fallback as qf


class _Store:
    engine = object()

    def __init__(self):
        self.calls = []

    def enqueue(self, **kw):
        self.calls.append(kw)
        dup = any(c["idempotency_key"] == kw["idempotency_key"] for c in self.calls[:-1])
        return SimpleNamespace(id="d1", target_bot_id=kw["target_bot_id"]), dup


class _Dispatcher:
    def __init__(self):
        self.store = _Store()
        self.woken = []

    def wake(self, bot):
        self.woken.append(bot)

    def announce_admitted(self, record):
        self.woken.append(record.target_bot_id)


def _ctx(code="usage_exhausted", status="error"):
    disp = _Dispatcher()
    turns = SimpleNamespace(get_turn=lambda _id: SimpleNamespace(status=status))
    svc = SimpleNamespace(_inter_bot_dispatcher=disp, _turn_log_store=turns)
    return SimpleNamespace(
        svc=svc, bot_id="b1", user_id="u1", turn_log_id="t1", terminal_error_code=code,
        user_prompt="do the thing",
        tool_call_details_holder=[{"name": "Bash", "arguments": "ls", "result": "ok"},
                                  {"name": "Edit", "arguments": "x"}],
    ), disp


@pytest.fixture
def bot(monkeypatch):
    b = SimpleNamespace(secondary_endpoint_id=7, harness="codex")
    monkeypatch.setattr("llm_bawt.bots.get_bot", lambda slug: b)
    return b


def test_enqueues_once_with_idempotency_key(bot):
    ctx, disp = _ctx()
    assert qf.enqueue_after_failed_turn(ctx, cancelled=False) is not None
    qf.enqueue_after_failed_turn(ctx, cancelled=False)
    calls = disp.store.calls
    assert {c["idempotency_key"] for c in calls} == {"fallback:t1"}
    msg = calls[0]["message"]
    assert "do the thing" in msg and "Bash(ls): completed" in msg
    assert "Edit(x): outcome unknown" in msg
    assert calls[0]["metadata"][qf.METADATA_KEY] == "t1"


@pytest.mark.parametrize("kw", [
    {"cancelled": True},
])
def test_not_on_stop(bot, kw):
    ctx, disp = _ctx()
    assert qf.enqueue_after_failed_turn(ctx, **kw) is None
    assert disp.store.calls == []


@pytest.mark.parametrize("code,status,secondary,harness", [
    ("rate_limited", "error", 7, "codex"),
    ("usage_exhausted", "completed", 7, "codex"),
    ("usage_exhausted", "error", None, "codex"),
    ("usage_exhausted", "error", 7, "claude-code"),
])
def test_skips_ineligible(bot, code, status, secondary, harness):
    bot.secondary_endpoint_id, bot.harness = secondary, harness
    ctx, disp = _ctx(code=code, status=status)
    assert qf.enqueue_after_failed_turn(ctx, cancelled=False) is None
    assert disp.store.calls == []
