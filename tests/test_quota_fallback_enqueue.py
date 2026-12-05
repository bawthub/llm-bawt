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


def _ctx(code="usage_exhausted", status="error", harness="codex"):
    disp = _Dispatcher()
    turns = SimpleNamespace(get_turn=lambda _id: SimpleNamespace(status=status))
    svc = SimpleNamespace(_inter_bot_dispatcher=disp, _turn_log_store=turns)
    return SimpleNamespace(
        svc=svc, llm_bawt=SimpleNamespace(bot=SimpleNamespace(harness=harness)), bot_id="b1", user_id="u1", turn_log_id="t1", terminal_error_code=code,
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
    bot.secondary_endpoint_id = secondary
    ctx, disp = _ctx(code=code, status=status, harness=harness)
    assert qf.enqueue_after_failed_turn(ctx, cancelled=False) is None
    assert disp.store.calls == []


# --- executor (quota_fallback_execution) ---

from llm_bawt.agent_backends.claude_code import ClaudeCodeBackend  # noqa: E402
from llm_bawt.bot_identities import SYSTEM_BOT_ID  # noqa: E402
from llm_bawt.bots import Bot  # noqa: E402
from llm_bawt.service import quota_fallback_execution as qfx  # noqa: E402


def test_fallback_bot_runs_as_claude_on_secondary():
    primary = Bot(slug="b1", name="B", description="", system_prompt="", harness="codex",
                  agent_backend="codex", bot_type="agent", endpoint_id=3,
                  secondary_endpoint_id=7, agent_backend_config={"thread": "codex-thread"})
    adapted = qfx.QuotaFallbackLLMBawt._adapt_bot(None, primary)
    assert (adapted.harness, adapted.agent_backend, adapted.endpoint_id) == ("claude-code", "claude-code", 7)
    assert adapted.secondary_endpoint_id is None
    assert adapted.agent_backend_config == {"session_scope": "quota-fallback"}
    assert primary.agent_backend_config == {"thread": "codex-thread"}  # original untouched


def test_fallback_session_key_is_isolated():
    key = ClaudeCodeBackend._resolve_session_key
    assert key(None, {"bot_id": "b1", "user_id": "u1"}) == "b1:u1"
    assert key(None, {"bot_id": "b1", "user_id": "u1", "session_scope": "quota-fallback"}) == "b1:u1:quota-fallback"


def _svc(record):
    store = SimpleNamespace(get=lambda _id: record)
    return SimpleNamespace(_inter_bot_dispatcher=SimpleNamespace(store=store))


def test_fallback_record_selection():
    req = SimpleNamespace(inter_bot_delivery_id="d1", bot_id="b1")
    rec = SimpleNamespace(metadata={qf.METADATA_KEY: "t1"}, sender_bot_id=SYSTEM_BOT_ID, target_bot_id="b1")
    assert qfx.quota_fallback_record(_svc(rec), req) is rec
    plain = SimpleNamespace(metadata={}, sender_bot_id="x", target_bot_id="b1")
    assert qfx.quota_fallback_record(_svc(plain), req) is None
    forged = SimpleNamespace(metadata={qf.METADATA_KEY: "t1"}, sender_bot_id="other", target_bot_id="b1")
    with pytest.raises(ValueError):
        qfx.quota_fallback_record(_svc(forged), req)
