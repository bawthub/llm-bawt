"""TASK-2836 path C: the failed-turn follow-up enqueue."""
from types import SimpleNamespace

import pytest

from llm_bawt.service import quota_fallback as qf
from tests.support.turn_context import turn_context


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


import json  # noqa: E402

_EXIT = {"backend": "codex", "request_id": "r1", "source": "a", "exited": True}


def _row(status="error", exit_record=_EXIT, request_id="r1", backend="codex",
         code="usage_exhausted"):
    rj = json.dumps({"execution_exit": exit_record}) if exit_record is not None else None
    return SimpleNamespace(id="t1", status=status, request_json=rj, agent_request_id=request_id,
                           agent_backend=backend, error_code=code, ended_at=1,
                           bot_id="b1", user_id="u1", user_prompt="do the thing",
                           history_session_id="th1", tool_calls_json=None)


class _Catalog:
    def resolve_endpoint(self, endpoint_id, harness):
        return SimpleNamespace(ref=f"ep-{endpoint_id}@{harness}")


def _ctx(code="usage_exhausted", status="error", harness="codex", row=None, tools=None):
    disp = _Dispatcher()
    row = row or _row(status, backend=harness, code=code)
    turns = SimpleNamespace(get_turn=lambda _id: row)
    svc = SimpleNamespace(_inter_bot_dispatcher=disp, _turn_log_store=turns,
                          config=SimpleNamespace(ensure_model_catalog=_Catalog))
    return turn_context(
        svc=svc, llm_bawt=SimpleNamespace(bot=SimpleNamespace(harness=harness)), bot_id="b1", user_id="u1", turn_log_id="t1", terminal_error_code=code,
        user_prompt="do the thing",
        tool_calls=tools if tools is not None else [
            {"name": "Bash", "arguments": "ls", "result": "ok"}],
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
    meta = calls[0]["metadata"]
    assert meta[qf.METADATA_KEY] == "t1"
    # The admitted bundle and the canonical thread are pinned at enqueue.
    assert (meta["secondary_endpoint_id"], meta["secondary_endpoint_ref"]) == (7, "ep-7@claude-code")
    assert calls[0]["payload"]["session_id"] == "th1"


def test_sweep_admits_from_the_committed_row_alone(bot, monkeypatch):
    row = _row()
    monkeypatch.setattr(qf, "load_tool_details", lambda engine, turn_id: [
        {"name": "Bash", "arguments": "ls", "result": "ok"}])
    disp = _Dispatcher()
    cfg = SimpleNamespace(ensure_model_catalog=_Catalog)
    assert qf.enqueue_for_turn(row, dispatcher=disp, config=cfg) is not None
    assert "Bash(ls): completed" in disp.store.calls[0]["message"]
    row.ended_at = None  # not yet terminal: never admitted
    assert qf.enqueue_for_turn(row, dispatcher=_Dispatcher(), config=cfg) is None


@pytest.mark.parametrize("row", [
    _row(exit_record=None),
    _row(exit_record={}),
    _row(exit_record={**_EXIT, "exited": False}),
    _row(exit_record={**_EXIT, "request_id": "other"}),
    _row(exit_record={**_EXIT, "backend": "claude-code"}),
    _row(exit_record={**_EXIT, "source": "guess"}),
    _row(request_id=None),
])
def test_refuses_without_exact_exit_proof(bot, row):
    ctx, disp = _ctx(row=row)
    assert qf.enqueue_after_failed_turn(ctx, cancelled=False) is None
    assert disp.store.calls == []


def test_refuses_when_a_tool_lacks_a_result(bot):
    ctx, disp = _ctx(tools=[{"name": "Bash", "arguments": "ls", "result": "ok"},
                            {"name": "Edit", "arguments": "x"}])
    assert qf.enqueue_after_failed_turn(ctx, cancelled=False) is None
    assert disp.store.calls == []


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


def test_executor_uses_the_admitted_endpoint_only():
    rec = SimpleNamespace(metadata={"secondary_endpoint_ref": "ep-7@claude-code"})
    assert qfx.admitted_endpoint_ref(rec) == "ep-7@claude-code"
    with pytest.raises(ValueError):
        qfx.admitted_endpoint_ref(SimpleNamespace(metadata={}))


def test_row_path_without_an_engine_fails_closed(bot):
    """Review cmxaw5f9o: no readable tool records means unknown effects."""
    cfg = SimpleNamespace(ensure_model_catalog=_Catalog)
    assert qf.enqueue_for_turn(_row(), dispatcher=_Dispatcher(), config=cfg) is None
