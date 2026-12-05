"""TASK-2836 path C carry-back: the follow-up digest reaches the primary."""
import json
from types import SimpleNamespace

from llm_bawt.service import quota_fallback_digest as qd


class _Msg:
    def __init__(self, role, content):
        self.role, self.content = role, content


def test_digest_is_bounded_and_rendered_in_order():
    first = qd.build_digest(user_prompt="a" * 5000, reply="done one",
                            tool_details=[{"name": "Bash", "arguments": "ls", "result": "x"}])
    assert len(first["user"]) == 2000
    second = qd.build_digest(user_prompt="q2", reply="done two", tool_details=None)
    text = qd.render_digests([{**first, "id": "fallback-t1"}, {**second, "id": "fallback-t2"}])
    assert text.index("[fallback-t1]") < text.index("[fallback-t2]")
    assert "Bash(ls): completed" in text and "done two" in text


def _ctx(prompt="hello", thread="th1"):
    return SimpleNamespace(user_prompt=prompt, bot_id="b1", user_id="u1", turn_log_id="t9",
                           thread_binding={"thread_session_id": thread} if thread else None,
                           svc=SimpleNamespace(_turn_log_store=SimpleNamespace(engine=object())))


def test_claim_is_thread_scoped_and_skipped_without_a_thread(monkeypatch):
    calls = []
    monkeypatch.setattr(qd, "claim_digests", lambda *a, **k: calls.append(k) or [])
    msgs = [_Msg("user", "hello")]
    qd.apply_fallback_digests(_ctx(), SimpleNamespace(harness="codex"), msgs)
    assert calls[0]["thread_id"] == "th1"
    assert qd.apply_fallback_digests(_ctx(thread=None), SimpleNamespace(harness="codex"), msgs) is msgs
    assert len(calls) == 1


def test_only_codex_primary_claims(monkeypatch):
    calls = []
    monkeypatch.setattr(qd, "claim_digests", lambda *a, **k: calls.append(k) or [
        {"user": "u", "reply": "r", "tools": []}])
    msgs = [_Msg("user", "hello")]
    assert qd.apply_fallback_digests(_ctx(), SimpleNamespace(harness="claude-code"), msgs) is msgs
    assert calls == []
    out = qd.apply_fallback_digests(_ctx(), SimpleNamespace(harness="codex"), msgs)
    assert calls[0]["turn_id"] == "t9" and "secondary model handled" in out[-1].content
    assert msgs[-1].content == "hello"  # outbound copy only


def test_claim_failure_never_breaks_the_turn(monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("db")
    monkeypatch.setattr(qd, "claim_digests", boom)
    msgs = [_Msg("user", "hello")]
    assert qd.apply_fallback_digests(_ctx(), SimpleNamespace(harness="codex"), msgs) is msgs


class _Conn:
    def __init__(self, sink):
        self.sink = sink

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def execute(self, stmt, params):
        self.sink.append(params)


def _followup(status="completed", metadata=None):
    sink = []
    turns = {"t2": SimpleNamespace(status=status),
             "t1": SimpleNamespace(user_prompt="original ask")}
    store = SimpleNamespace(get_turn=turns.get,
                            engine=SimpleNamespace(begin=lambda: _Conn(sink)))
    record = SimpleNamespace(metadata=metadata if metadata is not None else {"quota_fallback_of": "t1"})
    disp = SimpleNamespace(store=SimpleNamespace(get=lambda _id: record))
    ctx = SimpleNamespace(
        request=SimpleNamespace(inter_bot_delivery_id="d1"), turn_log_id="t2",
        svc=SimpleNamespace(_turn_log_store=store, _inter_bot_dispatcher=disp),
        full_response_holder=["fixed it"], tool_call_details_holder=[])
    return ctx, sink


def test_completed_followup_records_digest_on_failed_turn():
    ctx, sink = _followup()
    assert qd.record_after_followup(ctx) is True
    assert sink[0]["id"] == "t1"
    assert json.loads(sink[0]["d"]) == {"user": "original ask", "reply": "fixed it", "tools": []}


def test_failed_or_unrelated_followup_records_nothing():
    ctx, sink = _followup(status="error")
    assert qd.record_after_followup(ctx) is False and sink == []
    ctx, sink = _followup(metadata={})
    assert qd.record_after_followup(ctx) is False and sink == []


def test_durable_terminal_ok_records_digest():
    ctx, sink = _followup(status="ok")
    assert qd.record_after_followup(ctx) is True and sink[0]["id"] == "t1"
