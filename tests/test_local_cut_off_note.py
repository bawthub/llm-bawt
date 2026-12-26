"""TASK-4327: a local model's reply cut off at its limit ends with the shared note.

The engine's reason travels bridge → final event → app, through the real code of each.
"""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest

from agent_bridge.events import AgentEventKind as Kind
from llm_bawt.clients.usage_hook import last_finish_reason
from llm_bawt.service.turn_terminal_fold import fold_retained_run
from llm_bawt.tools.cut_off_note import CUT_OFF_NOTE
from local_model_bridge import vllm_client
from local_model_bridge.llama_cpp_client import LlamaCppClient
from local_model_bridge.vllm_client import VLLMClient
from tests.support.turn_context import running_turn, stream_worker, turn_log_store
from tests.test_bridge_run_events import _backend
from tests.test_local_model_conversation import HISTORY, _client
from tests.test_local_model_load_use import _bridge, _events, _send
from tests.test_terminal_fold import event, replay

NOTED = f"Half an\n\n{CUT_OFF_NOTE}"


def _llama(monkeypatch, reason):
    client = LlamaCppClient.__new__(LlamaCppClient)
    monkeypatch.setattr(LlamaCppClient, "effective_max_tokens", 60)
    client.config = SimpleNamespace(TEMPERATURE=1, TOP_P=1)
    client.llm_model = SimpleNamespace(create_chat_completion=lambda **_: iter([
        {"choices": [{"delta": {"content": "Half an"}, "finish_reason": None}]},
        {"choices": [{"delta": {}, "finish_reason": reason}]},
    ]))
    return client


def _vllm(monkeypatch, reason):
    monkeypatch.setattr(vllm_client, "RequestOutputKind", SimpleNamespace(DELTA="delta"))
    monkeypatch.setattr(VLLMClient, "_create_sampling_params", lambda self, stop=None: None)
    steps = [("Half", None), (" an", reason)]

    def step():
        text, finish = steps.pop(0)
        return [SimpleNamespace(outputs=[SimpleNamespace(text=text, finish_reason=finish)])]

    client = VLLMClient.__new__(VLLMClient)
    client.llm_engine = SimpleNamespace(
        enqueue_chat=lambda **_: ["r"],
        llm_engine=SimpleNamespace(
            has_unfinished_requests=lambda: bool(steps), step=step,
            output_processor=SimpleNamespace(request_states={"r": SimpleNamespace()})))
    return client


def _bridge_events(client):
    """What the bridge publishes for one send answered by ``client``."""
    client.model_definition = {}

    async def go():
        bridge = _bridge(SimpleNamespace(get_client=lambda _alias: client))
        # Left on the inference thread by an earlier send.
        bridge._executor.submit(last_finish_reason.set, "length").result()
        await asyncio.wait_for(_send(bridge, "r", "b:u", "small"), 10)
        bridge._executor.shutdown(wait=True)
        return _events(bridge, "r")
    return asyncio.run(go())


@pytest.fixture
def app_turn(monkeypatch, tmp_path):
    """``app_turn(events)`` -> the text read live, and the saved turn."""
    def go(events):
        client = _client("local")
        client._backend = _backend(monkeypatch, events)
        store = turn_log_store(tmp_path / "turns.db")
        worker, _ctx, chunks, _ = stream_worker(
            store, monkeypatch, lambda *_a, **_k: client.stream_raw(HISTORY), running_turn(store))
        worker._stream_to_queue()
        return "".join(c for c in chunks if isinstance(c, str)), store.get_turn("A")
    return go


@pytest.mark.parametrize("engine", [_llama, _vllm])
@pytest.mark.parametrize("reason, text", [("length", NOTED), ("stop", "Half an")])
def test_the_engines_reason_decides_the_note_live_and_saved(monkeypatch, app_turn, engine, reason, text):
    events = _bridge_events(engine(monkeypatch, reason))
    [done] = [e for e in events if e.kind is Kind.ASSISTANT_DONE]
    assert (done.text, done.raw) == ("Half an", {"finish_reason": reason})
    live, row = app_turn(events)
    assert (live, row.response_text, row.status) == (text, text, "ok")


def test_an_engine_that_gives_no_reason_gets_no_note(monkeypatch, app_turn):
    events = _bridge_events(_llama(monkeypatch, None))
    assert not any("finish_reason" in (e.raw or {}) for e in events)
    assert app_turn(events)[0] == "Half an"


def test_an_agents_reply_is_never_judged_by_another_calls_reason(monkeypatch):
    client = _client("claude-code")
    client._backend = _backend(monkeypatch, [event(Kind.ASSISTANT_DONE, text="All of it.")])
    for _ in client.stream_raw(HISTORY):
        last_finish_reason.set("length")  # a utility call made during the turn
    assert last_finish_reason.get() is None


@pytest.mark.parametrize("reason, text", [("length", NOTED), ("stop", "Half an"), (None, "Half an")])
def test_a_reply_recovered_after_a_restart_ends_the_same_way(reason, text):
    result = fold_retained_run(replay(
        event(Kind.ASSISTANT_DONE, text="Half an", raw={"finish_reason": reason})))
    assert result.response_text == text
