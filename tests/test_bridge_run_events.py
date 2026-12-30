"""Bridge run events become stream items and one accumulated result (TASK-3974)."""
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from agent_bridge.events import AgentEvent, AgentEventKind as Kind
from llm_bawt.agent_backends import agent_bridge
from llm_bawt.agent_backends.bridge_run_events import AgentTurnError, RunEventTranslator

AT = datetime(2026, 1, 1, tzinfo=timezone.utc)
# Written to their own record, or settled, by the reader; they add no item here.
RECORD_ONLY = {Kind.APPROVAL_DECISION, Kind.RUN_ACCEPTED, Kind.STEER_LIFECYCLE}


def event(kind, seq=1, **values):
    return AgentEvent(event_id=f"e{seq}", session_key="s", run_id="r", origin="test", kind=kind,
                      seq=seq, timestamp=AT, **values)


def run(*events, **options):
    translator = RunEventTranslator("claude-code", "r", **options)
    return translator, [item for e in events for item in translator.translate(e)]


def test_every_streamed_event_kind_has_a_translation():
    ignored = {kind for kind in Kind if kind not in RunEventTranslator._HANDLERS}
    assert RECORD_ONLY <= ignored
    assert not {k for k in ignored - RECORD_ONLY if k.value.startswith(("assistant", "tool", "subagent", "run_term"))}


@pytest.mark.parametrize("deltas,done,streamed,saved", [
    (["ab"], "ab", ["ab"], "ab"),
    (["ab"], "abcd", ["ab", "cd"], "abcd"),
    ([], "abcd", ["abcd"], "abcd"),
    (["ab"], "ab \n", ["ab"], "ab"),            # whitespace only: nothing missing
    (["xy"], "abcd", ["xy", "cd"], "abcd"),      # mismatch: the saved text is the complete reply
    (["wxyz"], "ab", ["wxyz"], "wxyz"),          # shorter than what streamed: keep the stream
])
def test_done_supplies_only_the_text_that_did_not_stream(deltas, done, streamed, saved):
    translator, items = run(*[event(Kind.ASSISTANT_DELTA, text=d) for d in deltas],
                            event(Kind.ASSISTANT_DONE, text=done))
    assert items == streamed
    assert translator.text == saved


def test_done_items_keep_their_order():
    translator, items = run(event(
        Kind.ASSISTANT_DONE, text="hi", model="m", token_usage={"input": 1},
        attachments=[{"asset_id": "a"}], raw={"end_reason": "aborted"}))
    assert [i if isinstance(i, str) else i["event"] for i in items] == [
        "turn_cancelled", "metadata", "token_usage", "attachments", "hi"]
    assert translator.upstream_model == "m"


def test_parallel_tools_match_their_own_results():
    translator, items = run(
        event(Kind.TOOL_START, tool_name="Read", tool_use_id="a", tool_arguments={"p": 1}),
        event(Kind.TOOL_START, tool_name="Grep", tool_use_id="b"),
        event(Kind.TOOL_END, tool_use_id="a", tool_result="one"),
        event(Kind.TOOL_END, tool_use_id="b"),
    )
    assert [(i["name"], i["result"]) for i in items[2:]] == [("Read", "one"), ("Grep", "(completed)")]
    assert [c.result for c in translator.tool_calls] == ["one", "(completed)"]


@pytest.mark.parametrize("kind", [Kind.TOOL_PENDING, Kind.TOOL_START])
def test_only_a_run_read_back_stamps_tool_times(kind):
    start = event(kind, tool_name="Read", tool_use_id="a")
    assert "ts" not in run(start)[1][0]
    assert run(start, stamp_tools=True)[1][0]["ts"] == AT.timestamp()


def test_an_error_is_held_so_later_events_still_translate():
    translator, items = run(
        event(Kind.ERROR, text="limit", token_usage={"input": 2},
              raw={"error_code": "usage_exhausted", "provider": "claude"}),
        event(Kind.FILE_CHANGED, raw={"file": {"path": "a"}}),
        event(Kind.RUN_TERMINAL),
    )
    assert [i["event"] for i in items] == ["token_usage", "file_changed"]
    assert isinstance(translator.error, AgentTurnError)
    assert (str(translator.error), translator.error.error_code) == ("claude-code error: limit", "usage_exhausted")
    assert translator.token_usage == {"input": 2}
    assert translator.terminal_seen


def _backend(monkeypatch, events):
    class Subscriber:
        def __init__(self, url):
            self._redis = None

        async def connect(self):
            pass

        async def close(self):
            pass

        async def send_command(self, **kwargs):
            pass

        async def subscribe_run(self, request_id, **kwargs):
            for item in events:
                yield item

    monkeypatch.setattr(agent_bridge, "get_agent_subscriber",
                        lambda: SimpleNamespace(_redis_url="redis://fixture.invalid/0"))
    monkeypatch.setattr("agent_bridge.subscriber.RedisSubscriber", Subscriber)
    return agent_bridge.AgentBridgeBackend()


def test_a_failed_reset_record_stops_the_run_before_its_reply_shows(monkeypatch):
    from llm_bawt.service.session_lifecycle.receipt import NewSessionReceipt

    def refuse(*args, **kwargs):
        raise RuntimeError("not recorded")

    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", lambda config: object())
    monkeypatch.setattr(NewSessionReceipt, "record_provider_ack", refuse)
    backend = _backend(monkeypatch, [
        event(Kind.ASSISTANT_DONE, text="Restored", raw={"new_session_ack": {"clean_start": True}})])
    items = []
    with pytest.raises(RuntimeError, match="not recorded"):
        for item in backend.stream_raw("/new", {"session_key": "s", "house": "h"}):
            items.append(item)
    assert items == []


def test_the_run_error_is_raised_after_everything_before_it_streamed(monkeypatch):
    backend = _backend(monkeypatch, [
        event(Kind.ERROR, text="boom"), event(Kind.ASSISTANT_DELTA, text="tail")])
    items = []
    with pytest.raises(AgentTurnError, match="agent-bridge error: boom"):
        for item in backend.stream_raw("hi", {"session_key": "s", "house": "h"}):
            items.append(item)
    assert items == ["tail"]
    assert backend.get_last_stream_result().raw["termination_reason"] == "error"
