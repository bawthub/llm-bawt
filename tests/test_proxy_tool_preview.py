"""TASK-5024: a held-back call is shown while it is written, and only shown."""
import asyncio
import json
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest

from agent_bridge.events import AgentEventKind as Kind
from agent_bridge.partial_json import PartialArgs
from claude_code_bridge.proxy import routes
from claude_code_bridge.proxy.request_context import ProxyRequestContext
from claude_code_bridge.proxy.retry import RetryBudgetRegistry
from claude_code_bridge.proxy.stream import TranslatorState, responses_to_anthropic_sse
from claude_code_bridge.proxy.tool_recovery import CARRIER_NAME
from claude_code_bridge.proxy_runs import ProxyRuns
from claude_code_bridge.send_stream_events import StreamBlockState
from tests import virtual_clock
from tests.test_proxy_progress_recovery import MODEL, Harness
from tests.test_proxy_tool_recovery import BODY, stalled_frames
from tests.test_proxy_truncated_tools import adapter_source
from tests.test_tool_event_interceptor import _make


@pytest.fixture(autouse=True)
def _every_fragment(monkeypatch):
    monkeypatch.setattr("agent_bridge.partial_json.PARTIAL_ARGS_INTERVAL_S", 0)


def call(n, *parts, whole=None):
    item = NS(type="function_call", id=f"item-{n}", call_id=f"call-{n}", name="Bash")
    return [
        NS(type="response.output_item.added", item=item),
        *[NS(type="response.function_call_arguments.delta", item_id=item.id, delta=part) for part in parts],
        NS(type="response.function_call_arguments.done", item_id=item.id, arguments=whole or "".join(parts)),
        NS(type="response.output_item.done", item=item),
    ]


COMPLETED = NS(type="response.completed", response=NS(status="completed", usage=None))
CUT_OFF = NS(type="response.incomplete",
             response=NS(incomplete_details=NS(reason="max_output_tokens"), usage=None))


async def run_route(source):
    """The route's log in order: ("shown"|"ended", status) and ("sent", payload)."""
    log = []
    context = ProxyRequestContext(
        request_id="turn", provider="fixture",
        status_callback=lambda _id, status: log.append(("status", status)))

    class Adapter:
        def account_hash(self):
            return "fixture"

        def call(self, *_):
            return source(context)

    async for frame in routes._proxy_iter(Adapter(), {}, "m", provider="fixture", context=context):
        log += [("sent", json.loads(line[5:])) for line in frame.splitlines() if line.startswith(b"data:")]
    return log


def responses(*events):
    async def source(context):
        async def upstream():
            for event in events:
                yield event
        async for frame in responses_to_anthropic_sse(
                upstream(), "m", state=TranslatorState(), request_context=context):
            yield frame
    return source


def previews(log):
    return [s for kind, s in log if kind == "status" and s["state"].startswith("tool_preview")]


def sent_tools(log):
    return [p for kind, p in log if kind == "sent" and p.get("content_block", {}).get("type") == "tool_use"]


def test_calls_are_shown_as_written_and_sent_only_when_the_response_is_whole():
    log = asyncio.run(run_route(responses(
        *call(0, '{"command":"ec', 'ho hi"}'), *call(1, whole='{"command":"ls"}'), COMPLETED)))
    shown = [s for s in previews(log) if s["state"] == "tool_preview"]
    # The first call grows, once. The cleaned copy sent at its end isn't added again.
    assert [s["arguments"] for s in shown] == [
        {}, {"command": "ec"}, {"command": "echo hi"}, {}, {"command": "ls"}]
    first, second = sent_tools(log)
    assert [s["tool_use_id"] for s in shown] == [first["content_block"]["id"]] * 3 + [second["content_block"]["id"]] * 2
    start = next(p for kind, p in log if kind == "sent" and p["type"] == "message_start")
    assert {s["response_id"] for s in shown} == {start["message"]["id"]}
    assert log.index(("status", shown[-1])) < log.index(("sent", first))
    assert previews(log)[-1] == {"state": "tool_preview_ended", "response_id": start["message"]["id"], "withdrawn": False}


def test_a_preview_that_fails_leaves_the_response_unchanged(monkeypatch):
    def sent(*parts):
        log = asyncio.run(run_route(responses(*call(0, *parts), COMPLETED)))
        return [p for kind, p in log if kind == "sent" and p["type"] != "message_start"]

    # Nested past what Python can parse, under the preview's size cap.
    deep = ['{"a":' + "[" * 10_000, "1", "]" * 10_000 + "}"]
    plain = ['{"command":"ec', 'ho hi"}']
    expected = sent(*plain)
    assert PartialArgs().add(deep[0]) is None
    with_deep = sent(*deep)
    monkeypatch.setattr(PartialArgs, "add", Mock(side_effect=RuntimeError("display")))

    def ids_removed(payloads):
        return [{**p, "content_block": {**p["content_block"], "id": ""}} if "content_block" in p else p
                for p in payloads]
    assert ids_removed(sent(*plain)) == ids_removed(expected)
    assert ids_removed(sent(*deep)) == ids_removed(with_deep)


@pytest.mark.parametrize("ending", [[CUT_OFF], []])
def test_a_response_that_dies_withdraws_its_call_and_sends_none(ending):
    log = asyncio.run(run_route(responses(*call(0, '{"command":"rm', ' x"}'), *ending)))
    assert sent_tools(log) == []
    assert any(s.get("arguments") for s in previews(log))
    assert previews(log)[-1]["withdrawn"] is True
    assert sum(s["state"] == "tool_preview_ended" for s in previews(log)) == 1


def test_a_cancelled_response_withdraws_its_call():
    async def run():
        statuses = []
        context = ProxyRequestContext(request_id="turn", provider="fixture",
                                      status_callback=lambda _id, status: statuses.append(status))

        async def hang(*_):
            async for frame in responses(*call(0, '{"command":"sleep 1"}')[:2], NS(type="response.queued"))(context):
                yield frame
                if b"ping" in frame:
                    await asyncio.Event().wait()

        adapter = NS(account_hash=lambda: "fixture", call=hang)

        async def read():
            async for _ in routes._proxy_iter(adapter, {}, "m", provider="fixture", context=context):
                pass
        task = asyncio.create_task(read())
        while not any(s.get("arguments") for s in statuses):
            await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        assert statuses[-1] == {"state": "tool_preview_ended", "response_id": statuses[-1]["response_id"], "withdrawn": True}
    asyncio.run(asyncio.wait_for(run(), 5))


def test_the_replacement_of_a_stalled_call_comes_after_its_withdrawal(monkeypatch):
    async def run():
        h = Harness(monkeypatch, "sse", stalled_frames(), [])
        seen = []
        h.context.status_callback = lambda _id, status: seen.append(status["state"])
        try:
            async for frame in routes._proxy_iter(
                    h.adapter, BODY, MODEL, provider="openai_chatgpt", context=h.context,
                    budgets=(b := RetryBudgetRegistry()), fingerprint=b.fingerprint(BODY, "openai_chatgpt", MODEL)):
                if CARRIER_NAME.encode() in frame:
                    seen.append("carrier")
        finally:
            await h.adapter.close()
        assert "tool_preview" in seen
        assert seen.index("tool_preview_ended") < seen.index("carrier")
        assert seen.count("tool_preview_ended") == 1
    virtual_clock.run_timing(run())


def test_anthropic_shaped_upstreams_are_shown_too():
    log = asyncio.run(run_route(lambda _context: adapter_source("native", "tool_use")))
    assert [s.get("arguments") for s in previews(log)] == [{}, {"value": "café"}, None]


def shown(status="msg_1", tool="tu1", arguments=None, first_index=1):
    return {"state": "tool_preview", "response_id": status, "first_index": first_index,
            "tool_use_id": tool, "name": "Bash", "arguments": arguments or {}}


def ended(withdrawn, response="msg_1"):
    return {"state": "tool_preview_ended", "response_id": response, "withdrawn": withdrawn}


def turn():
    publish = Mock()
    runs = ProxyRuns(app_api_url="", publish_event=publish)
    blocks = runs.streams["turn"] = StreamBlockState(NS(_publish_event=publish), "turn", "s", [])
    runs.sessions["turn"] = "s"
    return runs, blocks, publish


def published(publish):
    return [(c.kwargs["kind"], c.kwargs.get("tool_use_id"), c.kwargs.get("tool_arguments") or c.kwargs.get("text"))
            for c in publish.call_args_list]


def test_a_shown_call_waits_for_the_text_before_it_and_keeps_event_ids_unique():
    runs, blocks, publish = turn()
    blocks.on_event({"type": "message_start", "message": {"id": "msg_1"}}, 0)
    runs.publish_status("turn", shown(arguments={"command": "l"}))
    runs.publish_status("turn", shown("msg_worker", "tu9"))  # a sub-agent's, same turn
    blocks.on_event({"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Look."}}, 0)
    assert published(publish) == [(Kind.ASSISTANT_DELTA, None, "Look.")]
    blocks.on_event({"type": "content_block_stop", "index": 0}, 1)
    runs.publish_status("turn", shown(arguments={"command": "ls"}))
    runs.publish_status("turn", ended(False))
    assert published(publish)[1:] == [
        (Kind.TOOL_PENDING, "tu1", {"command": "l"}), (Kind.TOOL_PENDING, "tu1", {"command": "ls"})]
    assert publish.call_args.kwargs["extra_raw"] == {"response_id": "msg_1"}
    sequence = [c.args[2] for c in publish.call_args_list]
    assert len(set(sequence)) == len(sequence)
    runs.forget("turn")
    assert runs.streams == {}


def test_withdrawal_reaches_only_calls_that_were_shown():
    runs, blocks, publish = turn()
    blocks.on_event({"type": "message_start", "message": {"id": "msg_1"}}, 0)
    runs.publish_status("turn", shown())
    runs.publish_status("turn", ended(True))  # still waiting for its text
    blocks.on_event({"type": "content_block_stop", "index": 0}, 0)
    assert published(publish) == []
    runs.publish_status("turn", shown())
    runs.publish_status("turn", ended(True))
    assert published(publish) == [(Kind.TOOL_PENDING, "tu1", None), (Kind.TOOL_WITHDRAWN, "tu1", None)]


def test_the_app_withdraws_a_shown_row_but_never_a_started_call():
    h = _make()
    pending = {"event": "tool_pending", "name": "Bash", "tool_use_id": "tu1", "arguments": {"command": "rm"}}
    withdrawn = {"event": "tool_withdrawn", "tool_use_id": "tu1"}
    list(h.it.run([pending, withdrawn, withdrawn, pending,
                   {"event": "tool_call", "name": "Other", "arguments": {}, "tool_use_id": "tu1"}, withdrawn]))
    events = [e for e in h.published if e["_type"] == "tool_event"]
    assert [e["event"] for e in events] == ["tool_start", "tool_withdrawn", "tool_start", "tool_start"]
    assert events[0]["call_id"] == events[1]["call_id"] != events[2]["call_id"] == events[3]["call_id"]
