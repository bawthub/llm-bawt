"""Codex app-server JSON-RPC client, run and event adapter (TASK-1243 P2).

The client tests run the fake app-server (``tests/codex_app_server_fake``) as
a real child process; the messages both sides wrote are checked against the
pinned 0.180.0 schema.
"""

from __future__ import annotations

import asyncio
import base64
import json
from pathlib import Path

import pytest

from agent_bridge.steer_contract import STEER_RUN_FINISHING
from codex_bridge.app_server import (
    APP_SERVER_VERSION,
    INTERRUPT_NO_TURN,
    METHOD_NOT_FOUND,
    STEERED_UNCONFIRMED,
    TURN_ENDED,
    TURN_INTERRUPTED,
    AppServerClosed,
    AppServerVersionMismatch,
    CodexAppServerRun,
    JsonRpcStdioClient,
    read_event_line,
    server_version,
    spawn_app_server,
)
from codex_bridge.app_server_events import ABORTED, AppServerEventAdapter
from codex_bridge.event_ops import CodexEventMixin
from codex_bridge.process_ledger import ProcessLedger, bind_ledger
from tests import codex_app_server_fake as fake

# Hang guard for a broken client: only a failure ever waits this long.
HANG_GUARD_S = 30.0

REAL = pytest.mark.real_process(reason="runs the fake codex app-server as a child process")


async def _spawn(tmp_path, **behaviour):
    return await spawn_app_server(
        str(fake.write_fake(tmp_path)), overrides=(), env=fake.fake_env(tmp_path, **behaviour),
        cwd=str(tmp_path), timeout=HANG_GUARD_S,
    )


async def _start_turn(client, cwd):
    opened = await client.request("thread/start", {"model": "m", "approvalPolicy": "never",
                                                   "sandbox": "danger-full-access", "cwd": cwd})
    started = await client.request("turn/start", {"threadId": opened["thread"]["id"],
                                                  "input": CodexEventMixin._build_prompt_input("hello", [], image_dir=Path("unused"))[0]})
    return opened["thread"]["id"], started["turn"]["id"]


async def _notes_until(client, predicate):
    seen = []
    while True:
        note = await client.next_notification(HANG_GUARD_S)
        assert note is not None, f"app-server exited; saw {[n['method'] for n in seen]}"
        seen.append(note)
        if predicate(note):
            return seen


# ---- client ---------------------------------------------------------------


@REAL
def test_handshake_turn_and_teardown_follow_the_schema(tmp_path):
    async def run():
        argv = tmp_path / "argv.json"
        client = await spawn_app_server(
            str(fake.write_fake(tmp_path)), overrides=("model_reasoning_effort=high", 'plugins."a".enabled=true'),
            env=fake.fake_env(tmp_path, argv=str(argv)), cwd=str(tmp_path), timeout=HANG_GUARD_S,
        )
        await _start_turn(client, str(tmp_path))
        notes = await _notes_until(client, lambda n: n["method"] == "turn/completed")
        detail = await client.close()
        return json.loads(argv.read_text()), notes, detail

    argv, notes, detail = asyncio.run(run())
    # --config pairs are global options: before the subcommand.
    # TASK-2683: harness telemetry-off pairs precede the run's own overrides.
    assert argv == ["--config", "analytics.enabled=false",
                    "--config", "feedback.enabled=false",
                    "--config", "model_reasoning_effort=high",
                    "--config", 'plugins."a".enabled=true', "app-server"]
    assert [n["method"] for n in notes][-2:] == ["thread/tokenUsage/updated", "turn/completed"]
    # app-server exits on stdin EOF, so the first teardown step reaps it.
    assert detail == "teardown:close=stdin;exited=true"
    received = fake.read_log(tmp_path / "received.jsonl")
    assert [m.get("method") for m in received][:2] == ["initialize", "initialized"]
    fake.assert_matches_schema(tmp_path)


@REAL
def test_server_requests_are_refused_never_approved(tmp_path):
    async def run():
        client = await _spawn(tmp_path, mode="complete")
        await _start_turn(client, str(tmp_path))
        # The fake completes the turn only after it reads the client's answer.
        await _notes_until(client, lambda n: n["method"] == "turn/completed")
        await client.close()

    asyncio.run(run())
    replies = [m for m in fake.read_log(tmp_path / "received.jsonl") if m.get("id") == "srv-1"]
    assert len(replies) == 1 and "result" not in replies[0]
    assert replies[0]["error"]["code"] == METHOD_NOT_FOUND


@REAL
@pytest.mark.parametrize("version", ["0.158.0", "unknown"])
def test_another_version_is_refused_and_reaped(tmp_path, version):
    ledger = ProcessLedger()

    async def run():
        bind_ledger(ledger)
        with pytest.raises(AppServerVersionMismatch, match=APP_SERVER_VERSION):
            await _spawn(tmp_path, version=version)

    asyncio.run(run())
    (proc,) = ledger.procs
    assert proc.returncode is not None
    assert [m.get("method") for m in fake.read_log(tmp_path / "received.jsonl")] == ["initialize"]


@REAL
def test_a_cancel_during_the_refused_handshake_teardown_waits_for_the_reap(tmp_path, monkeypatch):
    """A cancel landing while spawn_app_server tears a refused child down is
    held until the child is reaped, then re-raised. The gate opens in the same
    step as the cancel; the spawn's own exit records whether the child was reaped."""
    ledger = ProcessLedger()
    entered, release = None, None
    teardown = JsonRpcStdioClient._teardown

    async def gated_teardown(self):
        entered.set()
        await release.wait()
        return await teardown(self)

    monkeypatch.setattr(JsonRpcStdioClient, "_teardown", gated_teardown)
    returncodes_at_exit = []

    async def spawn():
        try:
            return await _spawn(tmp_path, version="0.158.0")
        finally:
            returncodes_at_exit.extend(proc.returncode for proc in ledger.procs)

    async def run():
        nonlocal entered, release
        entered, release = asyncio.Event(), asyncio.Event()
        bind_ledger(ledger)
        task = asyncio.create_task(spawn())
        await asyncio.wait_for(entered.wait(), HANG_GUARD_S)
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert len(returncodes_at_exit) == 1
    assert returncodes_at_exit[0] is not None, "spawn_app_server returned before its child was reaped"


def test_server_version_reads_the_user_agent():
    assert server_version({"userAgent": "x/0.157.1 (Linux 6; x86_64)"}) == "0.157.1"
    assert server_version({"userAgent": "no-version"}) is None
    assert server_version(None) is None


@REAL
def test_a_closed_client_refuses_requests_as_never_sent(tmp_path):
    async def run():
        client = await _spawn(tmp_path, mode="hold")
        await client.close()
        with pytest.raises(AppServerClosed) as raised:
            await client.request("turn/interrupt", {"threadId": "t", "turnId": "u"})
        return raised.value, await client.next_notification(HANG_GUARD_S)

    error, note = asyncio.run(run())
    assert error.sent is False
    assert note is None  # closed: every later read says so at once


# ---- run: steer and interrupt against the fake ------------------------------


@REAL
def test_steer_carries_the_client_id_and_interrupt_ends_the_turn(tmp_path):
    async def run():
        client = await _spawn(tmp_path, mode="hold")
        thread_id, turn_id = await _start_turn(client, str(tmp_path))
        run_ = CodexAppServerRun(client, request_id="r1", thread_id=thread_id, image_dir=Path("unused"))
        run_.set_turn(turn_id)
        await run_.steer("more please", message_id="m-2", origin="user", steer_rpc_id="rpc-2")
        pending = run_.pending_steers["m-2"]
        notes = await _notes_until(client, lambda n: n["method"] == "item/started"
                                   and n["params"]["item"]["type"] == "userMessage")
        reason = await run_.stop(HANG_GUARD_S)
        detail = await client.close()
        return pending, notes[-1], reason, run_.turn_status, detail

    pending, user_note, reason, status, detail = asyncio.run(run())
    assert pending.accepted and pending.resolved.is_set() and not pending.started
    assert user_note["params"]["item"]["clientId"] == "m-2"
    assert (reason, status) == (TURN_INTERRUPTED, "interrupted")
    assert detail == "teardown:close=stdin;exited=true"
    steer = next(m for m in fake.read_log(tmp_path / "received.jsonl") if m.get("method") == "turn/steer")
    assert steer["params"] == {"threadId": "thr-1", "expectedTurnId": "turn-1", "clientUserMessageId": "m-2",
                               "input": [{"type": "text", "text": "more please", "text_elements": []}]}
    fake.assert_matches_schema(tmp_path)


@REAL
def test_a_steer_app_server_refuses_is_run_finishing(tmp_path):
    async def run():
        client = await _spawn(tmp_path, mode="hold")
        thread_id, _ = await _start_turn(client, str(tmp_path))
        run_ = CodexAppServerRun(client, request_id="r1", thread_id=thread_id, image_dir=Path("unused"))
        run_.set_turn("turn-stale")  # app-server answers INVALID_REQUEST
        with pytest.raises(RuntimeError, match=STEER_RUN_FINISHING):
            await run_.steer("late", message_id="m-3", origin="user", steer_rpc_id=None)
        await client.close()
        return run_

    run_ = asyncio.run(run())
    assert run_.pending_steers == {}


def _bare_run(**client):
    stub = type("Client", (), {"add_observer": lambda self, fn: None, **client})()
    return CodexAppServerRun(stub, request_id="r1", thread_id="thr-1", image_dir=Path("unused"))


@pytest.mark.parametrize("state", ["stopping", "done", "no_turn"])
def test_steer_without_a_live_turn_is_refused_before_any_rpc(state):
    sent = []

    async def request(self, *args, **kwargs):
        sent.append(args)

    run_ = _bare_run(request=request)
    if state != "no_turn":
        run_.set_turn("turn-1")
    if state == "stopping":
        run_.stopping = True
    elif state == "done":
        run_.mark_finished("completed")

    with pytest.raises(RuntimeError, match=STEER_RUN_FINISHING):
        asyncio.run(run_.steer("x", message_id="m", origin="user", steer_rpc_id=None))
    assert sent == [] and run_.pending_steers == {}


def _closing_run(sent):
    async def request(self, *args, **kwargs):
        raise AppServerClosed("gone", sent=sent)

    run_ = _bare_run(request=request)
    run_.set_turn("turn-1")
    return run_


def test_a_closed_pipe_before_delivery_is_run_finishing():
    run_ = _closing_run(sent=False)
    with pytest.raises(RuntimeError, match=STEER_RUN_FINISHING):
        asyncio.run(run_.steer("x", message_id="m", origin="user", steer_rpc_id=None))
    assert run_.pending_steers == {}


def test_a_reply_lost_after_the_write_is_unconfirmed_and_kept_pending():
    run_ = _closing_run(sent=True)
    detail = asyncio.run(run_.steer("x", message_id="m", origin="user", steer_rpc_id=None))
    assert detail == STEERED_UNCONFIRMED
    pending = run_.pending_steers["m"]
    assert pending.accepted and pending.resolved.is_set() and not pending.started


def test_interrupt_without_a_turn_or_after_the_end_sends_nothing():
    async def request(self, *args, **kwargs):
        raise AssertionError("no RPC expected")

    run_ = _bare_run(request=request)
    assert asyncio.run(run_.interrupt()) == INTERRUPT_NO_TURN
    run_.set_turn("turn-1")
    run_.mark_finished("completed")
    assert asyncio.run(run_.interrupt()) == TURN_ENDED


def test_interrupt_when_app_server_is_gone_ends_the_turn():
    async def request(self, *args, **kwargs):
        raise AppServerClosed("gone", sent=False)

    run_ = _bare_run(request=request)
    run_.set_turn("turn-1")
    assert asyncio.run(run_.stop(HANG_GUARD_S)) == TURN_ENDED
    assert run_.turn_done.is_set()


def test_a_turn_completed_read_before_set_turn_still_counts():
    observers = []
    stub = type("Client", (), {"add_observer": lambda self, fn: observers.append(fn)})()
    run_ = CodexAppServerRun(stub, request_id="r1", thread_id="thr-1", image_dir=Path("unused"))
    observers[0]({"method": "turn/completed", "params": {"turn": {"id": "turn-1", "status": "interrupted"}}})
    assert not run_.turn_done.is_set()
    run_.set_turn("turn-1")
    assert run_.turn_done.is_set() and run_.turn_status == "interrupted"


# ---- event adapter -----------------------------------------------------------


def _item(method, **item):
    return {"method": method, "params": {"threadId": "t", "turnId": "u", "item": item}}


def test_items_become_exec_events_with_snake_case_fields():
    adapter = AppServerEventAdapter()
    event = adapter.adapt(_item("item/completed", type="commandExecution", id="c1", command="ls",
                                aggregatedOutput="a\n", exitCode=0, durationMs=5, status="completed"))
    assert (event.type, event.item.type, event.item.id) == ("item.completed", "command_execution", "c1")
    assert (event.item.aggregated_output, event.item.exit_code, event.item.duration_ms) == ("a\n", 0, 5)

    change = adapter.adapt(_item("item/started", type="fileChange", id="f1", status="inProgress",
                                 changes=[{"path": "a.py", "kind": {"type": "add"}, "diff": ""}]))
    assert (change.item.type, change.item.changes[0]["kind"]) == ("file_change", "add")

    tool = adapter.adapt(_item("item/started", type="mcpToolCall", id="t1", server="s", tool="x",
                               arguments={"q": 1}, status="inProgress"))
    assert tool.item.type == "mcp_tool_call" and tool.item.arguments == {"q": 1}


def test_agent_message_deltas_accumulate_per_item():
    adapter = AppServerEventAdapter()
    started = adapter.adapt(_item("item/started", type="agentMessage", id="m1", text=""))
    assert (started.type, started.item.type, started.item.text) == ("item.started", "agent_message", "")
    texts = [adapter.adapt({"method": "item/agentMessage/delta",
                            "params": {"itemId": "m1", "delta": d, "threadId": "t", "turnId": "u"}}).item.text
             for d in ("Hel", "lo")]
    assert texts == ["Hel", "Hello"]
    done = adapter.adapt(_item("item/completed", type="agentMessage", id="m1", text="Hello"))
    assert (done.type, done.item.text) == ("item.completed", "Hello")
    again = adapter.adapt({"method": "item/agentMessage/delta", "params": {"itemId": "m1", "delta": "!"}})
    assert again.item.text == "!"  # a completed item's text is not carried over


def test_reasoning_summaries_become_reasoning_deltas_not_tool_cards():
    adapter = AppServerEventAdapter()
    item = {"type": "reasoning", "id": "r1", "summary": [], "content": []}
    assert adapter.adapt({"method": "item/started", "params": {"item": item}}) is None

    def delta(text, index, item_id="r1"):
        note = {"method": "item/reasoning/summaryTextDelta",
                "params": {"itemId": item_id, "summaryIndex": index, "delta": text}}
        return adapter.adapt(note)

    first = delta("Checking ", 0)
    assert (first.type, first.text) == ("reasoning.delta", "Checking ")
    assert delta("the diff.", 0).text == "the diff."
    assert delta("Next part.", 1).text == "\n\nNext part."
    assert delta("Another item.", 0, "r2").text == "\n\nAnother item."
    assert delta("", 0, "r2") is None
    assert adapter.adapt({"method": "item/completed", "params": {"item": item}}) is None


def test_commentary_messages_go_to_the_reasoning_lane_and_answers_stay_text():
    adapter = AppServerEventAdapter()

    def note(method, **params):
        return adapter.adapt({"method": method, "params": params})

    narr = {"type": "agentMessage", "id": "c1", "text": "", "phase": "commentary"}
    assert note("item/started", item=narr) is None
    first = note("item/agentMessage/delta", itemId="c1", delta="Checking the ")
    assert (first.type, first.text) == ("reasoning.delta", "Checking the ")
    assert note("item/agentMessage/delta", itemId="c1", delta="diff.").text == "diff."
    done = note("item/completed", item={**narr, "text": "Checking the diff. Then tests."})
    assert done.text == " Then tests."

    # Completed-only commentary (no deltas) still lands in reasoning, as a new part.
    late = note("item/completed", item={**narr, "id": "c2", "text": "Next step."})
    assert late.text == "\n\nNext step."

    answer = {"type": "agentMessage", "id": "a1", "text": "", "phase": "final_answer"}
    assert note("item/started", item=answer).type == "item.started"
    assert note("item/agentMessage/delta", itemId="a1", delta="Done.").type == "item.updated"

    # Phase revealed only at completion after streaming as text: no duplicate.
    unknown = {"type": "agentMessage", "id": "u1", "text": ""}
    note("item/started", item=unknown)
    note("item/agentMessage/delta", itemId="u1", delta="Hi")
    kept = note("item/completed", item={**unknown, "text": "Hi", "phase": "commentary"})
    assert kept.type == "item.completed"


def test_turn_completed_carries_the_latest_thread_total():
    adapter = AppServerEventAdapter()
    for total in (5, 13):
        assert adapter.adapt({"method": "thread/tokenUsage/updated", "params": {"tokenUsage": {
            "last": {"inputTokens": 1}, "total": {"inputTokens": total, "cachedInputTokens": 2,
                                                  "outputTokens": 3, "reasoningOutputTokens": 0,
                                                  "totalTokens": total + 3}}}}) is None
    event = adapter.adapt({"method": "turn/completed", "params": {"turn": {"id": "u", "status": "completed"}}})
    assert event.type == "turn.completed"
    assert event.usage == {"input_tokens": 13, "cached_input_tokens": 2, "output_tokens": 3,
                           "reasoning_output_tokens": 0, "total_tokens": 16}


@pytest.mark.parametrize(("turn", "kind", "message"), [
    ({"status": "interrupted"}, ABORTED, None),
    ({"status": "failed", "error": {"message": "usage limit"}}, "turn.failed", "usage limit"),
    ({"status": "failed"}, "turn.failed", "Codex turn failed"),
])
def test_turn_end_statuses(turn, kind, message):
    event = AppServerEventAdapter().adapt({"method": "turn/completed", "params": {"turn": {"id": "u", **turn}}})
    assert event.type == kind
    if message is not None:
        assert event.error == {"message": message}


def test_retry_errors_and_unknown_notes_are_skipped():
    adapter = AppServerEventAdapter()
    assert adapter.adapt({"method": "error", "params": {"error": {"message": "x"}, "willRetry": True}}) is None
    assert adapter.adapt({"method": "thread/status/changed", "params": {}}) is None
    assert adapter.adapt({"method": "item/started", "params": {"item": "bad"}}) is None


def test_prompt_input_maps_text_and_images(tmp_path):
    png = b"\x89PNG fake"
    parts, paths = CodexEventMixin._build_prompt_input(
        "see", [{"mimeType": "image/png", "content": base64.b64encode(png).decode()},
                {"mimeType": "image/png", "content": "not base64!"}], system_prompt="SYSTEM",
        image_dir=tmp_path / "home" / "turn")
    try:
        (path,) = paths
        assert parts == [{"type": "text", "text": "SYSTEM\n\n---\n\nsee", "text_elements": []},
                         {"type": "localImage", "path": path}]
        assert Path(path).read_bytes() == png
        # TASK-4167: with the turn's other files, so a private one goes with its session.
        assert Path(path).parent == tmp_path / "home" / "turn"
    finally:
        CodexEventMixin._cleanup_tmp_files(paths)


# ---- reading event lines ---------------------------------------------------------
# 2026-10-23: a screenshot tool result arrived as one >1 MiB line, readline()
# raised past the reader's limit, and the whole turn was killed.


def _reader(data: bytes) -> asyncio.StreamReader:
    reader = asyncio.StreamReader(limit=64)
    reader.feed_data(data)
    reader.feed_eof()
    return reader


async def _drain(reader: asyncio.StreamReader) -> list[bytes]:
    lines = []
    while line := await read_event_line(reader):
        lines.append(line)
    return lines


@pytest.mark.asyncio
async def test_line_longer_than_the_reader_limit_is_read_whole():
    big = b"x" * (3 * 1024 * 1024) + b"\n"
    assert await _drain(_reader(b"a\n" + big + b"b\n")) == [b"a\n", big, b"b\n"]


@pytest.mark.asyncio
async def test_unterminated_tail_and_eof_match_readline():
    assert await _drain(_reader(b"one\n" + b"y" * 300)) == [b"one\n", b"y" * 300]
    assert await read_event_line(_reader(b"")) == b""


@pytest.mark.asyncio
async def test_line_over_the_hard_cap_fails_closed():
    with pytest.raises(RuntimeError, match="exceeded 1000 bytes"):
        await read_event_line(_reader(b"z" * 5000 + b"\n"), max_bytes=1000)
