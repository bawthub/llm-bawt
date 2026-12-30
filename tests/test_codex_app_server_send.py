"""The codex send on app-server: its steers and its stop (TASK-1243 P2/P3).

Sends go through the real ``_handle_send`` / ``_handle_steer`` /
``_handle_rpc`` handlers. Most run the fake app-server as a child process
(``tests/codex_app_server_fake``); the kill-escalation case runs a hung fake
process on the virtual clock, so its 10s interrupt bound and 2s teardown steps
take no real time and are asserted exactly.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from agent_bridge.abort_contract import ABORT_TEARDOWN_BOUND_S
from agent_bridge.events import AgentEventKind
from agent_bridge.steer_contract import (
    LIFECYCLE_UNCERTAIN,
    STEER_PRIORITY_UNSUPPORTED,
    STEER_RUN_FINISHING,
    STEER_UNFRAMED,
)
from codex_bridge import app_server_send
from codex_bridge.app_server import (
    CLOSE_STEP_GRACE_S,
    INVALID_REQUEST,
    AppServerClosed,
    AppServerError,
    CodexAppServerRun,
    JsonRpcStdioClient,
    PendingSteer,
)
from codex_bridge.app_server_send import ABORT_INTERRUPT_BOUND_S
from codex_bridge.command_ops import CodexCommandMixin
from codex_bridge.event_ops import CodexEventMixin
from codex_bridge.process_ledger import register_process
from tests import codex_app_server_fake as fake
from tests import virtual_clock
from tests.test_other_bridge_abort_targeting import abort, make_bridge, send

SESSION = "bot:user"
HANG_GUARD_S = 30.0
REAL = pytest.mark.real_process(reason="runs the fake codex app-server as a child process")


class Bridge(CodexCommandMixin, CodexEventMixin):
    pass


@pytest.fixture(autouse=True)
def _signed_in(monkeypatch):
    monkeypatch.setattr("codex_bridge.command_ops.validate_auth_json", lambda: None)
    monkeypatch.setattr(app_server_send, "codex_executable", lambda: "codex")


def _bridge(tmp_path):
    bridge = make_bridge("codex")
    bridge.__class__ = Bridge
    bridge._cwd = str(tmp_path)
    bridge._request_timeout = HANG_GUARD_S
    bridge._build_prompt_input = lambda message, attachments, **_kwargs: (
        [{"type": "text", "text": message, "text_elements": []}], [])
    bridge._rollout_usage = SimpleNamespace(resolve=AsyncMock(return_value=None))
    return bridge


@pytest.fixture
def fake_codex(tmp_path, monkeypatch):
    """A bridge whose codex is the fake one, behaving as asked."""
    def build(**behaviour):
        env = fake.fake_env(tmp_path, **behaviour)
        executable = str(fake.write_fake(tmp_path))
        monkeypatch.setattr(app_server_send, "codex_process_env", lambda environment: dict(env))
        monkeypatch.setattr(app_server_send, "codex_executable", lambda: executable)
        return _bridge(tmp_path)
    return build


def _send(bridge, redis, request_id="active", **extra):
    return send(bridge, request_id, redis, **extra)


def _published(bridge, kind):
    return [call.kwargs for call in bridge._publish_event.call_args_list if call.kwargs.get("kind") == kind]


def _lifecycle(bridge):
    return [(e["extra_raw"]["message_id"], e["extra_raw"]["state"])
            for e in _published(bridge, AgentEventKind.STEER_LIFECYCLE)]


def _rpc_result(bridge, rpc_id):
    return next(call.args[1] for call in bridge._publisher.publish_rpc_result.call_args_list
                if call.args[0] == rpc_id)


async def until(predicate):
    async with asyncio.timeout(HANG_GUARD_S):
        while not predicate():
            await asyncio.sleep(0.005)


def _live_run(bridge):
    run = bridge._session_queue.get_active_client(SESSION)
    return run if isinstance(run, CodexAppServerRun) else None


def _steer_fields(**fields):
    return {"request_id": "steer-rpc", "session_key": SESSION, "target_request_id": "active",
            "priority": "next", "origin": "user", "framed_message": "framed text",
            "message_id": "m-2", **fields}


# ---- a whole turn --------------------------------------------------------------


@REAL
def test_a_turn_streams_and_completes(tmp_path, fake_codex):
    bridge = fake_codex(mode="complete")
    redis = SimpleNamespace(xack=AsyncMock())
    asyncio.run(_send(bridge, redis))

    deltas = [e["text"] for e in _published(bridge, AgentEventKind.ASSISTANT_DELTA)]
    (done,) = _published(bridge, AgentEventKind.ASSISTANT_DONE)
    assert deltas == ["Hel", "lo"] and done["text"] == "Hello"
    assert not _published(bridge, AgentEventKind.ERROR)
    bridge._publisher.publish_run_done.assert_called_once()
    assert bridge._publisher.publish_run_done.call_args.kwargs["teardown"].exited is True
    assert bridge._session_queue.get_active_client(SESSION) is None
    received = fake.read_log(tmp_path / "received.jsonl")
    start = next(m for m in received if m.get("method") == "thread/start")
    assert start["params"] == {"model": "test-model", "approvalPolicy": "never",
                               "sandbox": "danger-full-access", "cwd": str(tmp_path)}
    fake.assert_matches_schema(tmp_path)


@REAL
def test_a_locked_turn_starts_read_only_and_without_its_own_tools(tmp_path, fake_codex, monkeypatch):
    """TASK-4073: the computer lock reaches the codex process that runs the turn."""
    opened = []
    monkeypatch.setattr("codex_bridge.local_plugins.configured_mcp_servers",
                        lambda environment: ["bawthub", "crawl4ai"])
    bridge = fake_codex(mode="complete")
    real_open = bridge._open_app_server

    async def record(environment, overrides, program):
        opened.append(overrides)
        return await real_open(environment, overrides, program)

    bridge._open_app_server = record
    asyncio.run(_send(bridge, SimpleNamespace(xack=AsyncMock()), computer_access="locked"))
    (overrides,) = opened
    assert {"features.shell_tool=false", "mcp_servers.crawl4ai.enabled=false"} <= set(overrides)
    start = next(m for m in fake.read_log(tmp_path / "received.jsonl") if m.get("method") == "thread/start")
    assert start["params"]["sandbox"] == "read-only"


@REAL
@pytest.mark.parametrize("private_session", ["priv-1", None])
def test_usage_is_read_from_the_home_the_turn_ran_in(tmp_path, fake_codex, monkeypatch, private_session):
    """A private session's codex has its own CODEX_HOME; its counts still arrive."""
    from agent_bridge import private_home
    from codex_bridge.rollout_usage import RolloutUsageReader
    from tests.test_codex_bridge_usage import THREAD_ID, build_rollout

    main_home, private_root = tmp_path / "codex-home", tmp_path / "private"
    main_home.mkdir()
    monkeypatch.setenv("CODEX_HOME", str(main_home))
    monkeypatch.setattr(private_home, "ROOT", private_root)
    lines, _ = build_rollout([[(10, 4, 3)]])
    lines.append(json.dumps({"type": "response_item", "payload": {"text": "private words"}}))
    bridge = fake_codex(mode="complete")
    env = fake.fake_env(tmp_path, mode="complete", thread=THREAD_ID, rollout="\n".join(lines) + "\n")
    monkeypatch.setattr(app_server_send, "codex_process_env",
                        lambda environment: {**env, "CODEX_HOME": environment["CODEX_HOME"]})
    bridge._rollout_usage = RolloutUsageReader(attempts=1)
    bridge._model_info = SimpleNamespace(get=AsyncMock(return_value={}))
    extra = {private_home.FIELD: private_session} if private_session else {}
    asyncio.run(_send(bridge, SimpleNamespace(xack=AsyncMock()), **extra))

    (done,) = _published(bridge, AgentEventKind.ASSISTANT_DONE)
    usage = done["token_usage"]
    assert (usage["input_tokens"], usage["cache_read_tokens"], usage["output_tokens"]) == (6, 4, 3)
    assert "private words" not in json.dumps(usage)
    # The rollout itself stays where the turn ran, so a private one goes with its session.
    assert bool(list(main_home.rglob("rollout-*"))) is (private_session is None)
    assert bool(list(private_root.rglob("rollout-*"))) is (private_session is not None)


@REAL
@pytest.mark.parametrize("threshold,expected", [("225000", 225000), ("bad", None), (None, None)])
def test_app_server_send_receives_the_per_run_compaction_setting(
    tmp_path, fake_codex, monkeypatch, threshold, expected,
):
    from agent_bridge import skill_codex

    monkeypatch.setattr(skill_codex, "codex_config_overrides",
                        lambda *a, **kw: ["skills.bundled.enabled=false"])
    argv = tmp_path / "argv.json"
    bridge = fake_codex(mode="complete", argv=str(argv))
    asyncio.run(_send(bridge, SimpleNamespace(xack=AsyncMock()), compact_threshold=threshold))
    arguments = json.loads(argv.read_text())
    # TASK-2683: harness telemetry-off pairs come first (4 argv entries).
    assert arguments[:4] == ["--config", "analytics.enabled=false", "--config", "feedback.enabled=false"]
    arguments = arguments[4:]
    assert arguments[:2] == ["--config", "skills.bundled.enabled=false"]
    if expected:
        assert arguments[2:4] == ["--config", f"model_auto_compact_token_limit={expected}"]
    else:
        assert not any("model_auto_compact_token_limit" in argument for argument in arguments)
    assert arguments[-1] == "app-server"
    assert len(_published(bridge, AgentEventKind.ASSISTANT_DONE)) == 1


@REAL
def test_a_resumed_thread_uses_thread_resume(tmp_path, fake_codex):
    bridge = fake_codex(mode="complete")
    asyncio.run(_send(bridge, SimpleNamespace(xack=AsyncMock()), thread_resume_id="thr-1"))
    resume = next(m for m in fake.read_log(tmp_path / "received.jsonl") if m.get("method") == "thread/resume")
    assert resume["params"]["threadId"] == "thr-1" and resume["params"]["excludeTurns"] is True
    assert len(_published(bridge, AgentEventKind.ASSISTANT_DONE)) == 1
    fake.assert_matches_schema(tmp_path)


@REAL
def test_a_failed_turn_publishes_its_error_once(tmp_path, fake_codex):
    bridge = fake_codex(mode="fail", error="model overloaded")
    asyncio.run(_send(bridge, SimpleNamespace(xack=AsyncMock())))
    assert [e["text"] for e in _published(bridge, AgentEventKind.ERROR)] == ["model overloaded"]
    assert not _published(bridge, AgentEventKind.ASSISTANT_DONE)


@REAL
def test_a_crash_is_not_reported_as_a_refused_login(tmp_path, fake_codex):
    bridge = fake_codex(mode="crash", error="refresh_token cached; plugins/featured status 403 Forbidden; panicked")
    asyncio.run(_send(bridge, SimpleNamespace(xack=AsyncMock())))
    (error,) = _published(bridge, AgentEventKind.ERROR)
    assert error["text"].startswith("codex app-server exited mid-turn") and "panicked" in error["text"]


@REAL
def test_another_app_server_version_fails_the_send_and_is_remembered(tmp_path, fake_codex):
    bridge = fake_codex(version="0.158.0")
    redis = SimpleNamespace(xack=AsyncMock())
    steers = []

    async def run():
        await _send(bridge, redis, request_id="one")
        await _send(bridge, redis, request_id="two")
        # Nothing is left behind for a steer to reach.
        await bridge._handle_steer(_steer_fields(target_request_id="two"), "steer-msg", redis)
        steers.append(_rpc_result(bridge, "steer-rpc"))

    asyncio.run(run())
    assert not _published(bridge, AgentEventKind.ASSISTANT_DONE)
    errors = [e["text"] for e in _published(bridge, AgentEventKind.ERROR)]
    assert len(errors) == 2
    for text in errors:
        assert "codex app-server 0.158.0 is not the supported 0.180.0" in text
    assert steers == [{"ok": False, "error": "no_active_run"}]
    # Spawned once: the second send failed from the remembered verdict.
    assert [m.get("method") for m in fake.read_log(tmp_path / "received.jsonl")] == ["initialize"]


# ---- steer -----------------------------------------------------------------


@REAL
def test_steer_reaches_the_live_turn_and_abort_interrupts_without_a_kill(tmp_path, fake_codex):
    """B2(a): the interrupt ends the turn, so nothing is cancelled or killed."""
    bridge = fake_codex(mode="hold")
    redis = SimpleNamespace(xack=AsyncMock())

    async def run():
        task = asyncio.create_task(_send(bridge, redis))
        await until(lambda: _live_run(bridge) is not None)
        await bridge._handle_steer(_steer_fields(), "steer-msg", redis)
        await until(lambda: ("m-2", "started") in _lifecycle(bridge))
        reply = await abort(bridge, "active", redis)
        await asyncio.wait_for(task, HANG_GUARD_S)
        return reply, task

    reply, task = asyncio.run(run())
    assert _rpc_result(bridge, "steer-rpc") == {"ok": True, "detail": "steered", "active_request_id": "active",
                                                "can_escalate": False, "can_cancel": False}
    (lifecycle,) = _published(bridge, AgentEventKind.STEER_LIFECYCLE)
    assert lifecycle["extra_raw"] == {"message_id": "m-2", "state": "started", "origin": "user",
                                      "steer_rpc_id": "steer-rpc", "run_request_id": "active"}
    assert reply["state"] == "cancelled" and reply["cancelled"] is True
    assert reply["detail"] == "turn_interrupted,teardown:close=stdin;exited=true"
    assert not task.cancelled()
    assert not _published(bridge, AgentEventKind.ASSISTANT_DONE)
    assert bridge._publisher.publish_run_done.call_args.kwargs["teardown"].exited is True
    methods = [m.get("method") for m in fake.read_log(tmp_path / "received.jsonl")]
    assert methods[-2:] == ["turn/steer", "turn/interrupt"]
    steer = next(m for m in fake.read_log(tmp_path / "received.jsonl") if m.get("method") == "turn/steer")
    assert steer["params"]["input"][0]["text"] == "framed text"
    assert steer["params"]["clientUserMessageId"] == "m-2"
    fake.assert_matches_schema(tmp_path)


@REAL
def test_a_steer_accepted_but_never_shown_is_uncertain(tmp_path, fake_codex):
    bridge = fake_codex(mode="hold", steer="lose")
    redis = SimpleNamespace(xack=AsyncMock())

    async def run():
        task = asyncio.create_task(_send(bridge, redis))
        await until(lambda: _live_run(bridge) is not None)
        await bridge._handle_steer(_steer_fields(), "steer-msg", redis)
        await asyncio.wait_for(task, HANG_GUARD_S)

    asyncio.run(run())
    assert _rpc_result(bridge, "steer-rpc")["ok"] is True
    assert _lifecycle(bridge) == [("m-2", LIFECYCLE_UNCERTAIN)]
    assert len(_published(bridge, AgentEventKind.ASSISTANT_DONE)) == 1


def _stub_run(**state):
    stub = type("Client", (), {"add_observer": lambda self, fn: None, "request": AsyncMock()})()
    run = CodexAppServerRun(stub, request_id="active", thread_id="thr-1", image_dir=Path("unused"))
    run.set_turn("turn-1")
    for name, value in state.items():
        setattr(run, name, value)
    return run


@pytest.mark.parametrize(("active", "fields", "error"), [
    (None, {}, "no_active_run"),
    ("run", {"target_request_id": "other"}, "active_run_mismatch"),
    ("run", {"priority": "now"}, STEER_PRIORITY_UNSUPPORTED),
    ("run", {"steer_action": "escalate"}, STEER_PRIORITY_UNSUPPORTED),
    ("run", {"escalate": "1"}, STEER_PRIORITY_UNSUPPORTED),
    ("run", {"framed_message": ""}, STEER_UNFRAMED),
    ("stopping", {}, STEER_RUN_FINISHING),
    ("run", {"session_key": ""}, "chat.steer requires session_key"),
])
def test_steer_refusals(active, fields, error):
    bridge = make_bridge("codex")
    redis = SimpleNamespace(xack=AsyncMock())
    run = None
    if active is not None:
        run = _stub_run(stopping=active == "stopping")
        bridge._session_queue.set_active_client(SESSION, run)

    asyncio.run(bridge._handle_steer(_steer_fields(**fields), "steer-msg", redis))

    assert _rpc_result(bridge, "steer-rpc") == {"ok": False, "error": error}
    redis.xack.assert_awaited_once()
    assert redis.xack.call_args.args[-1] == "steer-msg"
    if run is not None:
        run.client.request.assert_not_awaited()


def _steered_bridge(run):
    bridge = make_bridge("codex")
    bridge._session_queue.set_active_client(SESSION, run)
    return bridge


@pytest.mark.parametrize("lost", [
    TimeoutError(),
    AppServerClosed("codex app-server exited before answering turn/steer", sent=True),
], ids=["reply_timeout", "closed_after_write"])
def test_a_steer_whose_reply_is_lost_stays_ok_and_settles_uncertain(lost):
    """Review p2-r1 B1: written, reply lost, never shown → ok once, uncertain once."""
    run = _stub_run()
    run.client.request.side_effect = lost
    bridge = _steered_bridge(run)
    redis = SimpleNamespace(xack=AsyncMock())

    async def scenario():
        await bridge._handle_steer(_steer_fields(), "steer-msg", redis)
        seq = await bridge._settle_steers(run, SESSION, 0, wait=True)
        return await bridge._settle_steers(run, SESSION, seq, wait=True)

    seq = asyncio.run(scenario())
    # ok: the caller must not send it again; the lifecycle settles it.
    assert _rpc_result(bridge, "steer-rpc") == {
        "ok": True, "detail": "steered_unconfirmed", "active_request_id": "active",
        "can_escalate": False, "can_cancel": False}
    assert _lifecycle(bridge) == [("m-2", LIFECYCLE_UNCERTAIN)] and seq == 1
    (event,) = _published(bridge, AgentEventKind.STEER_LIFECYCLE)
    assert event["extra_raw"]["steer_rpc_id"] == "steer-rpc" and event["extra_raw"]["origin"] == "user"


def test_a_lost_steer_later_shown_by_the_turn_is_started_not_uncertain():
    run = _stub_run()
    run.client.request.side_effect = TimeoutError()
    bridge = _steered_bridge(run)

    async def scenario():
        await bridge._handle_steer(_steer_fields(), "steer-msg", SimpleNamespace(xack=AsyncMock()))
        seq = bridge._note_steer_started(run, {"type": "userMessage", "clientId": "m-2"}, SESSION, 0)
        return await bridge._settle_steers(run, SESSION, seq, wait=True)

    asyncio.run(scenario())
    assert _lifecycle(bridge) == [("m-2", "started")]


@pytest.mark.parametrize(("refusal", "error"), [
    (AppServerError("turn/steer", INVALID_REQUEST, "no active turn to steer"), STEER_RUN_FINISHING),
    (AppServerClosed("codex app-server exited before answering turn/steer", sent=False), STEER_RUN_FINISHING),
    (AppServerError("turn/steer", -32603, "internal error"), "internal error"),
], ids=["no_live_turn", "never_written", "server_error"])
def test_a_definite_steer_refusal_is_not_settled(refusal, error):
    run = _stub_run()
    run.client.request.side_effect = refusal
    bridge = _steered_bridge(run)

    async def scenario():
        await bridge._handle_steer(_steer_fields(), "steer-msg", SimpleNamespace(xack=AsyncMock()))
        await bridge._settle_steers(run, SESSION, 0, wait=True)

    asyncio.run(scenario())
    reply = _rpc_result(bridge, "steer-rpc")
    assert reply["ok"] is False and error in reply["error"]
    assert _lifecycle(bridge) == [] and run.pending_steers == {}


def test_a_steer_still_in_flight_when_a_stopped_turn_settles_is_uncertain_and_stays_ok():
    """The turn settled it first, so a late refusal can't turn it into a resend."""
    run = _stub_run()
    bridge = _steered_bridge(run)
    answered = asyncio.Event()

    async def request(method, params, timeout=None):
        await answered.wait()
        raise AppServerError("turn/steer", INVALID_REQUEST, "no active turn to steer")

    run.client.request.side_effect = request

    async def scenario():
        steer = asyncio.create_task(bridge._handle_steer(_steer_fields(), "steer-msg",
                                                         SimpleNamespace(xack=AsyncMock())))
        await until(lambda: "m-2" in run.pending_steers)
        await bridge._settle_steers(run, SESSION, 0, wait=False)
        answered.set()
        await asyncio.wait_for(steer, HANG_GUARD_S)

    asyncio.run(scenario())
    assert _lifecycle(bridge) == [("m-2", LIFECYCLE_UNCERTAIN)]
    assert _rpc_result(bridge, "steer-rpc")["ok"] is True


def test_a_system_steer_may_be_unframed():
    bridge = make_bridge("codex")
    run = _stub_run()
    bridge._session_queue.set_active_client(SESSION, run)
    fields = _steer_fields(origin="system", message="  note  ", framed_message="")
    fields.pop("framed_message")
    asyncio.run(bridge._handle_steer(fields, "steer-msg", SimpleNamespace(xack=AsyncMock())))
    assert _rpc_result(bridge, "steer-rpc")["ok"] is True
    params = run.client.request.call_args.args[1]
    assert params["input"][0]["text"] == "note" and params["expectedTurnId"] == "turn-1"


def test_the_listener_routes_codex_steers_only(monkeypatch):
    bridge = make_bridge("codex")
    steered = []

    async def handle(fields, msg_id, redis):
        steered.append(msg_id)

    bridge._handle_steer = handle
    batches = [[("stream", [
        ("1-0", {"action": "chat.steer", "backend": "codex", "session_key": SESSION}),
        ("2-0", {"action": "chat.steer", "backend": "claude-code", "session_key": SESSION}),
    ])]]

    async def xreadgroup(*args, **kwargs):
        if batches:
            return batches.pop()
        raise asyncio.CancelledError

    redis = SimpleNamespace(xack=AsyncMock(), ping=AsyncMock(), xgroup_create=AsyncMock(),
                            aclose=AsyncMock(), xreadgroup=xreadgroup)
    monkeypatch.setattr("redis.asyncio.Redis.from_url", lambda *args, **kwargs: redis)

    async def run():
        with pytest.raises(asyncio.CancelledError):
            await bridge._command_listener()
        await asyncio.sleep(0)

    asyncio.run(run())
    assert steered == ["1-0"]
    assert [call.args[-1] for call in redis.xack.call_args_list] == ["2-0"]


@REAL
@pytest.mark.parametrize("cancel_during", ["turn", "steer_settle"])
def test_double_cancel_during_teardown_holds_send_until_child_is_reaped(
    tmp_path, fake_codex, monkeypatch, cancel_during,
):
    mode = "hold" if cancel_during == "turn" else "complete"
    bridge = fake_codex(mode=mode)
    redis = SimpleNamespace(xack=AsyncMock())
    teardown = JsonRpcStdioClient._teardown
    returncodes_at_exit = []

    async def scenario():
        entered, release = asyncio.Event(), asyncio.Event()
        settling = asyncio.Event()
        settle_steers = bridge._settle_steers

        async def gated_teardown(client):
            entered.set()
            await release.wait()
            return await teardown(client)

        async def settle_with_pending_steer(active_run, *args, **kwargs):
            nonlocal run
            run = active_run
            assert kwargs["wait"] is True
            run.pending_steers["m-2"] = PendingSteer("user", "steer-rpc")
            settling.set()
            return await settle_steers(run, *args, **kwargs)

        monkeypatch.setattr(JsonRpcStdioClient, "_teardown", gated_teardown)
        if cancel_during == "steer_settle":
            monkeypatch.setattr(bridge, "_settle_steers", settle_with_pending_steer)
        run = None

        async def send_and_record_exit():
            try:
                await _send(bridge, redis)
            finally:
                if run is not None:
                    returncodes_at_exit.append(run.client._proc.returncode)

        task = asyncio.create_task(send_and_record_exit())
        entered_waiter = asyncio.create_task(entered.wait())
        try:
            if cancel_during == "turn":
                await until(lambda: _live_run(bridge) is not None)
                run = _live_run(bridge)
            else:
                await asyncio.wait_for(settling.wait(), HANG_GUARD_S)
            task.cancel()
            await asyncio.wait(
                {task, entered_waiter}, timeout=HANG_GUARD_S,
                return_when=asyncio.FIRST_COMPLETED,
            )
            assert entered.is_set(), "cancelling steer settlement skipped child teardown"
            assert run.client._proc.returncode is None
            assert await run.wait_closed(0) == "teardown:pending"

            task.cancel()
            # cancel() queues the send's wakeup before this checkpoint. Let it
            # consume the second cancellation while teardown stays gated.
            checkpoint = asyncio.get_running_loop().create_future()
            asyncio.get_running_loop().call_soon(checkpoint.set_result, None)
            await checkpoint
            assert not task.done(), "send returned before its child was reaped"
            assert bridge._session_queue.is_busy(SESSION)
            bridge._publisher.publish_run_done.assert_not_called()
            redis.xack.assert_not_awaited()

            release.set()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, HANG_GUARD_S)
            assert (await run.wait_closed(HANG_GUARD_S)).endswith(";exited=true")
        finally:
            # The failing mutation must also release and reap its real child.
            release.set()
            if not task.done():
                task.cancel()
            entered_waiter.cancel()
            await asyncio.gather(task, entered_waiter, return_exceptions=True)
            if run is not None:
                await run.client.close()

        assert returncodes_at_exit and all(code is not None for code in returncodes_at_exit)
        assert not bridge._session_queue.is_busy(SESSION)
        assert bridge._session_queue.request_phase(SESSION, "active") is None
        assert bridge._session_queue.get_active_client(SESSION) is None
        # The normal terminal event already arrived before steer settlement;
        # cancellation must not add a completion to either path.
        assert len(_published(bridge, AgentEventKind.ASSISTANT_DONE)) == (
            0 if cancel_during == "turn" else 1
        )
        bridge._publisher.publish_run_done.assert_called_once()
        assert bridge._publisher.publish_run_done.call_args.kwargs["teardown"].exited is True
        redis.xack.assert_awaited_once()

    asyncio.run(scenario())


# ---- abort: a hung app-server is killed in bound (B2(b)) ---------------------


class _HungStdin:
    def __init__(self, proc):
        self._proc = proc
        self._closing = False

    def write(self, data):
        for line in data.decode().splitlines():
            self._proc.on_message(json.loads(line))

    async def drain(self):
        pass

    def is_closing(self):
        return self._closing

    def close(self):
        self._closing = True  # a hung server does not exit on EOF


class HungAppServer:
    """Answers the handshake and the turn, then ignores ``turn/interrupt``,
    stdin EOF and SIGTERM; only SIGKILL ends it."""

    pid = 4242

    def __init__(self):
        self.stdout = asyncio.StreamReader()
        self.stderr = None
        self.returncode = None
        self.stdin = _HungStdin(self)
        self.signals = []
        self.received = []
        self._exited = asyncio.Event()

    def _reply(self, message):
        self.stdout.feed_data((json.dumps(message) + "\n").encode())

    def on_message(self, message):
        self.received.append(message.get("method"))
        method, rid = message.get("method"), message.get("id")
        if method in ("thread/start", "thread/resume"):
            self._reply({"id": rid, "result": {"thread": {"id": "thr-1"}}})
        elif method == "turn/start":
            self._reply({"id": rid, "result": {"turn": {"id": "turn-1", "items": [], "status": "inProgress"}}})

    def terminate(self):
        self.signals.append("SIGTERM")

    def kill(self):
        self.signals.append("SIGKILL")
        self.returncode = -9
        self.stdout.feed_eof()
        self._exited.set()

    async def wait(self):
        await self._exited.wait()
        return self.returncode


def test_abort_kills_an_app_server_that_ignores_the_interrupt(tmp_path, monkeypatch):
    procs = []

    async def spawn(executable, **kwargs):
        procs.append(HungAppServer())  # in the loop: it owns a StreamReader
        register_process(procs[-1])
        return JsonRpcStdioClient(procs[-1])

    async def inline(func, *args, **kwargs):  # the virtual clock refuses real threads
        return func(*args, **kwargs)

    monkeypatch.setattr(asyncio, "to_thread", inline)
    monkeypatch.setattr(app_server_send, "spawn_app_server", spawn)
    bridge = _bridge(tmp_path)
    redis = SimpleNamespace(xack=AsyncMock())

    async def run():
        loop = asyncio.get_running_loop()
        task = asyncio.create_task(_send(bridge, redis))
        while _live_run(bridge) is None:
            assert not task.done(), task.exception()
            await asyncio.sleep(0)
        started = loop.time()
        reply = await abort(bridge, "active", redis)
        spent = loop.time() - started
        await asyncio.gather(task, return_exceptions=True)
        return reply, spent

    reply, spent = virtual_clock.run(run())
    (proc,) = procs
    assert reply["state"] == "cancelled" and reply["cancelled"] is True
    assert reply["detail"] == "interrupt_timeout,task_cancelled,teardown:close=sigkill;exited=true"
    assert proc.signals == ["SIGTERM", "SIGKILL"]
    assert "turn/interrupt" in proc.received
    # The interrupt's bound, then stdin and SIGTERM each get their grace.
    assert spent == pytest.approx(ABORT_INTERRUPT_BOUND_S + 2 * CLOSE_STEP_GRACE_S)
    assert spent <= ABORT_TEARDOWN_BOUND_S  # timing-ok: virtual clock, exact
    assert bridge._publisher.publish_run_done.call_args.kwargs["teardown"].exited is True
    assert not _published(bridge, AgentEventKind.ASSISTANT_DONE)
    assert bridge._session_queue.get_active_client(SESSION) is None


def test_abort_of_another_send_takes_the_cancel_path(monkeypatch):
    """B2(c) in miniature: a send whose turn hasn't started, or one behind a
    run for another request, is just cancelled
    (tests/test_other_bridge_abort_targeting.py covers that path in full)."""
    bridge = make_bridge("codex")
    seen = []

    def handler(queue):
        async def cancel(session_key, request_id):
            seen.append((session_key, request_id))
            return "cancelled", "task_cancelled"
        return cancel

    monkeypatch.setattr(app_server_send, "cancel_request_handler", handler)
    run = _stub_run()

    async def scenario():
        assert await bridge._abort_request(SESSION, "active") == ("cancelled", "task_cancelled")
        bridge._session_queue.set_active_client(SESSION, run)
        assert (await bridge._abort_request(SESSION, "other"))[1] == "task_cancelled"

    asyncio.run(scenario())
    assert seen == [(SESSION, "active"), (SESSION, "other")]
    assert run.stopping is False
    run.client.request.assert_not_awaited()
