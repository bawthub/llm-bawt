"""TASK-5104: a finished answer is never reported as a model failure because a
background command is still running.

Drives whole sends: the model stops one background command mid-turn, starts
another (a dev server it was asked to keep), and writes its answer.
"""

from __future__ import annotations

import asyncio
import time
from functools import partial

import pytest
from claude_agent_sdk import StreamEvent

from agent_bridge.events import AgentEventKind
from claude_code_bridge.active_run import DEFAULT_BACKGROUND_WAIT_MAX_S, ClaudeActiveRun
from claude_code_bridge.turn_phase import stopped_commands_note
from claude_code_bridge.turn_watchdog import TurnWatchdog
from tests import virtual_clock
from tests.test_claude_active_run_background_tasks import NOTE, _killed, _notified, _started
from tests.test_claude_active_run_next_steer import CMD, _FakeClient, _next, _result, _results, _run
from tests.test_claude_active_run_finishing import _consume_until_result
from tests.test_claude_code_send_boundaries import _SDKStream, _SendHarness

IDLE_S = 300.0
ANSWER = "The site is up on port 5173."
INIT = {"type": "system", "subtype": "init", "session_id": "s", "capabilities": []}


def _text(text: str) -> StreamEvent:
    return StreamEvent(uuid="d", session_id="s", event={
        "type": "content_block_delta", "delta": {"type": "text_delta", "text": text}})


def _server(task_id: str = "server", description: str = "npm run dev") -> dict:
    return {**_started(task_id), "description": description}


def _send(monkeypatch, *script) -> tuple[list, float]:
    """Play frames (a number is that many silent seconds, then silence for
    good); every event of the turn and how long it took."""
    class Scripted(_SDKStream):
        async def receive_messages(self):
            for item in script:
                if isinstance(item, (int, float)):
                    await asyncio.sleep(item)
                else:
                    yield item
            await asyncio.Event().wait()

    monkeypatch.setattr("claude_code_bridge.send_handler.ClaudeSDKClient", lambda **_: Scripted())
    # Its default clock was bound before the virtual one existed.
    monkeypatch.setattr("claude_code_bridge.send_attempt.TurnWatchdog",
                        partial(TurnWatchdog, clock=lambda: time.monotonic()))

    async def run():
        harness = _SendHarness()
        harness._request_timeout = IDLE_S
        loop = asyncio.get_running_loop()
        began = loop.time()
        await harness.send()
        return harness.events, loop.time() - began

    return virtual_clock.run_timing(run())


def _ending(events: list):
    return [e for e in events if e.kind in (AgentEventKind.ASSISTANT_DONE, AgentEventKind.ERROR)]


# One command ended mid-turn; the answer is then held for the other.
STOPPED_ONE_THEN_ANSWERED = (
    INIT, _started("first"), _notified("first"), _server(), _text(ANSWER), _result(ANSWER))


def test_a_command_that_ended_mid_turn_does_not_put_the_answer_on_the_hang_limit(monkeypatch):
    silence = IDLE_S * 2
    events, elapsed = _send(
        monkeypatch, *STOPPED_ONE_THEN_ANSWERED, silence,
        _notified("server"), INIT, _text("The server has stopped."),
        {**_result("The server has stopped."), **NOTE},
    )
    done, = _ending(events)
    assert done.kind == AgentEventKind.ASSISTANT_DONE
    assert ANSWER in done.text and "The server has stopped." in done.text
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed >= silence


def test_the_wait_running_out_ends_the_turn_with_its_answer_and_says_what_stopped(monkeypatch):
    events, elapsed = _send(monkeypatch, *STOPPED_ONE_THEN_ANSWERED)
    done, = _ending(events)
    assert done.kind == AgentEventKind.ASSISTANT_DONE
    assert done.text == f"{ANSWER}\n\n{stopped_commands_note(['npm run dev'])}"
    # What streamed is what is stored.
    assert "".join(e.text for e in events if e.kind == AgentEventKind.ASSISTANT_DELTA) == done.text
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed >= DEFAULT_BACKGROUND_WAIT_MAX_S


def test_an_answer_that_never_streamed_is_kept_with_the_note(monkeypatch):
    events, _ = _send(monkeypatch, INIT, _server(), _result(ANSWER))
    done, = _ending(events)
    assert done.text == f"{ANSWER}\n\n{stopped_commands_note(['npm run dev'])}"


def test_a_command_killed_during_the_wait_leaves_the_answer_without_a_note(monkeypatch):
    """No notification turn follows, so nothing else would end the turn."""
    events, _ = _send(monkeypatch, INIT, _server(), _text(ANSWER), _result(ANSWER), _killed("server"))
    done, = _ending(events)
    assert (done.kind, done.text) == (AgentEventKind.ASSISTANT_DONE, ANSWER)


def test_progress_past_the_hard_ceiling_also_ends_with_the_answer(monkeypatch):
    monkeypatch.setattr(
        "claude_code_bridge.send_attempt.ClaudeActiveRun",
        partial(ClaudeActiveRun, background_wait_ceiling_s=60.0),
    )
    progress = {"type": "system", "subtype": "task_progress", "task_id": "server",
                "description": "d", "usage": {}, "uuid": "p", "session_id": "s"}
    events, elapsed = _send(
        monkeypatch, INIT, _server(), _text(ANSWER), _result(ANSWER), 50, progress, 50, progress)
    done, = _ending(events)
    assert done.kind == AgentEventKind.ASSISTANT_DONE and done.text.startswith(ANSWER)
    # timing-ok: virtual clock (run_timing): loop.time() is exact and never waits
    assert elapsed < IDLE_S


@pytest.mark.parametrize("running_again", [INIT, _text("Looking at"), _notified("first")],
                         ids=["init", "text", "notification"])
def test_a_model_that_hangs_after_running_again_is_still_a_failure(monkeypatch, running_again):
    events, elapsed = _send(
        monkeypatch, INIT, _started("first"), _server(), _text(ANSWER), _result(ANSWER), running_again)
    ended = _ending(events)
    assert ended[-1].kind == AgentEventKind.ERROR


async def _held_with_a_message(state: str):
    """An answer held for a command, and a message accepted meanwhile."""
    client = _FakeClient()
    run = _run(client, background_tasks=True)
    for frame in (_server(), _result(ANSWER)):
        client._query.frames.put_nowait(frame)
    consumer = asyncio.create_task(_consume_until_result(run))
    await asyncio.sleep(1)
    await _next(run, "one more thing", CMD)
    run.note_lifecycle(CMD, state)
    return client, run, consumer


@pytest.mark.parametrize("state", ["queued", "started"])
def test_a_message_accepted_late_in_the_wait_is_answered_first(state):
    async def go():
        client, run, consumer = await _held_with_a_message("queued")
        loop = asyncio.get_running_loop()
        run._background_since = loop.time() - DEFAULT_BACKGROUND_WAIT_MAX_S - 1
        run.background_wait_ceiling_s = 0.0
        run.note_lifecycle(CMD, state)
        # Neither the bound nor the ceiling may end the turn on the old answer.
        assert run.background_wait_remaining() == DEFAULT_BACKGROUND_WAIT_MAX_S
        assert run.end_idle_background_wait() is None
        for frame in (INIT, {"type": "command_lifecycle", "command_uuid": CMD, "state": "completed"},
                      _killed("server"), _result("Second answer.")):
            client._query.frames.put_nowait(frame)
        assert _results(await consumer) == ["Second answer."]
        run.mark_completed()

    virtual_clock.run_timing(go())


def test_a_message_the_cli_never_answers_still_runs_out():
    async def go():
        _, run, consumer = await _held_with_a_message("queued")
        assert run.background_wait_remaining() == DEFAULT_BACKGROUND_WAIT_MAX_S
        await asyncio.sleep(DEFAULT_BACKGROUND_WAIT_MAX_S + 1)
        assert run.background_wait_remaining() < 0
        assert run.end_idle_background_wait() is None  # a real failure, not the old answer
        run.note_lifecycle(CMD, "completed")
        assert run.end_idle_background_wait()[0].result == ANSWER
        consumer.cancel()
        await asyncio.gather(consumer, return_exceptions=True)
        run.mark_completed()

    virtual_clock.run_timing(go())


@pytest.mark.anyio
async def test_a_subagents_own_frames_do_not_end_the_idle_wait():
    client = _FakeClient()
    run = _run(client, background_tasks=True)
    child = {"type": "stream_event", "uuid": "c", "session_id": "s", "parent_tool_use_id": "tool-1",
             "event": {"type": "message_start", "message": {}}}
    for frame in (_server(), _result(ANSWER), child, None):
        client._query.frames.put_nowait(frame)
    stream = run.messages()
    async for message in stream:
        if isinstance(message, StreamEvent):
            assert run._idle_background_wait()
            break
    else:
        pytest.fail("the subagent's frame never arrived")
    await stream.aclose()
    run.mark_completed()


def test_the_note_names_each_command_in_plain_words():
    assert stopped_commands_note(["npm run dev\n--host"]) == (
        "A background command was still running when this turn ended, so it was stopped: npm run dev")
    assert stopped_commands_note([""]).endswith("so it was stopped.")
    assert stopped_commands_note(["a", "b"]) == (
        "2 background commands were still running when this turn ended, so they were stopped: a, b")
