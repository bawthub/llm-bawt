"""TASK-5186: everything a bot hasn't read yet reaches it as one message.

TASK-4901: a user's next message may also share the bubble of the one still waiting.
"""
from __future__ import annotations

import asyncio
import json

import pytest

from agent_bridge.steer_contract import JOIN_ANY, JOIN_NONE, STEER_ITEMS_SLOT
from tests.test_claude_active_run_next_steer import (
    _INIT, BOT, CMD, CMD2, FRAME, _FakeClient, _finish, _lifecycle, _result, _results, _run,
    _start, _states,
)
from tests.test_codex_app_server import _bare_run

CMD3 = "736a3206-0000-4000-8000-000000000003"


class _Cli:
    """The CLI's queue: what it was sent and has not read."""

    def __init__(self, client: _FakeClient) -> None:
        self.client, self.cancels = client, []
        self.mode = "ok"  # "read": it has the message; "silent": a take-back gets no answer
        self.run = None
        client._query._send_control_request = self._control

    def unread(self) -> list[str]:
        return [frame["uuid"] for frame in self.client.written if frame["uuid"] not in self.cancels]

    async def _control(self, request, timeout=60):
        if request["subtype"] == "interrupt":
            return {"still_queued": [], "cancelled": self.unread()}
        uuid = request["message_uuid"]
        if self.mode == "read":
            return {"cancelled": False}
        if self.mode == "silent":
            raise TimeoutError("no receipt")
        self.cancels.append(uuid)
        # The CLI writes the frame before the receipt.
        await self.client._query.frames.put(_lifecycle(uuid, "cancelled"))
        await _read(self.client)
        return {"cancelled": True}


async def _read(client) -> None:
    """Until the run has taken every frame the CLI wrote."""
    run = client.cli.run
    await run._await_frames(run._frames_taken + client._query.frames.qsize())


async def _rig(events: list):
    client = _FakeClient()
    client.cli = _Cli(client)
    await client._query.frames.put(_INIT)
    run = _run(client, events)
    client.cli.run = run
    client.yielded, task = await _start(run)
    await _read(client)
    return client, run, task


async def _say(run, text, uuid, join=JOIN_ANY, origin="user", assets=(), spoken=False, **kw):
    kind = "SPOKEN" if spoken else "NEXT"
    return await run.steer(
        text, priority="next", message_id=uuid, origin=origin, framed_message=f"{kind}[{text}]",
        interrupt_item=f"ITEM[{text}]", join=join, spoken=spoken, next_frame=f"{kind}[{STEER_ITEMS_SLOT}]",
        readmit=json.dumps({"content": text, "session_id": "s", "attachment_ids": list(assets)}), **kw,
    )


def _sent(client) -> list[str]:
    """What the CLI still has to read."""
    unread = client.cli.unread()
    return [frame["message"]["content"] for frame in client.written if frame["uuid"] in unread]


@pytest.mark.anyio
async def test_everything_waiting_is_one_message_whoever_sent_it():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD, JOIN_NONE)
    await _say(run, "from a bot", BOT, origin="bot")
    await _say(run, "two", CMD2, origin="bot", spoken=True, user_authored=True)
    await _say(run, "three", CMD3)

    # The spoken message's frame wins, though it was neither first nor last.
    assert _sent(client) == ["SPOKEN[ITEM[one]\n\nITEM[from a bot]\n\nITEM[two]\n\nITEM[three]]"]
    ids = [CMD, BOT, CMD2, CMD3]
    # Taking one back is not news to anybody: each is queued once.
    assert _states(events) == [(uuid, "queued") for uuid in ids]
    events.clear()
    [carrier] = client.cli.unread()
    for frame in (_lifecycle(carrier, "started"), _lifecycle(carrier, "completed"), _result("final")):
        await client._query.frames.put(frame)
    await _finish(client, task)
    assert _states(events) == [(uuid, state) for state in ("started", "completed") for uuid in ids]
    assert _results(client.yielded) == ["final"]


@pytest.mark.anyio
async def test_images_of_every_waiting_message_go_in():
    client, run, task = await _rig([])
    await _say(run, "one", CMD, images=[{"mimeType": "image/png", "content": "A"}])
    await _say(run, "two", CMD2, images=[{"mimeType": "image/png", "content": "B"}])
    [content] = _sent(client)
    assert content[0]["text"] == "NEXT[ITEM[one]\n\nITEM[two]]"
    assert [block["source"]["data"] for block in content[1:]] == ["A", "B"]
    await _finish(client, task)


@pytest.mark.anyio
async def test_an_ops_request_is_never_put_together_with_anything():
    client, run, task = await _rig([])
    await _say(run, "one", CMD)
    await run.steer("stop now", priority="next", message_id=BOT, origin="system")
    await _say(run, "two", CMD2)
    assert _sent(client) == ["stop now", "NEXT[ITEM[one]\n\nITEM[two]]"]
    await _finish(client, task)


@pytest.mark.anyio
async def test_a_message_goes_alone_once_the_bot_read_the_others():
    client, run, task = await _rig([])
    await _say(run, "one", CMD)
    client.cli.mode = "read"
    await _say(run, "two", CMD2)
    assert _sent(client) == ["NEXT[one]", "NEXT[two]"]
    await _finish(client, task)


@pytest.mark.anyio
@pytest.mark.parametrize("worked", [False, True])
async def test_no_answer_to_a_take_back_never_loses_or_doubles_a_message(worked):
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    client.cli.mode = "silent"
    await _say(run, "two", CMD2)
    client.cli.mode = "ok"
    await _say(run, "three", CMD3)
    # The unanswered one is left where it is; the next ones go together.
    assert _sent(client) == ["NEXT[one]", "NEXT[ITEM[two]\n\nITEM[three]]"]
    events.clear()
    await client._query.frames.put(_lifecycle(CMD, "cancelled" if worked else "started"))
    await _read(client)
    if worked:  # nobody has it, so the app runs it again
        [back] = events
        assert (back["state"], back["proof"]) == ("cancelled", "stop_sweep")
        assert json.loads(back["readmit"])["content"] == "one"
    else:
        assert _states(events) == [(CMD, "started")]
    await _finish(client, task)


@pytest.mark.anyio
async def test_interrupt_replays_an_unanswered_take_back_once():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    client.cli.mode = "silent"
    await _say(run, "two", CMD2)
    control = client._query._send_control_request

    async def sweep(request, timeout=60):
        receipt = await control(request, timeout)
        for uuid in receipt["cancelled"]:
            await client._query.frames.put(_lifecycle(uuid, "cancelled"))
        return receipt

    client._query._send_control_request = sweep
    events.clear()
    assert await run.escalate(CMD, interrupt_frame=FRAME) == "escalated"
    assert client.replacements == ["INTERRUPT[ITEM[one]\n\nITEM[two]]END"]
    assert _states(events) == [(CMD, "started"), (CMD2, "started")]
    await _finish(client, task)


@pytest.mark.anyio
async def test_interrupt_takes_along_what_a_late_take_back_removed_first():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    client.cli.mode = "silent"
    await _say(run, "two", CMD2)

    async def sweep(request, timeout=60):
        # The take-back had worked: its frame is ahead of the sweep's, and the
        # sweep finds only the other one.
        for uuid in (CMD, CMD2):
            await client._query.frames.put(_lifecycle(uuid, "cancelled"))
        return {"cancelled": [CMD2], "still_queued": []}

    client._query._send_control_request = sweep
    events.clear()
    assert await run.escalate(CMD, interrupt_frame=FRAME) == "escalated"
    assert client.replacements == ["INTERRUPT[ITEM[one]\n\nITEM[two]]END"]
    assert _states(events) == [(CMD, "started"), (CMD2, "started")]
    await _finish(client, task)


async def _uncertain_cancel(events: list, late: bool):
    """"one" and "two" wait together, and the cancel of "two" gets no answer.

    ``late``: the CLI had removed both, and its frame comes during the sweep.
    """
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    await _say(run, "two", CMD2, JOIN_NONE)
    client.cli.mode = "silent"
    with pytest.raises(TimeoutError):
        await run.cancel_queued(CMD2)
    [carrier] = client.cli.unread()

    async def sweep(request, timeout=60):
        await client._query.frames.put(_lifecycle(carrier, "cancelled"))
        return {"cancelled": [] if late else [carrier], "still_queued": []}

    client._query._send_control_request = sweep
    events.clear()
    return client, run, task


@pytest.mark.anyio
@pytest.mark.parametrize("late", [True, False])
async def test_stop_never_runs_again_what_the_user_took_back(late):
    events: list[dict] = []
    client, run, task = await _uncertain_cancel(events, late)
    assert await run.sweep_for_stop() == [CMD]
    assert [(e["message_id"], e["state"], e["proof"]) for e in events] == [
        (CMD, "cancelled", "stop_sweep"), (CMD2, "cancelled", "cli_terminal")]
    assert json.loads(events[0]["readmit"])["content"] == "one"
    assert "readmit" not in events[1]
    run.mark_completed()
    assert run.release_unstarted() == []  # both are settled
    await _finish(client, task)


@pytest.mark.anyio
@pytest.mark.parametrize("late", [True, False])
async def test_interrupt_never_runs_again_what_the_user_took_back(late):
    events: list[dict] = []
    client, run, task = await _uncertain_cancel(events, late)
    assert await run.escalate(CMD, interrupt_frame=FRAME) == "escalated"
    assert client.replacements == ["INTERRUPT[ITEM[one]]END"]
    assert _states(events) == [(CMD, "started"), (CMD2, "cancelled")]
    await _finish(client, task)


@pytest.mark.anyio
async def test_interrupt_on_a_message_whose_cancel_got_no_answer_sends_it():
    events: list[dict] = []
    client, run, task = await _uncertain_cancel(events, True)
    assert await run.escalate(CMD2, interrupt_frame=FRAME) == "escalated"
    assert client.replacements == ["INTERRUPT[ITEM[one]\n\nITEM[two]]END"]
    await _finish(client, task)


def _refuse(client) -> None:
    async def query(prompt):
        async for frame in prompt:
            await client._query.frames.put(_lifecycle(frame["uuid"], "refused"))

    client.query = query


@pytest.mark.anyio
async def test_a_refused_new_message_hands_back_the_ones_it_was_put_together_with():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    await _say(run, "from a bot", BOT, origin="bot")
    _refuse(client)
    events.clear()
    with pytest.raises(RuntimeError, match="steer_refused"):
        await _say(run, "two", CMD2)
    await _read(client)
    assert [(e["message_id"], e["state"], e["proof"]) for e in events] == [
        (CMD, "cancelled", "stop_sweep"), (BOT, "cancelled", "sweep_receipt"),
        (CMD2, "refused", "cli_terminal"),  # its own send failed, and says so
    ]
    assert json.loads(events[0]["readmit"])["content"] == "one"
    await _finish(client, task)


@pytest.mark.anyio
async def test_a_refused_rewrite_after_a_cancel_hands_the_others_back():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "from a bot", BOT, origin="bot")
    await _say(run, "one", CMD)
    _refuse(client)
    events.clear()
    assert await run.cancel_queued(CMD) == "cancelled"
    await _read(client)
    assert [(e["message_id"], e["state"], e["proof"]) for e in events] == [
        (CMD, "cancelled", "cli_terminal"), (BOT, "cancelled", "sweep_receipt")]
    await _finish(client, task)


@pytest.mark.anyio
async def test_interrupt_replays_every_message_that_waited_together():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    await _say(run, "from a bot", BOT, origin="bot")
    await _say(run, "two", CMD2)
    events.clear()
    assert await run.escalate(CMD2, interrupt_frame=FRAME) == "escalated"
    assert client.replacements == ["INTERRUPT[ITEM[one]\n\nITEM[from a bot]\n\nITEM[two]]END"]
    assert _states(events) == [(CMD, "started"), (BOT, "started"), (CMD2, "started")]
    await _finish(client, task)


@pytest.mark.anyio
async def test_cancel_leaves_everyone_elses_message_waiting():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD)
    await _say(run, "from a bot", BOT, origin="bot")
    await _say(run, "another bot", CMD2, origin="bot")
    events.clear()
    assert await run.cancel_queued(CMD) == "cancelled"
    assert _sent(client) == ["NEXT[ITEM[from a bot]\n\nITEM[another bot]]"]
    assert _states(events) == [(CMD, "cancelled")]
    await _finish(client, task)


@pytest.mark.anyio
async def test_cancel_lets_an_answer_that_waited_for_the_message_end_the_turn():
    client, run, task = await _rig([])
    await _say(run, "one", CMD)
    await _say(run, "two", CMD2)
    await client._query.frames.put(_result("answer"))
    await _read(client)
    assert _results(client.yielded) == []
    await run.cancel_queued(CMD)
    await _read(client)
    assert _results(client.yielded) == ["answer"]
    await _finish(client, task)


@pytest.mark.anyio
@pytest.mark.parametrize("join, joined_to", [
    (JOIN_ANY, CMD), (CMD, CMD), (JOIN_NONE, None), (BOT, None), ("", None),
])
async def test_a_message_joins_only_the_one_its_window_named(join, joined_to):
    client, run, task = await _rig([])
    assert (await _say(run, "one", CMD, JOIN_NONE))["joined_to"] is None
    assert (await _say(run, "two", CMD2, join))["joined_to"] == joined_to
    # One bubble or two, the bot gets one message.
    assert _sent(client) == ["NEXT[ITEM[one]\n\nITEM[two]]"]
    await _finish(client, task)


@pytest.mark.anyio
async def test_a_third_message_joins_the_first_and_a_repeat_adds_nothing():
    client, run, task = await _rig([])
    await _say(run, "one", CMD, JOIN_NONE)
    await _say(run, "two", CMD2)
    assert await _say(run, "three", CMD3) == {"joined_to": CMD, "duplicate": False}
    assert await _say(run, "three", CMD3) == {"joined_to": CMD, "duplicate": True}
    assert len(client.written) == 3
    await _finish(client, task)


@pytest.mark.anyio
async def test_a_message_the_bot_already_started_is_not_added_to():
    client, run, task = await _rig([])
    await _say(run, "one", CMD, JOIN_NONE)
    run.note_lifecycle(CMD, "started")
    assert (await _say(run, "two", CMD2, CMD))["joined_to"] is None
    await _finish(client, task)


@pytest.mark.anyio
async def test_another_senders_message_is_never_joined():
    client, run, task = await _rig([])
    await _say(run, "bot note", BOT, origin="bot")
    assert (await _say(run, "one", CMD))["joined_to"] is None
    assert (await _say(run, "another note", CMD2, origin="bot"))["joined_to"] is None
    await _finish(client, task)


@pytest.mark.anyio
@pytest.mark.parametrize("clicked", [CMD, CMD2])
async def test_cancel_withdraws_the_whole_joined_message(clicked):
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD, JOIN_NONE, assets=["a"])
    await _say(run, "two", CMD2)
    await _say(run, "three", CMD3, assets=["b"])
    events.clear()

    for _ in range(2):  # a repeat is told the same
        assert await run.cancel_queued(clicked if not events else CMD) == "cancelled"
        assert json.loads(run.taken_back(clicked)) == {
            "content": "one\n\ntwo\n\nthree", "session_id": "s", "attachment_ids": ["a", "b"]}
    assert sorted(_states(events)) == [(CMD, "cancelled"), (CMD2, "cancelled"), (CMD3, "cancelled")]
    assert {e["message_id"]: e.get("joined_to") for e in events} == {CMD: None, CMD2: CMD, CMD3: CMD}
    await _finish(client, task)


@pytest.mark.anyio
async def test_a_cancel_that_comes_too_late_still_gives_the_bot_every_paragraph():
    client, run, task = await _rig([])
    await _say(run, "one", CMD, JOIN_NONE)
    await _say(run, "two", CMD2)
    await _say(run, "three", CMD3)
    client.cli.mode = "read"
    with pytest.raises(RuntimeError, match="steer_already_started"):
        await run.cancel_queued(CMD)

    assert _sent(client) == ["NEXT[ITEM[one]\n\nITEM[two]\n\nITEM[three]]"]
    assert run.taken_back(CMD) is None
    await _finish(client, task)


@pytest.mark.anyio
async def test_stop_hands_joined_messages_back_as_one():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD, JOIN_NONE, assets=["a"])
    await _say(run, "two", CMD2, assets=["b"])
    events.clear()

    await run.sweep_for_stop()

    back = {e["message_id"]: e for e in events if e["state"] == "cancelled"}
    assert back[CMD]["proof"] == "stop_sweep"
    assert json.loads(back[CMD]["readmit"]) == {
        "content": "one\n\ntwo", "session_id": "s", "attachment_ids": ["a", "b"]}
    assert "readmit" not in back[CMD2] and back[CMD2]["proof"] != "stop_sweep"
    await _finish(client, task)


@pytest.mark.anyio
async def test_stop_runs_an_added_message_by_itself_when_the_first_was_read():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD, JOIN_NONE)
    client.cli.mode = "silent"
    await _say(run, "two", CMD2, CMD)
    run.note_lifecycle(CMD, "started")
    client.cli.cancels.append(CMD)  # read, so no longer in the queue
    events.clear()

    await run.sweep_for_stop()

    [back] = [e for e in events if e["state"] == "cancelled"]
    assert back["message_id"] == CMD2 and not back.get("joined_to")
    assert back["proof"] == "stop_sweep" and json.loads(back["readmit"])["content"] == "two"
    await _finish(client, task)


@pytest.mark.anyio
async def test_codex_joins_only_a_message_its_turn_has_not_read():
    async def request(self, *args, **kwargs):
        return {}

    run = _bare_run(request=request)
    run.set_turn("turn-1")

    async def say(uuid, join, origin="user"):
        await run.steer("x", message_id=uuid, origin=origin, steer_rpc_id=None, join=join)
        return run.pending_steers[uuid].joined_to

    assert await say("m1", JOIN_NONE) is None
    assert await say("m2", "m1") == "m1"
    assert await say("m3", JOIN_ANY) == "m1"
    assert await say("m4", "another") is None  # its window drew it by itself
    run.pending_steers["m4"].started = True
    assert await say("m5", "m4") is None
