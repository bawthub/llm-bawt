"""TASK-4901: a user's next message joins the one the bot hasn't read yet."""
from __future__ import annotations

import asyncio
import json

import pytest

from agent_bridge.steer_contract import JOIN_ANY, JOIN_NONE
from tests.test_claude_active_run_next_steer import (
    _INIT, BOT, CMD, CMD2, _FakeClient, _finish, _run, _start, _states,
)
from tests.test_codex_app_server import _bare_run

CMD3 = "736a3206-0000-4000-8000-000000000003"


async def _rig(events: list):
    client = _FakeClient()
    await client._query.frames.put(_INIT)
    run = _run(client, events)
    _, task = await _start(run)
    await asyncio.sleep(0.01)
    return client, run, task


async def _say(run, text, uuid, join=JOIN_ANY, origin="user", assets=()):
    return await run.steer(
        text, priority="next", message_id=uuid, origin=origin, framed_message=f"NEXT[{text}]",
        interrupt_item=f"ITEM[{text}]", join=join,
        readmit=json.dumps({"content": text, "session_id": "s", "attachment_ids": list(assets)}),
    )


@pytest.mark.anyio
@pytest.mark.parametrize("join, joined_to", [
    (JOIN_ANY, CMD), (CMD, CMD), (JOIN_NONE, None), (BOT, None), ("", None),
])
async def test_a_message_joins_only_the_one_its_window_named(join, joined_to):
    client, run, task = await _rig([])
    assert (await _say(run, "one", CMD, JOIN_NONE))["joined_to"] is None
    assert (await _say(run, "two", CMD2, join))["joined_to"] == joined_to
    # Joined or not, the bot gets each text once, in order.
    assert [frame["message"]["content"] for frame in client.written] == ["NEXT[one]", "NEXT[two]"]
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
    client._query.receipt = {"cancelled": True}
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
    receipts = iter([True, True, False])  # the first message was read meanwhile

    async def control(request, timeout=60):
        return {"cancelled": next(receipts)}

    client._query._send_control_request = control
    with pytest.raises(RuntimeError, match="steer_already_started"):
        await run.cancel_queued(CMD)

    again = client.written[3:]
    assert [frame["message"]["content"] for frame in again] == ["NEXT[two]", "NEXT[three]"]
    assert not {frame["uuid"] for frame in again} & {CMD, CMD2, CMD3}
    assert {run._held[frame["uuid"]].joined_to for frame in again} == {CMD}
    assert run.taken_back(CMD) is None
    await _finish(client, task)


@pytest.mark.anyio
async def test_stop_hands_joined_messages_back_as_one():
    events: list[dict] = []
    client, run, task = await _rig(events)
    await _say(run, "one", CMD, JOIN_NONE, assets=["a"])
    await _say(run, "two", CMD2, assets=["b"])
    client._query.receipt = {"still_queued": [], "cancelled": [CMD, CMD2]}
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
    await _say(run, "two", CMD2)
    run.note_lifecycle(CMD, "started")
    client._query.receipt = {"still_queued": [], "cancelled": [CMD2]}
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
