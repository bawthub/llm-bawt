"""TASK-4901: the steer route saves a joined message as part of the waiting one."""
from __future__ import annotations

import asyncio
from contextlib import ExitStack
from unittest.mock import MagicMock

import pytest

from agent_bridge.steer_contract import JOIN_NONE
from tests.steer_session_fixture import owned_steer_store
from tests.test_steer_capabilities import _harness, _turn


@pytest.fixture
def rig(monkeypatch):
    published = []

    class _Timeline:
        def __init__(self, *a, message_id=None, **k):
            self.message_id = message_id

        async def content_offset(self, *a):
            return None

        async def publish(self, *a, joined_id=None):
            published.append((self.message_id, joined_id))

    monkeypatch.setattr("llm_bawt.service.steer_timeline.SteerTimeline", _Timeline)
    memory = MagicMock()
    backend = memory.get_short_term_manager.return_value._backend
    with ExitStack() as stack:
        def steer(result, *, message="and this", **fields):
            chat, service, subscriber = _harness(
                monkeypatch, lambda turn: stack.enter_context(owned_steer_store(turn)),
                _turn(agent_backend="claude-code", agent_steer_caps="next,now"), result=result)
            service.get_memory_client = lambda *args: memory
            response = asyncio.run(chat.steer_active_turn(service, chat.ChatSteerRequest(**{
                "turn_id": "turn-live", "bot_id": "target", "user_id": "operator",
                "message_id": "message-2", "message": message, "priority": "next", **fields})))
            return response, subscriber.send_steer.await_args.kwargs

        steer.memory, steer.added, steer.published = memory, backend.add_to_message, published
        steer.has_joined = backend.has_joined_messages
        yield steer


def test_a_joined_message_is_saved_in_the_waiting_one(rig):
    rig.added.return_value = True
    response, sent = rig({"ok": True, "joined_to": "message-1"}, join="message-1")
    assert sent["join"] == "message-1"
    assert response.joined_to == "message-1" and response.persisted
    assert rig.added.call_args.args[:3] == ("message-1", "message-2", "and this")
    rig.memory.add_message.assert_not_called()
    assert rig.published == [("message-1", "message-2")]


def test_a_message_that_joined_nothing_gets_its_own_row(rig):
    response, sent = rig({"ok": True, "joined_to": None, "duplicate": False})
    assert sent["join"] == JOIN_NONE
    assert response.joined_to is None
    rig.added.assert_not_called()
    assert rig.memory.add_message.call_args.args[1] == "and this"


def test_it_gets_its_own_row_when_the_waiting_one_was_never_saved(rig):
    rig.added.return_value = False
    response, _ = rig({"ok": True, "joined_to": "message-1"}, join="message-1")
    assert response.joined_to is None
    assert rig.memory.add_message.call_args.args[1] == "and this"


def test_resending_the_first_message_never_saves_over_what_was_added(rig):
    rig.has_joined.return_value = True
    response, _ = rig({"ok": True, "joined_to": None, "duplicate": True})
    assert response.joined_to is None and response.persisted
    rig.has_joined.assert_called_once_with("message-2")
    rig.added.assert_not_called()
    rig.memory.add_message.assert_not_called()


def test_resending_a_message_nothing_was_added_to_repairs_its_own_row(rig):
    rig.has_joined.return_value = False
    rig({"ok": True, "joined_to": None, "duplicate": True})
    assert rig.memory.add_message.call_args.args[1] == "and this"


@pytest.mark.parametrize("fields", [{"message": "/usage"}, {"priority": "now"}])
def test_commands_and_interrupts_never_join(rig, fields):
    _, sent = rig({"ok": True}, join="any", **fields)
    assert "join" not in sent
