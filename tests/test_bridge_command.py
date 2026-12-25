"""The command one agent turn sends to its bridge (TASK-3974)."""
import dataclasses
import inspect

import pytest

from agent_bridge.chat_command import ChatSendCommand
from agent_bridge.subscriber import RedisSubscriber
from tests.bridge_command_support import command_for


def test_every_field_is_an_argument_the_publisher_accepts():
    accepted = {field.name for field in dataclasses.fields(ChatSendCommand)}
    accepted |= set(inspect.signature(RedisSubscriber.send_command).parameters) - {"self", "values"}
    assert set(command_for({})) <= accepted


def test_blank_text_is_left_out_and_numbers_are_parsed():
    command = command_for({
        "bot_id": " ", "effort": " High ", "max_turns": 0,
        "context_window": "200000", "compact_threshold": 0,
    })
    assert command["bot_id"] is None
    assert command["effort"] == "high"
    assert command["max_turns"] == 0
    assert command["context_window"] == 200000
    assert command["compact_threshold"] is None


def test_a_scoped_turn_never_touches_the_canonical_thread():
    thread = {"thread_session_id": "t", "thread_resume_id": "p", "fork_session": True}
    command = command_for(thread)
    assert (command["thread_session_id"], command["thread_resume_id"], command["fork_session"]) == ("t", "p", True)
    command = command_for({**thread, "session_scope": "quota-fallback"})
    assert (command["thread_session_id"], command["thread_resume_id"], command["fork_session"]) == (None, None, False)


@pytest.mark.parametrize("provider,expected", [("local", "http://model.invalid"), ("openrouter", None)])
def test_only_the_local_provider_sends_its_base_url(provider, expected):
    command = command_for({"base_url": "http://model.invalid", "access_path_provider": provider})
    assert command["local_base_url"] == expected


def test_malformed_options_are_not_forwarded():
    command = command_for({
        "disallowed_tools": "Bash", "openrouter_provider": "x", "responses_apply_patch": "other",
        "responses_strict_tools": "yes",
    })
    assert command["disallowed_tools"] is None
    assert command["openrouter_provider"] is None
    assert command["responses_apply_patch"] is None
    assert command["responses_strict_tools"] is False
