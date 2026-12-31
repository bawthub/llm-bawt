"""TASK-3539: a local slash command's stdout becomes the turn's reply."""

from types import SimpleNamespace

import pytest
from claude_agent_sdk.types import ResultMessage, SystemMessage, UserMessage

from claude_code_bridge.local_command import (
    local_command_text,
    result_fallback_text,
)

STDOUT = "<local-command-stdout>You asked for a color; I picked teal.</local-command-stdout>"


def test_system_local_command_message():
    msg = SystemMessage(subtype="local_command", data={
        "type": "system", "subtype": "local_command", "content": STDOUT, "level": "info",
    })
    assert local_command_text(msg) == "You asked for a color; I picked teal."


def test_user_message_with_tagged_stdout():
    assert local_command_text(UserMessage(content=STDOUT)) == "You asked for a color; I picked teal."


@pytest.mark.parametrize("ack", [
    "Compacted",
    "Compacted (ctrl+o to see full summary)",
    "Compacted PreCompact [callback] completed successfully: Write a concise continuity summary.",
])
def test_compact_acknowledgement_is_not_reply_text(ack):
    """The bridge's own "Compacted: X → Y" line is the reply (TASK-3781)."""
    tagged = f"<local-command-stdout>{ack}</local-command-stdout>"
    assert local_command_text(UserMessage(content=tagged)) == ""


def test_output_that_only_starts_like_the_acknowledgement_is_kept():
    text = "Compacted soil drains slowly."
    tagged = f"<local-command-stdout>{text}</local-command-stdout>"
    assert local_command_text(UserMessage(content=tagged)) == text


def test_ordinary_messages_carry_no_stdout():
    assert local_command_text(UserMessage(content="hello")) == ""
    assert local_command_text(SystemMessage(subtype="init", data={"subtype": "init"})) == ""
    assert local_command_text(SimpleNamespace(content=[{"type": "text"}])) == ""


def test_result_fallback_strips_tags_or_keeps_plain_text():
    assert result_fallback_text(SimpleNamespace(result=STDOUT)) == "You asked for a color; I picked teal."
    assert result_fallback_text(SimpleNamespace(result="  plain  ")) == "plain"
    assert result_fallback_text(SimpleNamespace(result=None)) == ""
