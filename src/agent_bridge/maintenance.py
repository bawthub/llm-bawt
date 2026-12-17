"""Exact explicit maintenance-command classification, shared by app and bridge."""
from __future__ import annotations

from dataclasses import dataclass

# Every app-authored /new receipt starts with this (agent_bridge.continuity).
RESET_RECEIPT_PREFIX = "Session reset."


def is_compact_command(message: str | None) -> bool:
    """Recognize a leading slash command, never mentions or /compactness."""
    parts = (message or "").lstrip().split(maxsplit=1)
    return bool(parts and parts[0] == "/compact")


@dataclass(frozen=True)
class NewCommand:
    """A parsed ``/new`` command (TASK-3394).

    The one parser every caller uses, so an argument added later (TASK-3395's
    seed size) is read in one place. ``follow_up`` is the message that runs in
    the new session, or None for a bare ``/new``.
    """

    follow_up: str | None


def parse_new_command(message: str | None) -> NewCommand | None:
    """Parse ``/new`` as a complete leading token, never /newspaper or mentions."""
    stripped = (message or "").lstrip()
    parts = stripped.split(maxsplit=1)
    if not parts or parts[0] != "/new":
        return None
    return NewCommand(follow_up=stripped[len("/new"):].strip() or None)


def is_new_command(message: str | None) -> bool:
    """Recognize /new as a complete leading token, not /newspaper or mentions."""
    return parse_new_command(message) is not None


def new_command_follow_up(message: str | None) -> str | None:
    """The message after ``/new``; None for a bare /new or any other text."""
    command = parse_new_command(message)
    return command.follow_up if command else None


def is_reset_bookkeeping(role: str | None, content: str | None) -> bool:
    """A bare ``/new`` or the receipt the app stored for a reset.

    Neither is conversation, so no model context carries them. ``/new <task>``
    is a real request: its message and answer are conversation.
    """
    if role == "user":
        command = parse_new_command(content)
        return command is not None and command.follow_up is None
    return role == "assistant" and (content or "").strip().startswith(RESET_RECEIPT_PREFIX)


def is_clear_command(message: str | None) -> bool:
    """Recognize /clear as a complete leading token, not /clearly or mentions."""
    parts = (message or "").lstrip().split(maxsplit=1)
    return bool(parts and parts[0] == "/clear")
