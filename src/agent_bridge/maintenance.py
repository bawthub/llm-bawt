"""Exact explicit maintenance-command classification, shared by app and bridge."""
from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

# Every app-authored /new receipt starts with one of these (agent_bridge.continuity).
# The second is the wording stored before TASK-3851.
RESET_CONFIRMATION = "New conversation started."
RESET_RECEIPT_PREFIXES = (RESET_CONFIRMATION, "Session reset.")


def is_compact_command(message: str | None) -> bool:
    """Recognize a leading slash command, never mentions or /compactness."""
    parts = (message or "").lstrip().split(maxsplit=1)
    return bool(parts and parts[0] == "/compact")


# In a compacting turn's usage: the bridge's own line, worked or not, is the
# whole reply. Only the bridge can tell; the text alone could be the bot's.
COMPACT_NOTE_IS_REPLY = "context_action_is_reply"


def is_compact_receipt(usage: Mapping[str, Any] | None) -> bool:
    """Whether the bridge said a turn's whole reply is its own line for a compaction."""
    return (isinstance(usage, Mapping) and usage.get("context_action") == "compact"
            and usage.get(COMPACT_NOTE_IS_REPLY) is True)


_SEED_SIZE = re.compile(r"(\d{1,6})([mhdwk])", re.IGNORECASE)
_WINDOW_MINUTES = {"m": 1, "h": 60, "d": 24 * 60, "w": 7 * 24 * 60}


@dataclass(frozen=True)
class SeedSize:
    """How much raw history a ``/new`` seeds (TASK-3395): a time window or a token budget.

    Exactly one of ``minutes``/``tokens`` is set. It replaces only the raw
    history limits (``history_tokens``, ``history_max_age_hours``); scope,
    summaries, per-message caps and the prompt budget still apply.
    """

    minutes: int | None = None
    tokens: int | None = None

    @property
    def label(self) -> str:
        if self.tokens is not None:
            return f"{self.tokens // 1000}k"
        minutes = int(self.minutes or 0)
        if minutes and minutes % _WINDOW_MINUTES["d"] == 0:
            return f"{minutes // _WINDOW_MINUTES['d']}d"
        return f"{minutes // 60}h" if minutes % 60 == 0 else f"{minutes}m"

    def to_dict(self) -> dict:
        return {"minutes": self.minutes} if self.minutes is not None else {"tokens": self.tokens}

    @classmethod
    def from_dict(cls, raw) -> SeedSize | None:
        """Decode a stored size; anything malformed is no override, never a guess."""
        if not isinstance(raw, dict):
            return None
        for key in ("minutes", "tokens"):
            value = raw.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                return cls(**{key: value})
        return None

    @classmethod
    def parse(cls, token: str) -> SeedSize | None:
        """``90m``, ``1h`` or ``30k``; anything else is not a size."""
        match = _SEED_SIZE.fullmatch(token or "")
        if not match:
            return None
        value, unit = int(match.group(1)), match.group(2).lower()
        if value <= 0:
            return None
        if unit == "k":
            return cls(tokens=value * 1000)
        return cls(minutes=value * _WINDOW_MINUTES[unit])


@dataclass(frozen=True)
class NewCommand:
    """A parsed ``/new`` command (TASK-3394).

    The one parser every caller uses. ``seed`` is an optional leading size
    (``/new 1h``, ``/new 90m``, ``/new 30k``, TASK-3395) setting how much raw
    history seeds the new session. ``follow_up`` is the message after it that
    runs in the new session, or None for a bare ``/new`` (with or without a size).
    """

    follow_up: str | None
    seed: SeedSize | None = None


def parse_new_command(message: str | None) -> NewCommand | None:
    """Parse ``/new`` as a complete leading token, never /newspaper or mentions.

    Only the FIRST token after ``/new`` can be a size, and only an exact
    ``<digits>m|h|k``; everything after it is the follow-up message.
    """
    stripped = (message or "").lstrip()
    parts = stripped.split(maxsplit=1)
    if not parts or parts[0] != "/new":
        return None
    rest = stripped[len("/new"):].strip()
    tokens = rest.split(maxsplit=1)
    seed = SeedSize.parse(tokens[0]) if tokens else None
    if seed is None:
        return NewCommand(follow_up=rest or None)
    return NewCommand(follow_up=(tokens[1].strip() if len(tokens) > 1 else "") or None, seed=seed)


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
    return role == "assistant" and (content or "").strip().startswith(RESET_RECEIPT_PREFIXES)


def is_clear_command(message: str | None) -> bool:
    """Recognize /clear as a complete leading token, not /clearly or mentions."""
    parts = (message or "").lstrip().split(maxsplit=1)
    return bool(parts and parts[0] == "/clear")
