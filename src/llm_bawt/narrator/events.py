"""What happens in a turn, as Narrator hears about it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class UserSaid:
    text: str
    asks_doing: bool = False  # like "what are you doing?": the running step answers it


@dataclass(frozen=True)
class TextDelta:
    text: str
    earlier: bool = False  # written before the bot had the user's last words, so no answer to them


@dataclass(frozen=True)
class StepWriting:
    """The bot is still writing the call; ``args`` is what there is of it so far."""
    id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepStarted:
    id: str
    tool: str
    args: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class StepEnded:
    id: str
    error: str | None = None


@dataclass(frozen=True)
class TurnEnded:
    pass


Event = UserSaid | TextDelta | StepWriting | StepStarted | StepEnded | TurnEnded
