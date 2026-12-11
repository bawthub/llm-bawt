"""Session persistence policy: the one place that decides what a turn writes.

Every per-turn writer (history messages, steer rows, turn-log content, the
debug turn file) goes through the turn's ``SessionPersistence`` sink instead of
calling its store directly. The sink is resolved once per turn from the
session; writers never ask "is this session private?" themselves.

``DurableSink`` is today's behaviour: every write goes straight to its store.
A private session gets a different sink (TASK-3002) that keeps messages out of
the database; adding that sink must not need any writer to change.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable


class SessionPersistence(ABC):
    """What one turn is allowed to persist, and where."""

    #: True when nothing from the session may outlive it.
    private: bool = False

    @abstractmethod
    def add_history_message(self, history_manager: Any, role: str, content: str, **kwargs: Any) -> Any:
        """Record one conversation message through the bot's history manager."""

    @abstractmethod
    def add_memory_message(self, memory_client: Any, *args: Any, **kwargs: Any) -> Any:
        """Record one conversation message through a memory client (steer path)."""

    @abstractmethod
    def turn_log_fields(self, fields: dict[str, Any]) -> dict[str, Any]:
        """Return the turn-log fields to store for this turn.

        The turn-log row itself is the turn's admission fence, so it is always
        written; a sink may only reduce the content it carries.
        """

    @abstractmethod
    def write_debug_turn(self, writer: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Write the optional on-disk debug turn file."""


class DurableSink(SessionPersistence):
    """Persist everything, exactly as before the sink existed."""

    private = False

    def add_history_message(self, history_manager, role, content, **kwargs):
        return history_manager.add_message(role, content, **kwargs)

    def add_memory_message(self, memory_client, *args, **kwargs):
        return memory_client.add_message(*args, **kwargs)

    def turn_log_fields(self, fields):
        return fields

    def write_debug_turn(self, writer, *args, **kwargs):
        writer(*args, **kwargs)


DURABLE = DurableSink()


def persistence_for_session(session_id: str | None = None) -> SessionPersistence:
    """Resolve the sink for a session. Every session is durable until private sessions land."""
    return DURABLE
