"""Typed results returned by the memory client (TASK-1222).

``client.py`` re-exports this class; import it from there.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class MessageResult:
    """Result from a message operation."""
    id: str
    role: str
    content: str
    bot_id: str
    session_id: str | None = None
    created_at: str | None = None

    @classmethod
    def from_dict(cls, data: dict) -> "MessageResult":
        return cls(
            id=data.get("id", ""),
            role=data.get("role", ""),
            content=data.get("content", ""),
            bot_id=data.get("bot_id", ""),
            session_id=data.get("session_id"),
            created_at=data.get("created_at"),
        )
