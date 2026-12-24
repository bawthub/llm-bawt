"""Immutable per-call history authority; never attach request users to a backend.

The message predicate supplements (never replaces) bot-access/author
eligibility. The activation lookup stays in each SQL statement: activating a
bot must not leave a cached backend with legacy permissions.
"""
from __future__ import annotations

from dataclasses import dataclass

from llm_bawt.memory.ownership_migration import ACTIVATIONS
from llm_bawt.utils.bot_partition import sanitize_table_name


def not_private_sql(session_column: str = "session_id") -> str:
    """Message predicate leaving out private sessions (TASK-3968).

    They save nothing now; earlier versions stored some of their text, which
    must never show up as ordinary history.
    """
    return (f"NOT EXISTS (SELECT 1 FROM sessions private_session"
            f" WHERE private_session.id = {session_column} AND private_session.is_private)")


@dataclass(frozen=True)
class MemoryAuthority:
    user_id: str | None = None
    operator: bool = False

    def __post_init__(self) -> None:
        if self.user_id is not None and (
            not isinstance(self.user_id, str) or not self.user_id.strip()
            or self.user_id != self.user_id.strip()
        ):
            raise ValueError("memory owner must be a nonblank user identity")
        if self.operator and self.user_id is not None:
            raise ValueError("operator and personal memory authority are exclusive")

    def scope(self, bot_id: str) -> MemoryOwnership:
        return MemoryOwnership(bot_id, self)


# Omission is not operator authority. Unmarked bots still retain legacy behavior.
NO_MEMORY_AUTHORITY = MemoryAuthority()
OPERATOR_MEMORY_AUTHORITY = MemoryAuthority(operator=True)


@dataclass(frozen=True)
class MemoryOwnership:
    bot_id: str
    authority: MemoryAuthority

    @property
    def params(self) -> dict:
        return {
            "memory_owner_bot": self.bot_id,
            "memory_owner_partition": sanitize_table_name(self.bot_id),
            "memory_owner_user": self.authority.user_id,
        }

    @property
    def active(self) -> str:
        return f"""EXISTS (SELECT 1 FROM {ACTIVATIONS} ownership_activation
            WHERE ownership_activation.bot_id=:memory_owner_partition)"""

    @property
    def message_read_predicate(self) -> str:
        """Keep message search/stat reads in the caller's user scope."""
        if self.authority.operator:
            return not_private_sql()
        return f"""{not_private_sql()} AND (NOT ({self.active}) OR session_id IN (
            SELECT s.id FROM sessions s
            WHERE s.bot_id=:memory_owner_bot AND s.user_id=:memory_owner_user))"""
