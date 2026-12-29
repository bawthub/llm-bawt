"""The app's own client for one bot's stored history.

Reads and writes PostgreSQL in this process. It is app code: it carries the
user it was built for (or none, for the operator's bot-wide routes) and every
query it runs is limited to that owner. Bots reach history through the MCP
tools in ``server.py`` instead.
"""

from __future__ import annotations

import asyncio
import threading
from typing import Any, TYPE_CHECKING

from llm_bawt.memory.ownership import MemoryAuthority
from llm_bawt.message_authorship import AuthorReference, normalize_author, require_system_author
from llm_bawt.utils.bot_identity import require_bot_id
from llm_bawt.utils.config import Config

if TYPE_CHECKING:
    from llm_bawt.memory.storage import MemoryStorage
    from llm_bawt.memory.postgresql import PostgreSQLShortTermManager

__all__ = ["MemoryClient", "get_memory_client"]


def _run_async(coro):
    """Run an async coroutine from sync context."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)
    # In an async context: run it on a loop of its own, in another thread.
    import concurrent.futures

    with concurrent.futures.ThreadPoolExecutor() as pool:
        return pool.submit(asyncio.run, coro).result()


class MemoryClient:
    """One bot's messages and sessions, for one user or for the operator."""

    def __init__(self, config: Config, bot_id: str = "", user_id: str | None = None):
        self.config = config
        self.bot_id = require_bot_id(bot_id, "MemoryClient")
        self.user_id = user_id
        self._manager: PostgreSQLShortTermManager | None = None
        self._manager_lock = threading.Lock()

    def get_short_term_manager(self) -> "PostgreSQLShortTermManager":
        """This owner's history manager, the ``HistoryManager`` backend.

        Built without provisioning, so a read never takes DDL locks; its
        writes provision the bot's tables themselves.
        """
        with self._manager_lock:
            if self._manager is None:
                from llm_bawt.memory.postgresql import PostgreSQLShortTermManager

                self._manager = PostgreSQLShortTermManager(
                    self.config, self.bot_id, self.user_id, provision_schema=False,
                )
            return self._manager

    def _get_storage(self) -> "MemoryStorage":
        from llm_bawt.memory.storage import get_storage

        return get_storage()

    def _backend(self, *, provision: bool = False):
        return self._get_storage().get_backend(self.bot_id, provision_schema=provision)

    def _history_user(self, user_id: str | None) -> str | None:
        """The owner a call acts for; a bound client never acts for another."""
        if self.user_id is not None:
            if user_id is not None and user_id != self.user_id:
                raise ValueError("History user does not match client owner")
            user_id = self.user_id
        if user_id is not None and not user_id.strip():
            raise ValueError("History requires a nonblank user_id")
        return user_id

    def _forget_scope(self, session_id: str | None = None) -> dict[str, Any]:
        """Owner and optional thread for count/time selection (TASK-2279).

        A bot partition holds every user's threads, so a user-less client
        cannot select by count or time.
        """
        if not self.user_id:
            raise ValueError("a user-bound memory client is required to select messages by count or time")
        return {"user_id": self.user_id, **({"session_id": session_id} if session_id else {})}

    # ---------- Messages ----------

    def get_messages(
        self,
        since_seconds: int | None = None,
        limit: int | None = None,
        session_id: str | None = None,
        user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Stored messages with their author envelopes, oldest first.

        ``session_id`` reads one thread's transcript. ``user_id`` limits the
        read to that user's sessions and defaults to the client's own owner.
        """
        return _run_async(self._get_storage().get_messages(
            bot_id=self.bot_id, since_seconds=since_seconds, limit=limit,
            session_id=session_id, user_id=self._history_user(user_id),
        ))

    def get_message_by_id(self, message_id: str) -> dict | None:
        """One message, by id or a prefix of it, with its author envelope.

        A client bound to a user finds only that user's messages.
        """
        return _run_async(self._get_storage().admin.get_message_by_id(
            bot_id=self.bot_id, message_id=message_id, user_id=self.user_id))

    def add_message(
        self,
        role: str,
        content: str,
        session_id: str | None = None,
        timestamp: float | None = None,
        message_id: str | None = None,
        attachments: list[dict] | None = None,
        reasoning: str | None = None,
        author_entity_type: str | None = None,
        author_entity_id: str | None = None,
        *,
        system_author: AuthorReference | None = None,
    ) -> str:
        """Store one user- or bot-authored message; returns its id.

        ``system_author`` is the app's own writers' route for a line neither wrote.
        """
        return self.get_short_term_manager().add_message(
            role, content, timestamp=timestamp, message_id=message_id,
            attachments=attachments, reasoning=reasoning, session_id=session_id,
            author=(normalize_author(author_entity_type, author_entity_id) if system_author is None
                    else require_system_author(system_author)),
        )

    def clear_messages(self, *, user_id: str | None = None) -> int:
        """Delete one user's messages, or the whole bot's for the operator."""
        user_id = self._history_user(user_id)
        storage = self._get_storage()
        if user_id is None:
            return int(_run_async(storage.clear_all_messages(bot_id=self.bot_id)))
        return int(_run_async(storage.clear_messages(bot_id=self.bot_id, user_id=user_id)))

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """One of this owner's session rows, or None."""
        return self.get_short_term_manager().get_session(session_id)

    # ---------- Counts, previews, forget and restore ----------

    def stats(self) -> dict[str, Any]:
        return self._backend().stats(
            authority=MemoryAuthority(user_id=self.user_id, operator=self.user_id is None))

    def preview_recent_messages(self, count: int = 10) -> list[dict[str, Any]]:
        scope = self._forget_scope()
        return self._backend().preview_recent_messages(count=count, **scope)

    def preview_messages_since_minutes(self, minutes: int) -> list[dict[str, Any]]:
        scope = self._forget_scope()
        return self._backend().preview_messages_since_minutes(minutes=minutes, **scope)

    def preview_ignored_messages(self) -> list[dict[str, Any]]:
        return self._backend().preview_ignored_messages(**self._forget_scope())

    def forget_recent_messages(self, count: int, *, session_id: str | None = None) -> dict[str, Any]:
        scope = self._forget_scope(session_id)
        return self._backend(provision=True).forget_owned_messages(count=int(count), **scope)

    def forget_messages_since_minutes(self, minutes: int, *, session_id: str | None = None) -> dict[str, Any]:
        scope = self._forget_scope(session_id)
        return self._backend(provision=True).forget_owned_messages(minutes=int(minutes), **scope)

    def ignore_message_by_id(self, message_id: str, *, user_id: str | None = None) -> bool:
        """Move a specific message to the forgotten table."""
        user_id = self._history_user(user_id)
        return bool(self._backend(provision=True).ignore_message_by_id(message_id, user_id=user_id))

    def restore_ignored_messages(self, *, user_id: str | None = None) -> int:
        user_id = self._history_user(user_id)
        return int(self._backend(provision=True).restore_ignored_messages(user_id=user_id))

    def truncate_message_to_heard(
        self, message_id: str, char_offset: int, *, user_id: str | None = None,
    ) -> str | None:
        """TASK-2992: cut a stored reply to the part the user heard; None if no such message."""
        user_id = self._history_user(user_id)
        return self._backend(provision=True).truncate_message_to_heard(
            message_id, char_offset, user_id=user_id)


def get_memory_client(config: Config, bot_id: str = "", user_id: str | None = None) -> MemoryClient:
    """Build the client for one bot, and one user when given."""
    return MemoryClient(config=config, bot_id=bot_id, user_id=user_id)
