"""Administrative memory/history operations for the storage facade."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from llm_bawt.memory.ownership import MemoryAuthority
from llm_bawt.utils.off_loop import off_loop

if TYPE_CHECKING:
    from .storage import MemoryStorage


class HistoryAdmin:
    """Reading, hiding and restoring single messages and dreams, and the counts."""

    def __init__(self, storage: MemoryStorage) -> None:
        self._storage = storage

    @off_loop
    def stats(self, bot_id: str = "default", *,
                    authority: MemoryAuthority | None = None) -> dict[str, Any]:
        """Return memory/message statistics."""
        backend = self._storage.get_backend(bot_id)
        return backend.stats(authority=authority)

    @off_loop
    def preview_recent_messages(
        self, bot_id: str = "default", count: int = 10, *,
        user_id: str, session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        backend = self._storage.get_backend(bot_id)
        return backend.preview_recent_messages(count, user_id=user_id, session_id=session_id)

    @off_loop
    def preview_messages_since_minutes(
        self, bot_id: str = "default", minutes: int = 60, *,
        user_id: str, session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        backend = self._storage.get_backend(bot_id)
        return backend.preview_messages_since_minutes(minutes, user_id=user_id, session_id=session_id)

    @off_loop
    def preview_ignored_messages(self, bot_id: str = "default", *, user_id: str) -> list[dict[str, Any]]:
        backend = self._storage.get_backend(bot_id)
        return backend.preview_ignored_messages(user_id=user_id)

    @off_loop
    def ignore_recent_messages(
        self, bot_id: str = "default", count: int = 10, *,
        user_id: str, session_id: str | None = None,
    ) -> int:
        backend = self._storage.get_backend(bot_id, provision_schema=True)
        return backend.ignore_recent_messages(count, user_id=user_id, session_id=session_id)

    @off_loop
    def ignore_messages_since_minutes(
        self, bot_id: str = "default", minutes: int = 60, *,
        user_id: str, session_id: str | None = None,
    ) -> int:
        backend = self._storage.get_backend(bot_id, provision_schema=True)
        return backend.ignore_messages_since_minutes(minutes, user_id=user_id, session_id=session_id)

    @off_loop
    def get_message_by_id(
        self, bot_id: str = "default", message_id: str = "",
        before: int = 0, after: int = 0, *, user_id: str | None = None,
    ) -> dict | None:
        backend = self._storage.get_backend(bot_id)
        result = backend.get_message_by_id(message_id, before=before, after=after, user_id=user_id)
        if result is None:
            return None
        if "message" in result:
            combined = [*result.get("before", []), result["message"], *result.get("after", [])]
            hydrated = self._storage.hydrate_message_authors(combined, bot_id=bot_id)
            offset = len(result.get("before", []))
            return {
                "before": hydrated[:offset],
                "message": hydrated[offset],
                "after": hydrated[offset + 1 :],
            }
        return self._storage.hydrate_message_authors([result], bot_id=bot_id)[0]

    @off_loop
    def with_dreams(self, rows: list[dict], bot_id: str, user_id: str, *,
                    session_id: str | None = None, before: float | None = None) -> list[dict]:
        """``rows`` (oldest first) with the user's dreams of that time in place, role ``dream``."""
        from . import dreams

        with self._storage.get_backend(bot_id).engine.connect() as conn:
            return dreams.among(conn, rows, bot_id, user_id, session_id=session_id, before=before)

    @off_loop
    def get_dream(self, bot_id: str, user_id: str, dream_id: str) -> dict | None:
        """One dream as a history row, by id or prefix."""
        from . import dreams

        with self._storage.get_backend(bot_id).engine.connect() as conn:
            dream = dreams.by_id(conn, bot_id, user_id, dream_id)
        return dreams.as_row(dream) if dream else None

    @off_loop
    def ignore_message_by_id(
        self, bot_id: str = "default", message_id: str = "", user_id: str | None = None,
    ) -> bool:
        backend = self._storage.get_backend(bot_id, provision_schema=True)
        return backend.ignore_message_by_id(message_id, user_id=user_id)

    @off_loop
    def restore_ignored_messages(self, bot_id: str = "default", user_id: str | None = None) -> int:
        backend = self._storage.get_backend(bot_id, provision_schema=True)
        return backend.restore_ignored_messages(user_id=user_id)
