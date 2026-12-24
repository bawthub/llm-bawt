"""Administrative memory/history operations for the storage facade."""

from __future__ import annotations

from typing import Any

from llm_bawt.memory.ownership import MemoryAuthority
from llm_bawt.utils.off_loop import off_loop


class StorageAdminMixin:
    """Maintenance and UX operations sharing the facade's cached backends."""

    @off_loop
    def stats(self, bot_id: str = "default", *,
                    authority: MemoryAuthority | None = None) -> dict[str, Any]:
        """Return memory/message statistics."""
        backend = self._get_backend(bot_id)
        return backend.stats(authority=authority)

    @off_loop
    def preview_recent_messages(
        self, bot_id: str = "default", count: int = 10, *,
        user_id: str, session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        backend = self._get_backend(bot_id)
        return backend.preview_recent_messages(count, user_id=user_id, session_id=session_id)

    @off_loop
    def preview_messages_since_minutes(
        self, bot_id: str = "default", minutes: int = 60, *,
        user_id: str, session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        backend = self._get_backend(bot_id)
        return backend.preview_messages_since_minutes(minutes, user_id=user_id, session_id=session_id)

    @off_loop
    def preview_ignored_messages(self, bot_id: str = "default", *, user_id: str) -> list[dict[str, Any]]:
        backend = self._get_backend(bot_id)
        return backend.preview_ignored_messages(user_id=user_id)

    @off_loop
    def ignore_recent_messages(
        self, bot_id: str = "default", count: int = 10, *,
        user_id: str, session_id: str | None = None,
    ) -> int:
        backend = self._get_backend(bot_id, provision_schema=True)
        return backend.ignore_recent_messages(count, user_id=user_id, session_id=session_id)

    @off_loop
    def ignore_messages_since_minutes(
        self, bot_id: str = "default", minutes: int = 60, *,
        user_id: str, session_id: str | None = None,
    ) -> int:
        backend = self._get_backend(bot_id, provision_schema=True)
        return backend.ignore_messages_since_minutes(minutes, user_id=user_id, session_id=session_id)

    @off_loop
    def forget_owned_messages(
        self, bot_id: str = "default", *, user_id: str, session_id: str | None = None,
        count: int | None = None, minutes: int | None = None,
    ) -> dict[str, Any]:
        backend = self._get_backend(bot_id, provision_schema=True)
        return backend.forget_owned_messages(
            user_id=user_id, session_id=session_id, count=count, minutes=minutes)

    @off_loop
    def get_message_by_id(
        self, bot_id: str = "default", message_id: str = "",
        before: int = 0, after: int = 0,
    ) -> dict | None:
        backend = self._get_backend(bot_id)
        result = backend.get_message_by_id(message_id, before=before, after=after)
        if result is None:
            return None
        if "message" in result:
            combined = [*result.get("before", []), result["message"], *result.get("after", [])]
            hydrated = self.hydrate_message_authors(combined, bot_id=bot_id)
            offset = len(result.get("before", []))
            return {
                "before": hydrated[:offset],
                "message": hydrated[offset],
                "after": hydrated[offset + 1 :],
            }
        return self.hydrate_message_authors([result], bot_id=bot_id)[0]

    @off_loop
    def ignore_message_by_id(
        self, bot_id: str = "default", message_id: str = "", user_id: str | None = None,
    ) -> bool:
        backend = self._get_backend(bot_id, provision_schema=True)
        return backend.ignore_message_by_id(message_id, user_id=user_id)

    @off_loop
    def truncate_message_to_heard(
        self, bot_id: str = "default", message_id: str = "", char_offset: int = 0, user_id: str | None = None,
    ) -> str | None:
        backend = self._get_backend(bot_id, provision_schema=True)
        return backend.truncate_message_to_heard(message_id, char_offset, user_id=user_id)

    @off_loop
    def restore_ignored_messages(self, bot_id: str = "default", user_id: str | None = None) -> int:
        backend = self._get_backend(bot_id, provision_schema=True)
        return backend.restore_ignored_messages(user_id=user_id)

    @off_loop
    def get_messages_for_summary(
        self, bot_id: str = "default", summary_id: str = "", user_id: str | None = None,
    ) -> list[dict[str, Any]]:
        manager = self.get_short_term_manager(bot_id)
        rows = manager.get_messages_for_summary(summary_id, user_id=user_id)
        results: list[dict[str, Any]] = []
        for row in rows:
            results.append(
                {
                    "id": getattr(row, "db_id", None),
                    "role": getattr(row, "role", ""),
                    "content": getattr(row, "content", ""),
                    "timestamp": getattr(row, "timestamp", 0.0),
                    "session_id": getattr(row, "session_id", None),
                    "author_entity_type": getattr(row, "author_entity_type", None),
                    "author_entity_id": getattr(row, "author_entity_id", None),
                }
            )
        return results

    @off_loop
    def mark_messages_recalled(self, bot_id: str = "default", message_ids: list[str] | None = None) -> int:
        manager = self.get_short_term_manager(bot_id, provision_schema=True)
        return manager.mark_messages_recalled(message_ids or [])
