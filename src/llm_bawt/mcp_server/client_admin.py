"""Admin / UX operations for the memory client facade (TASK-1222).

Mirrors llm-service ``/v1/memory`` endpoints. Server mode calls MCP tools;
embedded mode uses the facade's storage backends.
"""

from __future__ import annotations

from typing import Any



def _wire(scope: dict[str, Any]) -> dict[str, Any]:
    """Server mode: the signed principal carries the user, not an argument."""
    return {k: v for k, v in scope.items() if k != "user_id"}


def _owner_arg(user_id: str | None) -> dict[str, Any]:
    """An explicit owner for by-ID mutations, as ``messages_clear`` sends."""
    return {} if user_id is None else {"user_id": user_id}


class MemoryClientAdminMixin:
    """Stats, previews and forget/ignore operations."""

    def stats(self) -> dict[str, Any]:
        self._ensure_initialized()
        if self.server_url:
            return self._call_server("system_stats", {"bot_id": self.bot_id})
        storage = self._get_storage()
        backend = storage.get_backend(self.bot_id)
        return backend.stats(authority=self._memory_authority)

    def _forget_scope(self, session_id: str | None) -> dict[str, Any]:
        """Owner and optional thread for count/time selection (TASK-2279).

        The client's bound user owns the selection; a bot partition holds every
        user's threads, so a user-less client cannot select by count or time.
        """
        user_id = self._service_principal.user_id
        if not user_id:
            raise ValueError("a user-bound memory client is required to select messages by count or time")
        scope: dict[str, Any] = {"user_id": user_id}
        if session_id:
            scope["session_id"] = session_id
        return scope


    def _owned_backend(self, *, provision: bool = False):
        storage = self._get_storage()
        if provision:
            return storage.get_backend(self.bot_id, provision_schema=True)
        return storage.get_backend(self.bot_id)

    def preview_recent_messages(self, count: int = 10) -> list[dict[str, Any]]:
        self._ensure_initialized()
        scope = self._forget_scope(None)
        if self.server_url:
            return self._call_server("messages_preview_recent", {"bot_id": self.bot_id, "count": count, **_wire(scope)})
        return self._owned_backend().preview_recent_messages(count=count, **scope)

    def preview_messages_since_minutes(self, minutes: int) -> list[dict[str, Any]]:
        self._ensure_initialized()
        scope = self._forget_scope(None)
        if self.server_url:
            return self._call_server(
                "messages_preview_since_minutes", {"bot_id": self.bot_id, "minutes": minutes, **_wire(scope)})
        return self._owned_backend().preview_messages_since_minutes(minutes=minutes, **scope)

    def preview_ignored_messages(self) -> list[dict[str, Any]]:
        self._ensure_initialized()
        if self.server_url:
            return self._call_server("messages_preview_ignored", {"bot_id": self.bot_id})
        storage = self._get_storage()
        backend = storage.get_backend(self.bot_id)
        return backend.preview_ignored_messages()

    def _forget(self, session_id: str | None, **selection: int) -> dict[str, Any]:
        """Ignore the caller's selection in one storage transaction."""
        self._ensure_initialized()
        scope = self._forget_scope(session_id)
        if self.server_url:
            return self._call_server("messages_forget", {"bot_id": self.bot_id, **selection, **_wire(scope)})
        return self._owned_backend(provision=True).forget_owned_messages(**selection, **scope)

    def forget_recent_messages(self, count: int, *, session_id: str | None = None) -> dict[str, Any]:
        return self._forget(session_id, count=int(count))

    def forget_messages_since_minutes(self, minutes: int, *, session_id: str | None = None) -> dict[str, Any]:
        return self._forget(session_id, minutes=int(minutes))

    def ignore_recent_messages(self, count: int) -> int:
        self._ensure_initialized()
        scope = self._forget_scope(None)
        if self.server_url:
            return int(self._call_server("messages_ignore_recent", {"bot_id": self.bot_id, "count": count, **_wire(scope)}))
        return int(self._owned_backend(provision=True).ignore_recent_messages(count=count, **scope))

    def ignore_messages_since_minutes(self, minutes: int) -> int:
        self._ensure_initialized()
        scope = self._forget_scope(None)
        if self.server_url:
            return int(self._call_server(
                "messages_ignore_since_minutes", {"bot_id": self.bot_id, "minutes": minutes, **_wire(scope)}))
        return int(self._owned_backend(provision=True).ignore_messages_since_minutes(minutes=minutes, **scope))

    def get_message_by_id(self, message_id: str) -> dict | None:
        """Get a specific message by ID (supports prefix match)."""
        self._ensure_initialized()
        if self.server_url:
            result = self._call_server("messages_get_by_id", {"bot_id": self.bot_id, "message_id": message_id})
            return result if result else None
        storage = self._get_storage()
        backend = storage.get_backend(self.bot_id)
        return backend.get_message_by_id(message_id)

    def ignore_message_by_id(self, message_id: str, *, user_id: str | None = None) -> bool:
        """Move a specific message to the forgotten table by ID."""
        user_id = self._history_user(user_id)
        self._ensure_initialized()
        if self.server_url:
            return bool(self._call_server("messages_ignore_by_id", {
                "bot_id": self.bot_id, "message_id": message_id, **_owner_arg(user_id)}))
        storage = self._get_storage()
        backend = storage.get_backend(self.bot_id, provision_schema=True)
        return bool(backend.ignore_message_by_id(message_id, user_id=user_id))

    def truncate_message_to_heard(self, message_id: str, char_offset: int, *, user_id: str | None = None) -> str | None:
        """TASK-2992: cut a stored reply to the part the user heard; None if no such message."""
        user_id = self._history_user(user_id)
        self._ensure_initialized()
        if self.server_url:
            result = self._call_server("messages_truncate_to_heard", {
                "bot_id": self.bot_id, "message_id": message_id, "char_offset": char_offset, **_owner_arg(user_id)})
            return result if isinstance(result, str) else None
        storage = self._get_storage()
        backend = storage.get_backend(self.bot_id, provision_schema=True)
        return backend.truncate_message_to_heard(message_id, char_offset, user_id=user_id)

    def restore_ignored_messages(self, *, user_id: str | None = None) -> int:
        user_id = self._history_user(user_id)
        self._ensure_initialized()
        if self.server_url:
            return int(self._call_server("messages_restore_ignored", {
                "bot_id": self.bot_id, **_owner_arg(user_id)}))
        storage = self._get_storage()
        backend = storage.get_backend(self.bot_id, provision_schema=True)
        return int(backend.restore_ignored_messages(user_id=user_id))
