"""Server-mode short-term (history) manager adapter for the memory client (TASK-1222).

``client.py`` re-exports ``_MCPShortTermManager``; import it from there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from llm_bawt.mcp_server.client import MemoryClient


class _MCPShortTermManager:
    """Adapter matching PostgreSQLShortTermManager but routed via MCP tools."""

    def __init__(self, memory_client: MemoryClient):
        self._memory_client = memory_client
        # TASK-3189: the thread the last add_message wrote to (server-resolved).
        self.last_write_session_id: str | None = None

    @property
    def bot_id(self) -> str:
        return self._memory_client._service_principal.bot_id

    @property
    def user_id(self) -> str | None:
        return self._memory_client._service_principal.user_id

    def add_message(
        self,
        role: str,
        content: str,
        timestamp: float | None = None,
        message_id: str | None = None,
        attachments: list[dict] | None = None,
        reasoning: str | None = None,
        session_id: str | None = None,
        author=None,
    ) -> str:
        # ``reasoning`` (TASK-301) is forwarded through the MCP write chain so
        # server-mode deployments persist it too (display-only on the row).
        # ``session_id`` (TASK-251): explicit thread override — None keeps the
        # server-side active-thread resolution (the primary mode).
        # TASK-1807: a system author is app-owned and travels as the trusted
        # object, never as the caller-facing (user|bot) author strings.
        system = author is not None and author.entity_type == "system"
        msg = self._memory_client.add_message(
            role=role,
            content=content,
            timestamp=timestamp,
            message_id=message_id,
            attachments=attachments,
            reasoning=reasoning,
            session_id=session_id,
            author_entity_type=(author.entity_type if author and not system else None),
            author_entity_id=(author.entity_id if author and not system else None),
            **({"trusted_author": author} if system else {}),
        )
        self.last_write_session_id = getattr(msg, "session_id", None) or session_id
        # TASK-2064: the app's chat writes land here; the MCP server process
        # cannot generate titles, so schedule from this side. Cosmetic: never
        # raises or slows the write.
        if role == "user" and msg.id:
            try:
                from ..sessions.generated_title import schedule_session_title

                schedule_session_title(
                    None, session_id=getattr(msg, "session_id", None) or session_id,
                    bot_id=self.bot_id, user_id=self.user_id,
                    message_id=msg.id, content=content,
                )
            except Exception as e:
                import logging
                logging.getLogger(__name__).warning(
                    "session title hook failed (%s)", type(e).__name__)
        return msg.id

    def get_messages(
        self,
        since_minutes: int | None = None,
        *,
        user_id: str | None = None,
    ) -> list:
        # NOTE: despite name, since_minutes is seconds for backward compatibility.
        # ``user_id`` (TASK-1774): only that user's sessions.
        rows = self._memory_client.get_messages(
            since_seconds=since_minutes, user_id=user_id,
        )
        return self._to_messages(rows)

    def get_context_window(
        self, *, token_budget: int, summary_limit: int, user_id: str | None = None,
    ) -> list:
        """Budget-bounded newest slice of ``get_messages`` (TASK-2395)."""
        rows = self._memory_client.get_messages(
            user_id=user_id, context_budget_tokens=token_budget,
            context_summary_limit=summary_limit,
        )
        return self._to_messages(rows)

    @staticmethod
    def _to_messages(rows) -> list:
        from llm_bawt.models.message import Message

        return [
            Message(
                role=r.get("role", ""),
                content=r.get("content", ""),
                timestamp=r.get("timestamp", 0.0),
                db_id=r.get("id"),
                session_id=r.get("session_id"),  # TASK-284: preserve thread id
                author_entity_type=(r.get("author") or {}).get("entity_type"),
                summary_start=r.get("summary_start"),
                author_entity_id=(r.get("author") or {}).get("entity_id"),
            )
            for r in rows
        ]

    def load_session_scoped(
        self,
        since_minutes: int | None = None,
        session_id: str | None = None,
        *,
        user_id: str | None = None,
        summary_limit: int | None = None,
    ) -> list | None:
        """Session-scoped history read (TASK-284 step 12 / TASK-251).

        Loads ONE durable thread's raw bubbles composed with the bot's rolling
        summary husks (continuity) — the same content shape the legacy
        summary-aware path produced, but with raw scoped to a single thread.

        ``session_id`` (TASK-251): the EXPLICITLY selected thread — this is the
        only caller-facing mode now; a request carrying session_id views or
        continues that thread. When None, falls back to the active thread
        (legacy step-12 behaviour; no longer used as a default context source
        anywhere — sessions are metadata, not a context filter).

        Returns a chronologically-ordered ``list[Message]``, or ``None`` when
        no thread can be resolved (the caller falls back to the continuous
        load — never a silent empty context).

        ``user_id`` (TASK-1774) limits the thread and the summaries to that
        user's sessions; another user's session id yields no raw rows.
        ``summary_limit`` reads only the newest N summaries and this thread's
        own; ``None`` reads all.
        """
        from llm_bawt.models.message import Message

        if not session_id:
            active = self._memory_client.get_active_session()
            if not active or not active.get("id"):
                return None
            session_id = active["id"]

        raw_rows = self._memory_client.get_messages(
            session_id=session_id, since_seconds=since_minutes,
            exclude_summarized=True, user_id=user_id,
        )
        summary_rows = self._memory_client.get_messages(
            summaries_only=True, user_id=user_id, limit=summary_limit,
            session_id=session_id,
        )

        merged = [
            Message(
                role=r.get("role", ""),
                content=r.get("content", ""),
                timestamp=r.get("timestamp", 0.0) or 0.0,
                db_id=r.get("id"),
                session_id=r.get("session_id"),
                author_entity_type=(r.get("author") or {}).get("entity_type"),
                summary_start=r.get("summary_start"),
                author_entity_id=(r.get("author") or {}).get("entity_id"),
            )
            for r in (list(raw_rows) + list(summary_rows))
        ]
        merged.sort(key=lambda m: m.timestamp or 0.0)
        return merged

    def load_fork_scoped(
        self, *, session_id: str, parent_session_id: str, at_message_id: str,
        user_id: str | None = None,
    ) -> list | None:
        """A forked thread's pool (TASK-259): see ``memory.fork_history``."""
        from llm_bawt.memory.fork_history import compose_fork_chain, forked_from_of
        from llm_bawt.models.message import Message

        if not (session_id and parent_session_id and at_message_id):
            return None

        def _msgs(rows) -> list:
            return [
                Message(
                    role=r.get("role", ""), content=r.get("content", ""),
                    timestamp=r.get("timestamp", 0.0) or 0.0, db_id=r.get("id"),
                    session_id=r.get("session_id"),
                    author_entity_type=(r.get("author") or {}).get("entity_type"),
                    summary_start=r.get("summary_start"),
                    author_entity_id=(r.get("author") or {}).get("entity_id"),
                )
                for r in rows
            ]

        get = self._memory_client.get_messages

        def _thread(sid: str) -> list:
            return _msgs(get(session_id=sid, user_id=user_id))

        def _fork_of(sid: str) -> dict | None:
            return forked_from_of(self._memory_client.get_session(sid))

        return compose_fork_chain(
            _thread(session_id), _msgs(get(summaries_only=True, user_id=user_id)),
            session_id=session_id,
            fork_from={"session_id": parent_session_id, "at_message_id": at_message_id},
            read_rows=_thread, fork_of=_fork_of,
        )

    def get_session(self, session_id: str) -> dict | None:
        """Return one session row by id for per-thread SDK-key resolution."""
        return self._memory_client.get_session(session_id)

    def get_active_session(
        self, bot_id: str | None = None, user_id: str | None = None,
    ) -> dict | None:
        """Return this adapter's active thread.

        Optional arguments keep parity with the embedded manager; ownership is
        already bound into ``MemoryClient`` and mismatched overrides are not
        used by the app's request-local history manager.
        """
        return self._memory_client.get_active_session()

    def get_or_create_active_session(
        self, bot_id: str | None = None, user_id: str | None = None,
    ) -> str:
        """Return/create this adapter's active thread for SDK write-back."""
        return self._memory_client.get_or_create_active_session()

    def rotate_session(
        self, idempotency_key: str | None = None, *, working_memory_mode: str,
        accept_pointer: bool = False,
    ) -> str | None:
        """Rotate the active thread; accepted /new stamps the bot-wide pointer."""
        return self._memory_client.rotate_session(
            accept_pointer=accept_pointer, working_memory_mode=working_memory_mode,
            **({"idempotency_key": idempotency_key} if idempotency_key else {})
        )

    def clear(self, *, user_id: str | None = None) -> bool:
        owner = self.user_id if user_id is None else user_id
        if not owner:
            raise ValueError("History mutation requires user_id")
        deleted = self._memory_client.clear_messages(user_id=owner)
        return deleted >= 0

    def remove_last_message_if_partial(self, role: str, *, user_id: str | None = None) -> bool:
        return bool(self._memory_client.remove_last_message_if_partial(role=role, user_id=user_id))

    def get_messages_for_summary(self, summary_id: str) -> list:
        from llm_bawt.models.message import Message

        rows = self._memory_client.get_messages_for_summary(summary_id)
        return [
            Message(
                role=row.get("role", ""),
                content=row.get("content", ""),
                timestamp=row.get("timestamp", 0.0),
                db_id=row.get("id"),
                session_id=row.get("session_id"),  # TASK-284: preserve thread id
                author_entity_type=row.get("author_entity_type"),
                author_entity_id=row.get("author_entity_id"),
            )
            for row in rows
        ]

    def mark_messages_recalled(self, message_ids: list[str]) -> int:
        return int(self._memory_client.mark_messages_recalled(message_ids))
