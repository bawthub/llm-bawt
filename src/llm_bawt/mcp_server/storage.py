"""Storage wrapper for llm-bawt MCP server.

Thin async wrapper around the existing PostgreSQLMemoryBackend that:
1. Provides async-compatible interface for FastMCP tools
2. Handles connection lifecycle
3. Exposes simplified CRUD operations

The actual implementation delegates to the battle-tested postgresql.py backend.
"""

from __future__ import annotations

import asyncio
import logging
import threading
import time
from dataclasses import dataclass
from typing import Any, TYPE_CHECKING

from llm_bawt.memory.postgresql import PostgreSQLMemoryBackend
from llm_bawt.memory.ownership import MemoryAuthority
from llm_bawt.memory.read_scope import history_owner_clause, not_private_sql
from llm_bawt.memory.short_term_message_reads import newest_summaries_sql
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.utils.config import Config
from llm_bawt.utils.db import get_shared_engine
from llm_bawt.utils.off_loop import off_loop

from .storage_admin import StorageAdminMixin
from .storage_search import StorageSearchMixin
from .storage_sessions import StorageSessionsMixin

if TYPE_CHECKING:
    from llm_bawt.memory.postgresql import PostgreSQLShortTermManager

logger = logging.getLogger(__name__)


@dataclass
class Message:
    """A conversation message."""
    id: str
    role: str
    content: str
    timestamp: float
    session_id: str | None = None
    author: AuthorReference | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "content": self.content,
            "timestamp": self.timestamp,
            "session_id": self.session_id,
            "author": self.author.to_dict() if self.author else None,
        }


def _bubble_clauses(
    bot_id: str, user_id: str | None, roles: tuple[str, ...] | None = None,
) -> tuple[list[str], dict[str, Any]]:
    """WHERE parts for one bot's real bubbles, for one user when given (TASK-1774)."""
    params: dict[str, Any] = {}
    clauses = ["role <> 'summary'"]
    if roles is not None:
        clauses.append("role = ANY(:roles)")
        params["roles"] = list(roles)
    clauses.append(history_owner_clause(params, bot_id=bot_id, user_id=user_id)
                   if user_id is not None else not_private_sql())
    return clauses, params


def _newest_sql(params: dict[str, Any], limit: int | None) -> str:
    """Newest first, so the database stops at ``limit``; callers reverse the rows."""
    if limit is None or limit < 0:
        return "ORDER BY timestamp DESC"
    params["limit"] = limit
    return "ORDER BY timestamp DESC LIMIT :limit"


class MemoryStorage(StorageAdminMixin, StorageSearchMixin, StorageSessionsMixin):
    """Async-friendly wrapper around PostgreSQLMemoryBackend.
    
    Provides the storage layer for MCP memory tools.
    Each bot_id gets isolated tables automatically.
    """

    def __init__(self, config: Config | None = None):
        self.config = config or Config()
        self.engine = get_shared_engine(self.config)
        self._backends: dict[str, PostgreSQLMemoryBackend] = {}
        self._short_term_managers: dict[str, "PostgreSQLShortTermManager"] = {}
        self._cache_lock = threading.Lock()

    def _require_engine(self):
        if self.engine is None:
            raise RuntimeError("MemoryStorage requires Postgres credentials")
        return self.engine

    def _get_backend(
        self,
        bot_id: str,
        *,
        provision_schema: bool = False,
    ) -> PostgreSQLMemoryBackend:
        """Get a backend, provisioning schema only for an explicit mutation."""
        cached = self._backends.get(bot_id)
        if cached is not None:
            if provision_schema:
                cached.ensure_schema()
            return cached
        with self._cache_lock:
            cached = self._backends.get(bot_id)
            if cached is not None:
                if provision_schema:
                    cached.ensure_schema()
                return cached
            self._backends[bot_id] = PostgreSQLMemoryBackend(
                config=self.config,
                bot_id=bot_id,
                provision_schema=provision_schema,
            )
            return self._backends[bot_id]

    def get_backend(
        self,
        bot_id: str,
        *,
        provision_schema: bool = False,
    ) -> PostgreSQLMemoryBackend:
        """Public access to get or create a backend for the given bot.
        
        Used by MemoryClient for raw backend access.
        """
        return self._get_backend(bot_id, provision_schema=provision_schema)

    def hydrate_message_authors(
        self,
        messages: list[dict[str, Any]],
        *,
        bot_id: str,
    ) -> list[dict[str, Any]]:
        """Attach canonical, deterministic-legacy, or unknown author envelopes."""
        from llm_bawt.message_authorship import LegacyAuthorResolver

        engine = self._require_engine()
        authors = LegacyAuthorResolver(engine).resolve(messages, bot_id=bot_id)
        references = [authors[str(message.get("id") or "")] for message in messages]
        from llm_bawt.entity_presentation import EntityPresentationResolver

        presentation = EntityPresentationResolver(engine).resolve_many_safe(
            references
        )
        return [
            {
                **message,
                "author": presentation[(author.entity_type, author.entity_id)],
            }
            for message, author in zip(messages, references, strict=True)
        ]

    def get_short_term_manager(
        self,
        bot_id: str,
        *,
        provision_schema: bool = False,
    ) -> "PostgreSQLShortTermManager":
        """Get a short-term memory manager for conversation history.
        
        The short-term manager handles session messages for HistoryManager.
        """
        cached = self._short_term_managers.get(bot_id)
        if cached is not None:
            if provision_schema:
                cached.ensure_schema()
            return cached
        with self._cache_lock:
            cached = self._short_term_managers.get(bot_id)
            if cached is not None:
                if provision_schema:
                    cached.ensure_schema()
                return cached
            from llm_bawt.memory.postgresql import PostgreSQLShortTermManager
            self._short_term_managers[bot_id] = PostgreSQLShortTermManager(
                config=self.config,
                bot_id=bot_id,
                provision_schema=provision_schema,
            )
            return self._short_term_managers[bot_id]

    # =========================================================================
    # Message Operations
    # =========================================================================

    @off_loop
    def get_recent_messages(
        self,
        bot_id: str = "default",
        max_messages: int = 20,
        max_age_seconds: int = 3600,
        *, authority: MemoryAuthority | None = None,
    ) -> list[Message]:
        """Get recent conversation messages."""
        backend = self._get_backend(bot_id)
        ownership = authority.scope(bot_id) if authority is not None else None
        
        # Get recent messages
        cutoff = time.time() - max_age_seconds
        
        try:
            from sqlalchemy import text
            with backend.engine.connect() as conn:
                sql = text(f"""
                    SELECT id, role, content, timestamp, session_id
                    FROM {backend._messages_table_name}
                    WHERE timestamp >= :cutoff
                    AND {ownership.message_read_predicate if ownership else not_private_sql()}
                    ORDER BY timestamp DESC
                    LIMIT :limit
                """)
                rows = conn.execute(sql, {"cutoff": cutoff, "limit": max_messages,
                                          **(ownership.params if ownership else {})}).fetchall()
                
                # Reverse to chronological order
                return [
                    Message(
                        id=row.id,
                        role=row.role,
                        content=row.content,
                        timestamp=row.timestamp,
                        session_id=row.session_id,
                    )
                    for row in reversed(rows)
                ]
        except Exception as e:
            logger.error(f"Failed to get recent messages: {e}")
            return []

    # =========================================================================
    # History / Short-term Message Operations (DB-backed, exposed via MCP tools)
    # =========================================================================

    async def get_messages(
        self,
        bot_id: str = "default",
        since_seconds: int | None = None,
        limit: int | None = None,
        raw: bool = False,
        session_id: str | None = None,
        summaries_only: bool = False,
        exclude_summarized: bool = False,
        user_id: str | None = None,
        roles: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Get messages for building a context window.

        Default path (``raw=False``) uses the short-term manager's
        summary-aware retrieval, so older session summaries stand in for raw
        history that has aged out of the recent window. This is the chatbot
        short-term/long-term memory model — DO NOT change its behaviour.

        When ``raw=True`` the summary-aware path is bypassed and the messages
        table is queried directly: every real bubble is returned regardless of
        its ``summarized`` flag, and ``role='summary'`` husks are excluded.
        ``roles`` keeps only those roles. Callers like self_tail want the actual transcript the user
        sees in the app, not a summary of a summary.

        TASK-284: when ``session_id`` is given, the read is scoped to that one
        durable thread's transcript via the direct-table (raw) path — this is
        the primitive the thread API and session-scoped context assembly build
        on. It implies ``raw`` semantics (a specific thread's real bubbles), so
        the summary-aware window path is bypassed. When ``session_id`` is None,
        behaviour is exactly as before.

        TASK-284 step 12: ``summaries_only`` returns ONLY the ``role='summary''``
        continuity husks (across all of the bot's sessions), newest-last. The
        session-scoped v2 read composes this with the active thread's raw bubbles
        (``session_id=...``) to reproduce the legacy summary-aware view for a
        single selected thread. Cheap: it never pulls cross-session raw rows.

        TASK-1774: ``user_id`` limits every mode to that user's sessions. A
        bot's partition holds all of its users' conversations, so context
        assembly for a request must pass it; ``None`` keeps the bot-wide read.
        """
        if summaries_only:
            return await asyncio.to_thread(
                self._get_summary_husks,
                bot_id,
                limit=limit,
                user_id=user_id,
                session_id=session_id,
            )
        if session_id is not None:
            return await asyncio.to_thread(
                self._get_messages_raw,
                bot_id,
                since_seconds=since_seconds,
                limit=limit,
                session_id=session_id,
                exclude_summarized=exclude_summarized,
                user_id=user_id,
            )
        if raw:
            return await asyncio.to_thread(
                self._get_messages_raw,
                bot_id,
                since_seconds=since_seconds,
                limit=limit,
                user_id=user_id,
                roles=roles,
            )

        manager = self.get_short_term_manager(bot_id)

        try:
            def load_and_hydrate() -> list[dict[str, Any]]:
                messages = manager.get_messages(since_minutes=since_seconds, user_id=user_id)
                if limit is not None and limit >= 0:
                    # [-0:] is the whole list; zero means none.
                    messages = messages[-limit:] if limit else []

                rows = [
                    {
                        "id": msg.db_id,
                        "role": msg.role,
                        "content": msg.content,
                        "timestamp": msg.timestamp,
                        **({"summary_start": getattr(msg, "summary_start", None)} if msg.role == "summary" else {}),
                        # Preserve durable thread and canonical author columns.
                        "session_id": getattr(msg, "session_id", None),
                        "author_entity_type": getattr(msg, "author_entity_type", None),
                        "author_entity_id": getattr(msg, "author_entity_id", None),
                    }
                    for msg in messages
                ]
                return self.hydrate_message_authors(rows, bot_id=bot_id)

            return await asyncio.to_thread(load_and_hydrate)
        except Exception as e:
            logger.error("Failed to get messages: %s", e)
            return []

    @off_loop
    def count_messages(self, bot_id: str, *, user_id: str, roles: tuple[str, ...]) -> int:
        """How many real bubbles a ``raw`` read of ``roles`` could return."""
        from sqlalchemy import text

        backend = self._get_backend(bot_id)
        clauses, params = _bubble_clauses(bot_id, user_id, roles)
        with backend.engine.connect() as conn:
            return conn.execute(text(
                f"SELECT count(*) FROM {backend._messages_table_name} WHERE {' AND '.join(clauses)}"
            ), params).scalar_one()

    def _get_messages_raw(
        self,
        bot_id: str = "default",
        since_seconds: int | None = None,
        limit: int | None = None,
        session_id: str | None = None,
        exclude_summarized: bool = False,
        user_id: str | None = None,
        roles: tuple[str, ...] | None = None,
    ) -> list[dict[str, Any]]:
        """Direct-table read of real message bubbles.

        Bypasses the summary-aware manager entirely. Returns every row whose
        role is NOT ``summary`` (so session summaries are excluded)
        and — by default — ignores the ``summarized`` flag (so bubbles already
        rolled into a summary are still returned; self_tail want the
        literal transcript). Ordered oldest-first; ``limit`` keeps the most
        recent N.

        TASK-284: when ``session_id`` is given, restrict to that one durable
        thread's rows. ``exclude_summarized`` (step 12) additionally drops rows
        whose content is already captured in a ``role='summary'`` husk — the
        session-scoped context read sets it so summarized bubbles are NEVER
        double-loaded alongside their summary (the raw/summary partition stays
        disjoint, exactly as the legacy summary-aware path).
        """
        from sqlalchemy import text

        backend = self._get_backend(bot_id)
        clauses, params = _bubble_clauses(bot_id, user_id, roles)
        if session_id is not None:
            clauses.append("session_id = :session_id")
            params["session_id"] = session_id
        if exclude_summarized:
            clauses.append("(summarized IS NULL OR summarized = FALSE)")
        if since_seconds is not None and since_seconds >= 0:
            params["cutoff"] = time.time() - since_seconds
            clauses.append("timestamp >= :cutoff")
        where = " AND ".join(clauses)
        sql = f"""
            SELECT id, role, content, timestamp, session_id,
                   author_entity_type, author_entity_id
            FROM {backend._messages_table_name}
            WHERE {where}
            {_newest_sql(params, limit)}
        """
        try:
            with backend.engine.connect() as conn:
                rows = conn.execute(text(sql), params).fetchall()[::-1]
            out = [
                {
                    "id": r.id,
                    "role": r.role,
                    "content": r.content,
                    "timestamp": r.timestamp,
                    "session_id": r.session_id,
                    "author_entity_type": r.author_entity_type,
                    "author_entity_id": r.author_entity_id,
                }
                for r in rows
            ]
            return self.hydrate_message_authors(out, bot_id=bot_id)
        except Exception as e:
            logger.error("Failed to get raw messages: %s", e)
            return []

    def _get_summary_husks(
        self,
        bot_id: str = "default",
        limit: int | None = None,
        user_id: str | None = None,
        session_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Direct-table read of the ``role='summary'`` continuity husks only.

        TASK-284 step 12: the session-scoped v2 read composes the active thread's
        raw bubbles with these rolling summaries so a `/new`'d thread still shows
        the gist of prior threads. Ordered oldest-first; ``limit`` keeps the most
        recent N (the assembler's ``summary_count`` still bounds what's injected)
        and every one of ``session_id``'s own.
        """
        from sqlalchemy import text

        backend = self._get_backend(bot_id)
        clauses = ["role = 'summary'"]
        params: dict[str, Any] = {}
        if user_id is not None:  # TASK-1774: only this user's summaries
            clauses.append(history_owner_clause(params, bot_id=bot_id, user_id=user_id))
        else:
            clauses.append(not_private_sql())
        where = newest_summaries_sql(
            backend._messages_table_name, " AND ".join(clauses), params,
            limit=limit, thread_id=session_id,
        )
        sql = f"""
            SELECT id, role, content, timestamp, session_id,
                   summary_metadata->'session_start' AS summary_start,
                   author_entity_type, author_entity_id
            FROM {backend._messages_table_name}
            WHERE {where}
            ORDER BY timestamp ASC
        """
        try:
            with backend.engine.connect() as conn:
                rows = conn.execute(text(sql), params).fetchall()
            out = [
                {
                    "summary_start": getattr(r, "summary_start", None),
                    "id": r.id,
                    "role": r.role,
                    "content": r.content,
                    "timestamp": r.timestamp,
                    "session_id": r.session_id,
                    "author_entity_type": r.author_entity_type,
                    "author_entity_id": r.author_entity_id,
                }
                for r in rows
            ]
            return self.hydrate_message_authors(out, bot_id=bot_id)
        except Exception as e:
            logger.error("Failed to get summary husks: %s", e)
            return []

    @off_loop
    def clear_messages(self, bot_id: str = "default", user_id: str | None = None) -> int:
        """Delete one user's conversation rows."""
        if not isinstance(user_id, str) or not user_id.strip():
            raise ValueError("History mutation requires user_id")
        manager = self.get_short_term_manager(bot_id, provision_schema=True)
        return manager.clear_messages(user_id=user_id)

    @off_loop
    def clear_all_messages(self, bot_id: str = "default") -> int:
        """Internal operator clear-all; not an ordinary caller-facing tool."""
        backend = self._get_backend(bot_id, provision_schema=True)
        from sqlalchemy import text

        try:
            with backend.engine.connect() as conn:
                res = conn.execute(text(f"DELETE FROM {backend._messages_table_name}"))
                conn.commit()
                return int(getattr(res, "rowcount", 0) or 0)
        except Exception as e:
            logger.error("Failed to clear messages: %s", e)
            raise


# Singleton instance
_storage: MemoryStorage | None = None
_storage_lock = threading.Lock()


def get_storage() -> MemoryStorage:
    """Get the singleton storage instance."""
    global _storage
    cached = _storage
    if cached is not None:
        return cached
    with _storage_lock:
        if _storage is None:
            _storage = MemoryStorage()
        return _storage
