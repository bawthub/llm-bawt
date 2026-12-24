"""Permanent-message operations for the PostgreSQL memory backend.

Extracted from :mod:`llm_bawt.memory.postgresql` so the engine/schema composition
root does not also own message retrieval, search, and forget/restore behavior.
"""

from __future__ import annotations

import logging
import time
from typing import Any

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from ..message_authorship import AuthorReference
from ..retrieval.fts_query import FtsQuery
from .ownership import not_private_sql
from .message_store import _NativeSelectedOwnerConstraint, NativeSelectedOwnerDenied

logger = logging.getLogger(__name__)


class PostgreSQLMessageMixin:
    """Raw conversation-message storage and retrieval behavior."""

    def add_message(
        self,
        message_id: str,
        role: str,
        content: str,
        timestamp: float,
        session_id: str | None = None,
        attachments: list[dict] | None = None,
        reasoning: str | None = None,
        author: AuthorReference | None = None,
        *,
        _native_selected_owner: _NativeSelectedOwnerConstraint | None = None,
    ) -> None:
        """Add a message through the extracted permanent-row store."""
        if _native_selected_owner is not None:
            if type(_native_selected_owner) is not _NativeSelectedOwnerConstraint:
                raise NativeSelectedOwnerDenied()
            _native_selected_owner.validate(session_id, self.bot_id)
        self._message_rows.upsert(
            message_id=message_id,
            role=role,
            content=content,
            timestamp=timestamp,
            session_id=session_id,
            attachments=attachments,
            reasoning=reasoning,
            author=author,
            **({"_native_selected_owner": _native_selected_owner}
               if _native_selected_owner is not None else {}),
        )

    def get_messages_by_ids(self, message_ids: list[str]) -> list[dict]:
        """Retrieve messages by their IDs (for context retrieval)."""
        if not message_ids:
            return []

        with Session(self.engine) as session:
            stmt = (
                select(self.messages_table)
                .where(self.messages_table.c.id.in_(message_ids))
                .order_by(self.messages_table.c.timestamp.asc())
            )
            rows = session.execute(stmt).fetchall()

            return [
                {
                    "id": row.id,
                    "role": row.role,
                    "content": row.content,
                    "timestamp": row.timestamp,
                    "session_id": row.session_id,
                    "author_entity_type": row.author_entity_type,
                    "author_entity_id": row.author_entity_id,
                }
                for row in rows
            ]

    def get_attachments_for_message_ids(self, message_ids: list[str]) -> dict[str, list[dict]]:
        """Return ``{message_id: attachments_list}`` for the given ids.

        TASK-226 — the canonical ``get_messages`` path drops the
        ``attachments`` JSONB column because the wider LLM-prep code
        path doesn't want it. ``/v1/history`` does, so it fetches the
        column directly via this focused query. Always returns an entry
        per requested id (missing rows or NULL attachments map to
        ``[]``) so callers can iterate without defensive checks.
        """
        if not message_ids:
            return {}

        sql = text(
            f"SELECT id, attachments FROM {self._messages_table_name} "
            "WHERE id = ANY(:ids)"
        )
        result: dict[str, list[dict]] = {mid: [] for mid in message_ids}
        with self.engine.connect() as conn:
            rows = conn.execute(sql, {"ids": list(message_ids)}).mappings().all()
            for row in rows:
                refs = row.get("attachments") or []
                if not isinstance(refs, list):
                    # Defensive: a corrupt JSONB cell shouldn't take the
                    # whole page down — log via debug and treat as empty.
                    logger.debug(
                        "Unexpected attachments shape for msg %s: %r",
                        row.get("id"),
                        type(refs).__name__,
                    )
                    refs = []
                result[row["id"]] = list(refs)
        return result

    def get_reasoning_for_message_ids(self, message_ids: list[str]) -> dict[str, str | None]:
        """Return ``{message_id: reasoning}`` for the given ids (TASK-301).

        Like ``get_attachments_for_message_ids``, this is a focused read of a
        column the canonical ``get_messages`` path deliberately drops (reasoning
        must never re-enter LLM context). ``/v1/history`` calls it to rehydrate
        the collapsed "Thought process" lane on reload. Missing rows / NULL map
        to ``None`` so callers can index unconditionally.
        """
        if not message_ids:
            return {}

        sql = text(
            f"SELECT id, reasoning FROM {self._messages_table_name} "
            "WHERE id = ANY(:ids)"
        )
        result: dict[str, str | None] = {mid: None for mid in message_ids}
        with self.engine.connect() as conn:
            rows = conn.execute(sql, {"ids": list(message_ids)}).mappings().all()
            for row in rows:
                result[row["id"]] = row.get("reasoning")
        return result

    def set_interrupt_anchor(
        self,
        message_id: str,
        source_message_id: str,
        content_offset: int | None,
    ) -> bool:
        """Persist the steer source and its text offset, when known."""
        if not message_id or not source_message_id or (content_offset is not None and content_offset < 0):
            return False

        with self.engine.begin() as conn:
            result = conn.execute(
                text(
                    f"UPDATE {self._messages_table_name} "
                    "SET interrupt_source_message_id=:source_message_id, "
                    "interrupt_content_offset=COALESCE(:content_offset, interrupt_content_offset) "
                    "WHERE id=:message_id"
                ),
                {
                    "message_id": message_id,
                    "source_message_id": source_message_id,
                    "content_offset": content_offset,
                },
            )
        return bool(result.rowcount)

    def get_interrupt_anchors_for_message_ids(
        self,
        message_ids: list[str],
    ) -> dict[str, tuple[str, int | None] | None]:
        """Return steer sources and optional text offsets for a history page."""
        if not message_ids:
            return {}

        result: dict[str, tuple[str, int | None] | None] = {mid: None for mid in message_ids}
        with self.engine.connect() as conn:
            rows = conn.execute(
                text(
                    f"SELECT id, interrupt_source_message_id, interrupt_content_offset "
                    f"FROM {self._messages_table_name} WHERE id = ANY(:ids)"
                ),
                {"ids": list(message_ids)},
            ).mappings().all()
        for row in rows:
            source_id = row.get("interrupt_source_message_id")
            offset = row.get("interrupt_content_offset")
            if source_id:
                result[str(row["id"])] = (str(source_id), offset if isinstance(offset, int) and offset >= 0 else None)
        return result

    def add(self, message_id: str, role: str, content: str, timestamp: float) -> None:
        """Add a message to storage (implements MemoryBackend interface).
        
        For backwards compatibility, this adds to the messages table.
        """
        self.add_message(message_id, role, content, timestamp)

    def search_messages_by_text(
        self,
        query: str,
        n_results: int = 5,
        exclude_recent_seconds: float = 5.0,
        role_filter: str | None = "user",
        since: float | None = None,
        until: float | None = None,
        *, authority=None,
    ) -> list[dict]:
        """Search raw messages using PostgreSQL full-text search.

        Uses OR logic so any matching word, identifier or quoted phrase
        returns results (:class:`llm_bawt.retrieval.FtsQuery`).

        Args:
            query: Search query
            n_results: Max number of results
            exclude_recent_seconds: Exclude messages from the last N seconds to avoid
                                   finding the query message itself
            role_filter: Only include messages with this role (default: "user" to avoid
                        retrieving assistant hallucinations as facts). Set to None to
                        include all roles.
            since: Unix timestamp - only include messages after this time.
            until: Unix timestamp - only include messages before this time.
        """
        if not query or query.isspace():
            return []

        fts = FtsQuery.parse(query)
        if fts is None:
            return []
        tsquery = fts.tsquery_sql()

        cutoff_time = time.time() - exclude_recent_seconds
        ownership = authority.scope(self.bot_id) if authority is not None else None

        with self.engine.connect() as conn:
            try:
                # Build filter clauses
                role_clause = "AND role = :role" if role_filter else ""
                since_clause = "AND timestamp >= :since" if since is not None else ""
                until_clause = "AND timestamp <= :until" if until is not None else ""

                sql = text(f"""
                    SELECT id, role, content, timestamp,
                           ts_rank(content_tsv, {tsquery}) AS rank
                    FROM {self._messages_table_name}
                    WHERE content_tsv @@ {tsquery}
                    AND timestamp < :cutoff
                    AND {ownership.message_read_predicate if ownership else not_private_sql()}
                    {role_clause}
                    {since_clause}
                    {until_clause}
                    ORDER BY rank DESC, timestamp DESC
                    LIMIT :limit
                """)

                params: dict[str, Any] = {
                    **fts.params,
                    **(ownership.params if ownership else {}),
                    "limit": n_results,
                    "cutoff": cutoff_time,
                }
                if role_filter:
                    params["role"] = role_filter
                if since is not None:
                    params["since"] = since
                if until is not None:
                    params["until"] = until

                rows = conn.execute(sql, params).fetchall()

                return [
                    {
                        "id": row.id,
                        "content": row.content,
                        "role": row.role,
                        "timestamp": row.timestamp,
                        "relevance": row.rank,
                    }
                    for row in rows
                ]

            except Exception as e:
                logger.error(f"Failed to search messages: {e}")
                return []

    def _owned_selection(
        self,
        *,
        user_id: str,
        session_id: str | None,
        count: int | None,
        minutes: int | None,
    ) -> tuple[str, dict[str, Any]]:
        """Select the caller's newest messages (TASK-2279).

        A bot partition holds every user's threads, so count/time selection is
        bound to the caller's sessions, and to one thread when given. Returns a
        sub-select of IDs plus its bind parameters.
        """
        if not user_id or not str(user_id).strip():
            raise ValueError("user_id is required to forget messages")
        if (count is None) == (minutes is None):
            raise ValueError("pass exactly one of count or minutes")
        from .short_term_message_reads import history_owner_clause

        params: dict[str, Any] = {}
        where = [history_owner_clause(params, bot_id=self.bot_id, user_id=user_id)]
        if session_id:
            where.append("session_id = :scope_session")
            params["scope_session"] = session_id
        if minutes is not None:
            where.append("timestamp >= :cutoff")
            params["cutoff"] = time.time() - (int(minutes) * 60)
            limit = ""
        else:
            limit = " LIMIT :count"
            params["count"] = int(count)
        return (
            f"SELECT id FROM {self._messages_table_name} WHERE {' AND '.join(where)}"
            f" ORDER BY timestamp DESC, id DESC{limit}",
            params,
        )

    def ignore_recent_messages(
        self, count: int, *, user_id: str, session_id: str | None = None,
    ) -> int:
        """Move the caller's last N messages to the forgotten table."""
        selected, params = self._owned_selection(
            user_id=user_id, session_id=session_id, count=count, minutes=None)
        return self._forget_where(f"id IN ({selected})", params)

    def ignore_messages_since_minutes(
        self, minutes: int, *, user_id: str, session_id: str | None = None,
    ) -> int:
        """Move the caller's messages from the last N minutes to forgotten storage."""
        selected, params = self._owned_selection(
            user_id=user_id, session_id=session_id, count=None, minutes=minutes)
        return self._forget_where(f"id IN ({selected})", params)

    def forget_owned_messages(
        self,
        *,
        user_id: str,
        session_id: str | None = None,
        count: int | None = None,
        minutes: int | None = None,
    ) -> dict[str, Any]:
        """Forget the caller's messages.

        One transaction selects one stable ID set and moves exactly those rows.
        """
        from .message_store import MESSAGE_STATE_COLUMNS

        selected, params = self._owned_selection(
            user_id=user_id, session_id=session_id, count=count, minutes=minutes)
        cols = ", ".join(MESSAGE_STATE_COLUMNS)
        refresh = ", ".join(
            f"{c} = EXCLUDED.{c}" for c in (*MESSAGE_STATE_COLUMNS[1:], "forgotten_at")
        )
        with self.engine.begin() as conn:
            ids = [r.id for r in conn.execute(text(f"{selected} FOR UPDATE"), params)]
            if not ids:
                return {"message_ids": [], "messages_ignored": 0}
            moved = conn.execute(text(f"""
                WITH moved AS (
                    DELETE FROM {self._messages_table_name}
                    WHERE id = ANY(:ids)
                    RETURNING {cols}
                )
                INSERT INTO {self._forgotten_table_name} ({cols}, forgotten_at)
                SELECT {cols}, CURRENT_TIMESTAMP FROM moved
                ON CONFLICT (bot_id, id) DO UPDATE SET {refresh}
                RETURNING id
            """), {"ids": ids}).fetchall()
            moved_ids = sorted(r.id for r in moved)
        logger.debug("Forgot %d messages", len(moved_ids))
        return {"message_ids": moved_ids, "messages_ignored": len(moved_ids)}

    def _forget_where(self, where_sql: str, params: dict[str, Any]) -> int:
        """Move matching canonical messages, with all durable state, to forgotten storage.

        One statement deletes and copies, so a failure leaves both tables as
        they were. Re-forgetting an id refreshes its forgotten copy instead of
        discarding the canonical row.
        """
        from .message_store import MESSAGE_STATE_COLUMNS

        cols = ", ".join(MESSAGE_STATE_COLUMNS)
        refresh = ", ".join(
            f"{c} = EXCLUDED.{c}" for c in (*MESSAGE_STATE_COLUMNS[1:], "forgotten_at")
        )
        sql = text(f"""
            WITH moved AS (
                DELETE FROM {self._messages_table_name}
                WHERE {where_sql}
                RETURNING {cols}
            )
            INSERT INTO {self._forgotten_table_name} ({cols}, forgotten_at)
            SELECT {cols}, CURRENT_TIMESTAMP FROM moved
            ON CONFLICT (bot_id, id) DO UPDATE SET {refresh}
            RETURNING id
        """)
        with self.engine.begin() as conn:
            return len(conn.execute(sql, params).fetchall())

    def get_message_by_id(
        self,
        message_id: str,
        before: int = 0,
        after: int = 0,
    ) -> dict | None:
        """Get a specific message by its ID, optionally with surrounding context.

        Supports both full UUID and prefix matching (first 8 chars).

        Args:
            message_id: Full UUID or prefix (min 8 chars).
            before: Number of messages to include before the match (by timestamp).
            after: Number of messages to include after the match (by timestamp).

        Returns:
            If before/after are both 0: a single message dict or None.
            If either is > 0: a dict with ``message`` (the matched row),
            ``before`` (list, oldest-first), and ``after`` (list, oldest-first),
            or None if the target ID wasn't found.
        """
        with self.engine.connect() as conn:
            try:
                # Find the message (support prefix matching)
                if len(message_id) < 36:
                    select_sql = text(f"""
                        SELECT id, role, content, timestamp, session_id, created_at,
                           author_entity_type, author_entity_id, summary_metadata
                        FROM {self._messages_table_name}
                        WHERE id LIKE :id_pattern
                        LIMIT 1
                    """)
                    row = conn.execute(select_sql, {"id_pattern": f"{message_id}%"}).fetchone()
                else:
                    select_sql = text(f"""
                        SELECT id, role, content, timestamp, session_id, created_at,
                           author_entity_type, author_entity_id, summary_metadata
                        FROM {self._messages_table_name}
                        WHERE id = :id
                    """)
                    row = conn.execute(select_sql, {"id": message_id}).fetchone()

                if not row:
                    return None

                def _row_to_dict(r):
                    return {
                        "id": r.id,
                        "role": r.role,
                        "content": r.content,
                        "timestamp": r.timestamp,
                        "session_id": r.session_id,
                        "created_at": str(r.created_at) if r.created_at else None,
                        "author_entity_type": r.author_entity_type,
                        "author_entity_id": r.author_entity_id,
                        "summary_metadata": r.summary_metadata,
                    }

                # No surrounding context requested — return single dict (back-compat).
                if before == 0 and after == 0:
                    return _row_to_dict(row)

                target_ts = row.timestamp
                target_id = row.id
                result_before: list[dict] = []
                result_after: list[dict] = []

                if before > 0:
                    before_sql = text(f"""
                        SELECT id, role, content, timestamp, session_id, created_at,
                           author_entity_type, author_entity_id, summary_metadata
                        FROM {self._messages_table_name}
                        WHERE (timestamp < :ts OR (timestamp = :ts AND id < :tid))
                          AND role != 'system' AND {not_private_sql()}
                        ORDER BY timestamp DESC, id DESC
                        LIMIT :n
                    """)
                    before_rows = conn.execute(before_sql, {"ts": target_ts, "tid": target_id, "n": before}).fetchall()
                    result_before = [_row_to_dict(r) for r in reversed(before_rows)]

                if after > 0:
                    after_sql = text(f"""
                        SELECT id, role, content, timestamp, session_id, created_at,
                           author_entity_type, author_entity_id, summary_metadata
                        FROM {self._messages_table_name}
                        WHERE (timestamp > :ts OR (timestamp = :ts AND id > :tid))
                          AND role != 'system' AND {not_private_sql()}
                        ORDER BY timestamp ASC, id ASC
                        LIMIT :n
                    """)
                    after_rows = conn.execute(after_sql, {"ts": target_ts, "tid": target_id, "n": after}).fetchall()
                    result_after = [_row_to_dict(r) for r in after_rows]

                return {
                    "before": result_before,
                    "message": _row_to_dict(row),
                    "after": result_after,
                }
            except Exception as e:
                logger.error(f"Failed to get message {message_id}: {e}")
                return None

    def ignore_message_by_id(self, message_id: str, *, user_id: str | None = None) -> bool:
        """Move a specific message to the forgotten table by its ID.
        
        Supports both full UUID and prefix matching (first 8 chars).
        With ``user_id``, only that user's message matches (TASK-2279).
        Returns True if a message was forgotten, False otherwise.
        """
        owner, params = self._owner_predicate(user_id)
        # Supports prefix matching; a prefix forgets its first match, as before.
        if len(message_id) < 36:
            where = (
                f"id = (SELECT id FROM {self._messages_table_name} "
                f"WHERE id LIKE :id_pattern{owner} LIMIT 1)"
            )
            params["id_pattern"] = f"{message_id}%"
        else:
            where = f"id = :id{owner}"
            params["id"] = message_id
        try:
            forgotten = self._forget_where(where, params)
        except Exception as e:
            logger.error(f"Failed to forget message {message_id}: {e}")
            return False
        if not forgotten:
            logger.debug(f"Message {message_id} not found")
            return False
        logger.debug(f"Forgot message {message_id}")
        return True

    def truncate_message_to_heard(self, message_id: str, char_offset: int, *, user_id: str | None = None) -> str | None:
        """TASK-2992: cut a stored reply to the part the user heard.

        Returns the stored text after the cut, or None when no such message
        exists (the caller may then hold the cut for the turn still writing).
        A cut at or past the end leaves the message unchanged. The row is cut
        only while the turn log holds the whole reply, so no text is ever lost
        and the cut can be undone (TASK-3893).
        """
        from .heard_cut import heard_segments, heard_text

        owner, params = self._owner_predicate(user_id)
        params["id"] = message_id
        with self.engine.begin() as conn:
            row = conn.execute(text(
                f"SELECT content FROM {self._messages_table_name} WHERE id = :id{owner} FOR UPDATE"
            ), params).fetchone()
            if row is None:
                return None
            cut = heard_text(row[0] or "", char_offset)
            if cut is None:
                return row[0] or ""
            logged = conn.execute(text(
                "SELECT response_text FROM turn_logs WHERE assistant_message_id = :id "
                "AND latency_ms IS NOT NULL "  # set by the final write: not partial text
                "ORDER BY created_at DESC LIMIT 1"), {"id": message_id}).scalar()
            whole = logged == row[0] or heard_segments(row[0] or "", logged)
            if not whole or not heard_segments(cut, logged):
                logger.warning("Heard cut skipped for %s: its turn log has no full copy", message_id)
                return row[0] or ""
            params["content"] = cut
            conn.execute(text(
                f"UPDATE {self._messages_table_name} SET content = :content WHERE id = :id{owner}"
            ), params)
            return cut

    def _owner_predicate(self, user_id: str | None) -> tuple[str, dict[str, Any]]:
        """`` AND <owner clause>`` for one user, or nothing for the operator."""
        params: dict[str, Any] = {}
        if user_id is None:
            return "", params
        if not str(user_id).strip():
            raise ValueError("user_id must be nonblank")
        from .short_term_message_reads import history_owner_clause

        return " AND " + history_owner_clause(params, bot_id=self.bot_id, user_id=user_id), params

    def restore_ignored_messages(self, *, user_id: str | None = None) -> int:
        """Restore forgotten messages back to the messages table.
        
        With ``user_id``, only that user's forgotten messages (TASK-2279).
        Returns the number of messages restored.
        """
        from .message_store import MESSAGE_STATE_COLUMNS

        owner, params = self._owner_predicate(user_id)

        cols = ", ".join(MESSAGE_STATE_COLUMNS)
        # One statement moves every column back. A forgotten copy whose id is
        # already canonical stays put rather than being dropped; a concurrent
        # insert of the same id fails the statement and changes nothing.
        sql = text(f"""
            WITH moved AS (
                DELETE FROM {self._forgotten_table_name} f
                WHERE NOT EXISTS (
                    SELECT 1 FROM {self._messages_table_name} m WHERE m.id = f.id
                ){owner}
                RETURNING {cols}
            )
            INSERT INTO {self._messages_table_name} ({cols})
            SELECT {cols} FROM moved
            RETURNING id
        """)
        try:
            with self.engine.begin() as conn:
                restored = len(conn.execute(sql, params).fetchall())
                kept = conn.execute(
                    text(f"SELECT COUNT(*) FROM {self._forgotten_table_name} WHERE TRUE{owner}"),
                    params,
                ).scalar() or 0
        except Exception as e:
            logger.error(f"Failed to restore messages: {e}")
            return 0
        if kept:
            logger.warning(
                f"Kept {kept} forgotten messages whose ids are already in history"
            )
        logger.debug(f"Restored {restored} forgotten messages")
        return restored

    def _preview_owned(self, **selection: Any) -> list[dict]:
        selected, params = self._owned_selection(**selection)
        with self.engine.connect() as conn:
            rows = conn.execute(text(f"""
                SELECT id, role, content, timestamp
                FROM {self._messages_table_name}
                WHERE id IN ({selected})
                ORDER BY timestamp ASC, id ASC
            """), params).fetchall()
        return [
            {"id": row.id, "role": row.role, "content": row.content, "timestamp": row.timestamp}
            for row in rows
        ]

    def preview_recent_messages(
        self, count: int, *, user_id: str, session_id: str | None = None,
    ) -> list[dict]:
        """Preview the caller's last N messages, chronological."""
        return self._preview_owned(
            user_id=user_id, session_id=session_id, count=count, minutes=None)

    def preview_messages_since_minutes(
        self, minutes: int, *, user_id: str, session_id: str | None = None,
    ) -> list[dict]:
        """Preview the caller's messages from the last N minutes, chronological."""
        return self._preview_owned(
            user_id=user_id, session_id=session_id, count=None, minutes=minutes)

    def preview_ignored_messages(self, *, user_id: str, limit: int = 200) -> list[dict]:
        """Preview the caller's newest forgotten messages, chronological."""
        if user_id is None:
            raise ValueError("user_id is required")
        owner, params = self._owner_predicate(user_id)
        with self.engine.connect() as conn:
            rows = conn.execute(text(f"""
                SELECT id, role, content, timestamp
                FROM {self._forgotten_table_name}
                WHERE TRUE{owner}
                ORDER BY timestamp DESC, id DESC
                LIMIT :preview_limit
            """), {**params, "preview_limit": limit}).fetchall()
        return [
            {"id": row.id, "role": row.role, "content": row.content, "timestamp": row.timestamp}
            for row in reversed(rows)
        ]


    def stats(self, *, authority=None) -> dict:
        """Caller-scoped message counts for this bot's partition."""
        from .ownership import NO_MEMORY_AUTHORITY

        ownership = (authority or NO_MEMORY_AUTHORITY).scope(self.bot_id)
        with self.engine.connect() as conn:
            try:
                msg_row = conn.execute(text(f"""
                    SELECT
                        COUNT(*) as total,
                        MIN(created_at) as oldest,
                        MAX(created_at) as newest
                    FROM {self._messages_table_name}
                    WHERE {ownership.message_read_predicate}
                """), ownership.params).first()
                forgotten_count = 0
                try:
                    forgotten_count = conn.execute(text(f"""
                        SELECT COUNT(*) FROM {self._forgotten_table_name}
                        WHERE {ownership.message_read_predicate}
                    """), ownership.params).scalar() or 0
                except Exception:
                    pass  # Table may not exist yet
                return {
                    "messages": {
                        "total_count": msg_row.total if msg_row else 0,
                        "forgotten_count": forgotten_count,
                        "oldest_timestamp": msg_row.oldest.isoformat() if msg_row and msg_row.oldest else None,
                        "newest_timestamp": msg_row.newest.isoformat() if msg_row and msg_row.newest else None,
                    },
                }
            except Exception as e:
                logger.error(f"Failed to get stats: {e}")
                return {"error": str(e)}
