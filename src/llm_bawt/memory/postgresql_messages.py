"""Permanent-message operations for the PostgreSQL memory backend.

Extracted from :mod:`llm_bawt.memory.postgresql` so the engine/schema composition
root does not also own message retrieval, search, and forget/restore behavior.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any

from sqlalchemy import text

from ..message_authorship import AuthorReference
from ..utils.error_text import store_errors
from .read_scope import not_private_sql
from .message_store import SessionOwnerConstraint, SessionOwnerDenied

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
        session_owner: SessionOwnerConstraint | None = None,
    ) -> None:
        """Add a message through the extracted permanent-row store."""
        if session_owner is not None:
            if type(session_owner) is not SessionOwnerConstraint:
                raise SessionOwnerDenied()
            session_owner.validate(session_id, self.bot_id)
        self._message_rows.upsert(
            message_id=message_id,
            role=role,
            content=content,
            timestamp=timestamp,
            session_id=session_id,
            attachments=attachments,
            reasoning=reasoning,
            author=author,
            **({"session_owner": session_owner}
               if session_owner is not None else {}),
        )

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

    def user_attached(self, asset_id: str, *, message_id: str, user_id: str) -> bool:
        """Whether this upload is on this message, one of this user's to this bot."""
        from .read_scope import history_owner_clause

        params: dict[str, Any] = {"message": message_id, "ref": json.dumps([{"asset_id": asset_id}])}
        owner = history_owner_clause(params, bot_id=self.bot_id, user_id=user_id)
        with self.engine.connect() as conn:
            return conn.execute(text(
                f"SELECT 1 FROM {self._messages_table_name} WHERE id = :message AND role = 'user'"
                f" AND attachments @> CAST(:ref AS jsonb) AND {owner} LIMIT 1"), params).first() is not None

    def attached_files(self, *, user_id: str, limit: int = 50) -> list[str]:
        """The upload IDs of the files, not pictures, this user sent this bot, newest first."""
        from .read_scope import history_owner_clause

        params: dict[str, Any] = {"limit": limit}
        owner = history_owner_clause(params, bot_id=self.bot_id, user_id=user_id)
        with self.engine.connect() as conn:
            return list(conn.execute(text(
                f"SELECT file.ref->>'asset_id' FROM {self._messages_table_name} sent"
                " CROSS JOIN LATERAL jsonb_array_elements(CASE WHEN jsonb_typeof(sent.attachments) = 'array'"
                " THEN sent.attachments ELSE '[]'::jsonb END) AS file(ref)"
                f" WHERE sent.role = 'user' AND file.ref->>'kind' = 'file' AND {owner}"
                " ORDER BY sent.timestamp DESC, sent.id DESC LIMIT :limit"), params).scalars())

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

    def add_to_message(self, message_id: str, joined_id: str, text_added: str,
                       attachments: list[dict] | None) -> bool:
        """Add the message ``joined_id`` to a saved user message (TASK-4901).

        Its text becomes a paragraph of that one. One already added is left as
        it is. False when it must be saved by itself: there is no such message,
        or an earlier attempt saved it by itself already.
        """
        with self.engine.begin() as conn:
            row = conn.execute(
                text("SELECT content, attachments, joined_message_ids, "
                     f"EXISTS (SELECT 1 FROM {self._messages_table_name} WHERE id=:joined) AS has_own_row "
                     f"FROM {self._messages_table_name} WHERE id=:id AND role='user' FOR UPDATE"),
                {"id": message_id, "joined": joined_id},
            ).mappings().first()
            if row is None or row["has_own_row"]:
                return False
            joined = row["joined_message_ids"] or []
            if joined_id in joined:
                return True
            kept = row["attachments"] or []
            have = {ref.get("asset_id") for ref in kept}
            conn.execute(
                text(f"UPDATE {self._messages_table_name} SET content=:content, "
                     "attachments=CAST(:attachments AS jsonb), joined_message_ids=CAST(:joined AS jsonb) WHERE id=:id"),
                {"id": message_id, "content": "\n\n".join(part for part in (row["content"], text_added) if part),
                 "attachments": json.dumps([*kept, *(r for r in attachments or [] if r.get("asset_id") not in have)]),
                 "joined": json.dumps([*joined, joined_id])},
            )
        return True

    def has_joined_messages(self, message_id: str) -> bool:
        """Whether others were added to this message, so its own text is only its start."""
        with self.engine.connect() as conn:
            return bool(conn.execute(
                text(f"SELECT joined_message_ids FROM {self._messages_table_name} WHERE id=:id"),
                {"id": message_id}).scalar())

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
        from .read_scope import history_owner_clause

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

    @store_errors("look up the message")
    def get_message_by_id(
        self,
        message_id: str,
        before: int = 0,
        after: int = 0,
        *,
        user_id: str | None = None,
    ) -> dict | None:
        """One message by full UUID or prefix (min 8 chars), or None.

        With ``user_id`` the message and its neighbours come only from that
        user's sessions; without it, from the whole partition. Neither returns
        a private session (``read_scope``).

        With ``before``/``after`` the result is ``{message, before, after}``,
        neighbours oldest first.
        """
        owner, scope = self._owner_predicate(user_id)
        visible = owner or f" AND {not_private_sql()}"
        select_sql = f"""
            SELECT id, role, content, timestamp, session_id, created_at,
                   author_entity_type, author_entity_id, summary_metadata
            FROM {self._messages_table_name}
            WHERE """

        def to_dict(row) -> dict:
            found = dict(row)
            found["created_at"] = str(found["created_at"]) if found["created_at"] else None
            return found

        def neighbours(conn, target, *, count: int, op: str, order: str) -> list[dict]:
            if count <= 0:
                return []
            rows = conn.execute(text(
                f"{select_sql}(timestamp {op} :ts OR (timestamp = :ts AND id {op} :tid))"
                f" AND role != 'system'{visible}"
                f" ORDER BY timestamp {order}, id {order} LIMIT :n"
            ), {**scope, "ts": target["timestamp"], "tid": target["id"], "n": count}).mappings()
            return [to_dict(row) for row in rows]

        match, wanted = (("id LIKE :id", f"{message_id}%") if len(message_id) < 36
                         else ("id = :id", message_id))
        with self.engine.connect() as conn:
            target = conn.execute(text(f"{select_sql}{match}{visible} LIMIT 1"),
                                  {**scope, "id": wanted}).mappings().first()
            if target is None:
                return None
            if before == 0 and after == 0:
                return to_dict(target)
            return {
                "before": neighbours(conn, target, count=before, op="<", order="DESC")[::-1],
                "message": to_dict(target),
                "after": neighbours(conn, target, count=after, op=">", order="ASC"),
            }

    @store_errors("forget the message")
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
        if not self._forget_where(where, params):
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
        from .read_scope import history_owner_clause

        return " AND " + history_owner_clause(params, bot_id=self.bot_id, user_id=user_id), params

    @store_errors("restore the messages")
    def restore_ignored_messages(self, *, user_id: str | None = None) -> int:
        """Restore forgotten messages back to the messages table.
        
        With ``user_id``, only that user's forgotten messages (TASK-2279).
        A deleted reply that never had a row (TASK-4223) shows again from its
        turn log once its marker is dropped; the marker is never restored.
        Returns the number of messages restored.
        """
        from .message_store import MESSAGE_STATE_COLUMNS, UNSAVED_REPLY_MARK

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
        with self.engine.begin() as conn:
            unhidden = conn.execute(text(
                f"DELETE FROM {self._forgotten_table_name} "
                f"WHERE jsonb_exists(summary_metadata, :unsaved_mark){owner}"
            ), {**params, "unsaved_mark": UNSAVED_REPLY_MARK}).rowcount or 0
            restored = unhidden + len(conn.execute(sql, params).fetchall())
            kept = conn.execute(
                text(f"SELECT COUNT(*) FROM {self._forgotten_table_name} WHERE TRUE{owner}"),
                params,
            ).scalar() or 0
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

    @store_errors("count the messages")
    def stats(self, *, authority=None) -> dict:
        """Caller-scoped message counts for this bot's partition."""
        from .ownership import NO_MEMORY_AUTHORITY

        ownership = (authority or NO_MEMORY_AUTHORITY).scope(self.bot_id)
        with self.engine.connect() as conn:
            msg_row = conn.execute(text(f"""
                SELECT
                    COUNT(*) as total,
                    MIN(created_at) as oldest,
                    MAX(created_at) as newest
                FROM {self._messages_table_name}
                WHERE {ownership.message_read_predicate}
            """), ownership.params).one()
            forgotten_count = conn.execute(text(f"""
                SELECT COUNT(*) FROM {self._forgotten_table_name}
                WHERE {ownership.message_read_predicate}
            """), ownership.params).scalar() or 0
        return {
            "messages": {
                "total_count": msg_row.total,
                "forgotten_count": forgotten_count,
                "oldest_timestamp": msg_row.oldest.isoformat() if msg_row.oldest else None,
                "newest_timestamp": msg_row.newest.isoformat() if msg_row.newest else None,
            },
        }
