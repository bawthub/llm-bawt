"""Session registry and short-term conversation history for PostgreSQL.

The session manager is intentionally separate from the permanent message and
semantic-memory backend. ``postgresql.py`` re-exports the class for compatibility.
"""

from __future__ import annotations

from ..utils.bot_identity import require_bot_id
import json
import logging
import uuid
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text
from sqlalchemy.exc import IntegrityError

from ..message_authorship import AuthorReference, require_system_author
from ..utils.error_text import store_errors
from ..utils.temporal import iso_utc
from .message_store import SessionOwnerConstraint
from .short_term_message_reads import ShortTermMessageReadsMixin
from .short_term_message_mutations import ShortTermMessageMutationsMixin

logger = logging.getLogger(__name__)


class PostgreSQLShortTermManager(ShortTermMessageReadsMixin, ShortTermMessageMutationsMixin):
    """Manages short-term (session) conversation history using PostgreSQL.
    
    This stores messages permanently
    but provides session-scoped access for building context windows.
    """
    
    def __init__(
        self,
        config: Any,
        bot_id: str = "",
        user_id: str | None = None,
        *,
        provision_schema: bool = True,
    ):
        self.config = config
        self.bot_id = require_bot_id(bot_id, "PostgreSQLShortTermManager")
        # TASK-284: sessions are namespaced (bot_id, user_id). May be None for
        # legacy/back-compat callers that don't carry a user.
        self.user_id = user_id
        from .postgresql import PostgreSQLMemoryBackend

        self._backend = PostgreSQLMemoryBackend(
            config,
            self.bot_id,
            provision_schema=provision_schema,
        )
        # TASK-284: do NOT mint+insert a session row per construction. That was
        # the leak — these managers are cached/evicted per (model, bot, user),
        # so eager per-construction insertion accumulated hundreds of
        # never-closed "active" rows. Each write resolves the active thread from
        # the sessions table and nothing here remembers it: another worker, or
        # the sessions page, can switch it between two turns.
        # TASK-3189: the thread the last add_message wrote to.
        self.last_write_session_id: str | None = None

    def ensure_schema(self) -> None:
        """Promote a read-only manager before a mutating operation."""
        self._backend.ensure_schema()

    def _insert_session_row(
        self,
        session_id: str,
        user_id: str | None = None,
        bot_id: str | None = None,
        session_metadata: dict | None = None,
    ) -> None:
        """Insert a new row into the shared sessions table.

        Uses INSERT ... ON CONFLICT DO NOTHING so reusing an existing UUID
        (rare, but possible in a backfill or test scenario) is a no-op.

        ``user_id`` defaults to this manager's ``self.user_id`` so callers that
        don't pass it still tag the session with the manager's user (TASK-284).
        """
        target_user = self.user_id if user_id is None else user_id
        target_bot = self.bot_id if bot_id is None else bot_id
        import json as _json
        with self._backend.engine.connect() as conn:
            stmt = text("""
                INSERT INTO sessions (id, bot_id, user_id, started_at, status, session_metadata)
                VALUES (:id, :bot_id, :user_id, CURRENT_TIMESTAMP, 'active', CAST(:meta AS JSONB))
                ON CONFLICT (id) DO NOTHING
            """)
            conn.execute(stmt, {
                "id": session_id,
                "bot_id": target_bot,
                "user_id": target_user,
                "meta": _json.dumps(session_metadata) if session_metadata else None,
            })
            conn.commit()

    @staticmethod
    def _row_to_session_dict(row: Any) -> dict:
        """Coerce a `sessions` row into a JSON-friendly dict."""
        # TASK-250: status vocabulary is active|archived|deleted. Legacy rows
        # written before the migration (or by a not-yet-restarted process) may
        # still carry 'completed' — normalize on read so no consumer ever sees
        # the retired value.
        status = "archived" if row.status == "completed" else row.status

        def iso_epoch(value: float | None) -> str | None:
            if value is None:
                return None
            return datetime.fromtimestamp(float(value), tz=timezone.utc).isoformat()

        return {
            "id": row.id,
            "bot_id": row.bot_id,
            "user_id": getattr(row, "user_id", None),
            "started_at": iso_utc(row.started_at),
            "ended_at": iso_utc(row.ended_at),
            "archived_at": iso_utc(getattr(row, "archived_at", None)),
            "status": status,
            # TASK-284 step 15 fix: key must match the column name — every
            # consumer (routes/sessions.py, the provider↔thread coordinator)
            # reads "session_metadata"; the old "metadata" key had zero readers
            # and made the /v1/sessions API silently return null metadata.
            "session_metadata": row.session_metadata,
            "message_count": int(getattr(row, "message_count", 0) or 0),
            "turn_count": int(getattr(row, "turn_count", 0) or 0),
            "first_message_at": iso_epoch(getattr(row, "first_message_at", None)),
            "last_activity_at": iso_epoch(getattr(row, "last_message_at", None)),
            "first_user_message": getattr(row, "first_user_message", None),
            "last_user_message": getattr(row, "last_user_message", None),
            # The thread's latest recorded reply, bounded for list consumers.
            "last_assistant_message": getattr(row, "last_assistant_message", None),
            "last_assistant_at": iso_epoch(getattr(row, "last_assistant_at", None)),
            "summary": getattr(row, "summary", None),
        }

    # ---------- Public session query API ----------
    # The `sessions` table is shared across bots, but the manager is bot-scoped,
    # so query methods default `bot_id` to `self.bot_id` for ergonomic in-process
    # calls while still accepting an override for cross-bot lookups.

    def _owner_params(self, bot_id: str | None, user_id: str | None) -> dict:
        """Whose session: this manager's bot and user unless the call names one."""
        return {"owner_bot": self.bot_id if bot_id is None else bot_id,
                "owner_user": self.user_id if user_id is None else user_id}

    @store_errors("close the conversation")
    def close_session(self, session_id: str, *, bot_id: str | None = None, user_id: str | None = None) -> bool:
        """Close a session: set `ended_at=now()` and `status='archived'`.

        Returns True if a row was updated, False otherwise (already closed,
        not found, or another owner's).
        """
        if not session_id:
            return False
        with self._backend.engine.connect() as conn:
            stmt = text("""
                UPDATE sessions
                SET ended_at = CURRENT_TIMESTAMP,
                    archived_at = CURRENT_TIMESTAMP,
                    status = 'archived'
                WHERE id = :id AND ended_at IS NULL
                  AND bot_id = :owner_bot
                  AND (:owner_user IS NULL OR user_id = :owner_user)
                RETURNING id
            """)
            result = conn.execute(stmt, {"id": session_id, **self._owner_params(bot_id, user_id)}).fetchone()
            conn.commit()
            return result is not None

    @store_errors("read the conversation")
    def get_session(self, session_id: str, *, bot_id: str | None = None, user_id: str | None = None) -> dict | None:
        """Return a session row as a dict, or None if absent or another owner's."""
        if not session_id:
            return None
        with self._backend.engine.connect() as conn:
            stmt = text("""
                SELECT id, bot_id, user_id, started_at, ended_at, archived_at,
                       status, session_metadata
                FROM sessions
                WHERE id = :id
                  AND bot_id = :owner_bot
                  AND (:owner_user IS NULL OR user_id = :owner_user)
            """)
            row = conn.execute(stmt, {"id": session_id, **self._owner_params(bot_id, user_id)}).fetchone()
            return self._row_to_session_dict(row) if row else None

    @store_errors("read the conversation list")
    def list_sessions(
        self,
        bot_id: str | None = None,
        since: float | str | None = None,
        status: str | None = None,
        limit: int = 50,
        user_id: str | None = None,
        include_deleted: bool = False,
        allowed_bot_ids: frozenset[str] | None = None,
        query: str | None = None,
    ) -> list[dict]:
        """List sessions, newest first.

        Args:
            bot_id: Restrict to this bot. Defaults to ``self.bot_id``. Pass
                an empty string to query across all bots.
            since: Only sessions with ``started_at >= since``. Accepts a
                Unix timestamp (float/int) or an ISO-8601 string.
            status: Filter by status ('active' | 'archived' | 'deleted';
                legacy 'completed' is accepted as an alias for 'archived').
            limit: Max rows to return.
            user_id: Restrict to this user (TASK-284). Pass ``None`` to leave
                the user dimension unfiltered (cross-user for this bot); pass a
                value to scope to one user's threads.
            include_deleted: TASK-250 — soft-deleted sessions are excluded by
                default; pass True (or an explicit ``status='deleted'``
                filter) to include them.
            query: TASK-2061 — keep sessions whose given name or any
                user/assistant/summary message contains this text
                (case-insensitive), applied before ``limit``. The stored
                auto-title copy is not a match source.

        Returns:
            List of session dicts in ``started_at DESC`` order.
        """
        target_bot = self.bot_id if bot_id is None else bot_id
        clauses: list[str] = []
        params: dict = {"limit": int(limit)}
        if allowed_bot_ids is not None:
            clauses.append("bot_id = ANY(CAST(:allowed AS text[]))")
            params["allowed"] = sorted(allowed_bot_ids)

        if target_bot:
            clauses.append("bot_id = :bot_id")
            params["bot_id"] = target_bot
        if user_id is not None:
            clauses.append("user_id = :user_id")
            params["user_id"] = user_id
        if status:
            if status == "completed":  # retired alias (TASK-250)
                status = "archived"
            if status == "archived":
                # Match legacy rows a not-yet-restarted writer may still mint.
                clauses.append("status IN ('archived', 'completed')")
            else:
                clauses.append("status = :status")
                params["status"] = status
        elif not include_deleted:
            clauses.append("status <> 'deleted'")
        if since is not None:
            if isinstance(since, (int, float)):
                params["since"] = datetime.fromtimestamp(float(since), tz=timezone.utc)
            else:
                params["since"] = since
            clauses.append("started_at >= :since")
        from ..message_authorship import not_setup_orientation_sql
        from ..retrieval.query import like_pattern
        from ..utils.bot_partition import storage_id_sql

        messages_table = self._backend._messages_table_name if target_bot else "messages"
        needle = (query or "").strip().lower()
        if needle:
            from ..sessions.first_message import first_message_params, given_title_sql

            params.update({"query": needle, "query_like": like_pattern(needle), **first_message_params()})
            clauses.append(f"""(
                strpos(LOWER({given_title_sql('s')}), :query) > 0
                OR EXISTS (
                    SELECT 1 FROM {messages_table} mq
                    WHERE mq.session_id = s.id AND mq.bot_id = {storage_id_sql('s.bot_id')}
                      AND mq.role IN ('user', 'assistant', 'summary')
                      AND {not_setup_orientation_sql('mq')}
                      AND mq.content ILIKE :query_like ESCAPE '\\'
                )
            )""")

        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        sql = f"""
            WITH filtered_sessions AS (
                SELECT s.* FROM sessions AS s
                {where}
            ), message_stats AS (
                SELECT
                    bot_id, session_id,
                    COUNT(*) FILTER (WHERE role IN ('user', 'assistant')) AS message_count,
                    COUNT(*) FILTER (WHERE role = 'user') AS turn_count,
                    MIN(timestamp) FILTER (WHERE role IN ('user', 'assistant')) AS first_message_at,
                    MAX(timestamp) FILTER (WHERE role IN ('user', 'assistant')) AS last_message_at,
                    (ARRAY_AGG(
                        LEFT(REGEXP_REPLACE(content, '[[:space:]]+', ' ', 'g'), 240)
                        ORDER BY timestamp ASC
                    ) FILTER (WHERE role = 'user' AND {not_setup_orientation_sql('m')}))[1] AS first_user_message,
                    (ARRAY_AGG(
                        LEFT(REGEXP_REPLACE(content, '[[:space:]]+', ' ', 'g'), 240)
                        ORDER BY timestamp DESC
                    ) FILTER (WHERE role = 'user' AND {not_setup_orientation_sql('m')}))[1] AS last_user_message,
                    (ARRAY_AGG(
                        LEFT(REGEXP_REPLACE(content, '[[:space:]]+', ' ', 'g'), 600)
                        ORDER BY timestamp DESC
                    ) FILTER (WHERE role = 'assistant'))[1] AS last_assistant_message,
                    MAX(timestamp) FILTER (WHERE role = 'assistant') AS last_assistant_at,
                    (ARRAY_AGG(
                        LEFT(REGEXP_REPLACE(content, '[[:space:]]+', ' ', 'g'), 600)
                        ORDER BY timestamp DESC
                    ) FILTER (WHERE role = 'summary'))[1] AS summary
                FROM {messages_table} m
                WHERE session_id IS NOT NULL
                  AND (bot_id, session_id) IN (
                      SELECT {storage_id_sql('s.bot_id')}, s.id FROM filtered_sessions AS s
                  )
                GROUP BY bot_id, session_id
            )
            SELECT
                s.id, s.bot_id, s.user_id, s.started_at, s.ended_at,
                s.archived_at, s.status, s.session_metadata,
                COALESCE(ms.message_count, 0) AS message_count,
                COALESCE(ms.turn_count, 0) AS turn_count,
                ms.first_message_at,
                ms.last_message_at,
                ms.first_user_message,
                ms.last_user_message,
                ms.last_assistant_message,
                ms.last_assistant_at,
                ms.summary
            FROM filtered_sessions AS s
            LEFT JOIN message_stats AS ms
              ON ms.session_id = s.id AND ms.bot_id = {storage_id_sql('s.bot_id')}
            ORDER BY
                CASE WHEN s.status = 'active' THEN 0 ELSE 1 END,
                COALESCE(ms.last_message_at, EXTRACT(EPOCH FROM s.started_at)) DESC
            LIMIT :limit
        """
        with self._backend.engine.connect() as conn:
            rows = conn.execute(text(sql), params).fetchall()
            return [self._row_to_session_dict(r) for r in rows]

    @store_errors("read the current conversation")
    def get_active_session(
        self, bot_id: str | None = None, user_id: str | None = None
    ) -> dict | None:
        """Return the most-recent active session for a (bot, user), or None.

        An "active" session has ``status='active'`` and ``ended_at IS NULL``.
        If multiple are active (shouldn't happen but possible after a
        crashed close), returns the most recently started.

        ``user_id`` (TASK-284) defaults to this manager's user and scopes to
        that user's threads (legacy rows with NULL user_id won't match). Only a
        manager built without a user leaves the user dimension unfiltered.
        """
        target_bot = self.bot_id if bot_id is None else bot_id
        user_id = self.user_id if user_id is None else user_id
        if not target_bot:
            return None
        clauses = ["bot_id = :bot_id", "status = 'active'", "ended_at IS NULL"]
        params: dict = {"bot_id": target_bot}
        if user_id is not None:
            clauses.append("user_id = :user_id")
            params["user_id"] = user_id
        sql = f"""
            SELECT id, bot_id, user_id, started_at, ended_at, archived_at,
                   status, session_metadata
            FROM sessions
            WHERE {' AND '.join(clauses)}
            ORDER BY started_at DESC
            LIMIT 1
        """
        with self._backend.engine.connect() as conn:
            row = conn.execute(text(sql), params).fetchone()
            return self._row_to_session_dict(row) if row else None

    def get_or_create_active_session(
        self, bot_id: str | None = None, user_id: str | None = None
    ) -> str:
        """Return the live thread's session id for (bot, user), creating one if none.

        TASK-284: this is the single, DB-derived source of truth for "where does
        the active thread begin" — deliberately NOT held in instance memory, so
        every instance/worker for a (bot, user) converges on the same thread.

        Returns the active session id; inserts a new active row if none exists.
        """
        target_bot = self.bot_id if bot_id is None else bot_id
        target_user = self.user_id if user_id is None else user_id
        existing = self.get_active_session(bot_id=target_bot, user_id=target_user)
        if existing:
            return existing["id"]
        new_id = str(uuid.uuid4())
        try:
            self._insert_session_row(new_id, user_id=target_user, bot_id=target_bot)
        except IntegrityError:
            # TASK-284: lost a cold-start race — a concurrent first-write created
            # the active row for this (bot,user) first, and the partial unique
            # index (one active row per (bot,user)) rejected our INSERT. Re-resolve
            # and use the winner rather than minting a duplicate active thread.
            # When the index is absent this branch simply never fires, so the
            # method is safe to land before the index is deployed.
            winner = self.get_active_session(bot_id=target_bot, user_id=target_user)
            if winner:
                logger.info(
                    "get_or_create_active_session lost race for (%s,%s); using winner %s",
                    target_bot, target_user, winner["id"],
                )
                return winner["id"]
            raise
        return new_id

    def rotate_session(
        self, bot_id: str | None = None, user_id: str | None = None,
        idempotency_key: str | None = None, *, working_memory_mode: str,
        accept_pointer: bool = False,
    ) -> str:
        """Atomically close the active thread for (bot,user) and open a new one.

        TASK-284: this is the primitive behind a non-destructive ``/new``. The
        old thread's rows are untouched (its session row flips to
        ``status='archived'``); a fresh ``active`` thread is created and its id
        returned. Close+open run in ONE transaction so a crash cannot leave zero
        or two active rows for the pair. ``working_memory_mode`` is the caller's
        origin mode for the successor (docs/WORKING_MEMORY.md 10.1).
        """
        target_bot = self.bot_id if bot_id is None else bot_id
        target_user = self.user_id if user_id is None else user_id
        from .session_reset_lineage import SessionResetLineage

        new_id = SessionResetLineage.delivery_successor_id(idempotency_key) if idempotency_key else str(uuid.uuid4())
        SessionResetLineage.rotate(
            self._backend.engine, bot_id=target_bot, user_id=target_user, new_id=new_id,
            idempotency_key=idempotency_key, accept_pointer=accept_pointer,
            working_memory_mode=working_memory_mode,
        )
        return new_id

    def create_inactive_session(
        self,
        bot_id: str | None = None,
        user_id: str | None = None,
        session_metadata: dict | None = None,
        is_private: bool = False,
    ) -> str:
        """Insert a new session row that is born archived (TASK-702).

        Background dispatch uses this to mint a dedicated task thread
        WITHOUT rotating (closing) the user's currently active conversation.
        The one-active-per-(bot,user) invariant is untouched — the fresh
        row is created with ``status='archived'`` and ``ended_at``/
        ``archived_at`` set, so it never competes for the active slot but
        is fully owned by (bot,user), reachable via explicit ``session_id``
        continuation, and eligible for per-thread SDK resume metadata.

        Returns the new session id.
        """
        target_bot = self.bot_id if bot_id is None else bot_id
        target_user = self.user_id if user_id is None else user_id
        with self._backend.engine.begin() as conn:
            return self.create_inactive_session_row(
                conn, bot_id=target_bot, user_id=target_user,
                session_metadata=session_metadata, is_private=is_private,
            )

    @staticmethod
    def create_inactive_session_row(
        conn, *, bot_id: str, user_id: str | None,
        session_metadata: dict | None = None, session_id: str | None = None,
        is_private: bool = False,
    ) -> str:
        """Born-archived primitive, composable with an outbox transaction.

        A caller-supplied deterministic identity is retry-safe, but may never
        take over another owner's thread or resurrect a deleted session.
        """
        new_id = session_id or str(uuid.uuid4())
        meta = json.dumps(session_metadata) if session_metadata else None
        # SQLite is used only by hermetic tests, not as a production backend.
        meta_expr = "CAST(:meta AS JSONB)" if conn.dialect.name == "postgresql" else ":meta"
        # Only a private session names the column; the default is FALSE.
        private_col, private_val = (", is_private", ", TRUE") if is_private else ("", "")
        conn.execute(text(f"""
            INSERT INTO sessions
                (id, bot_id, user_id, started_at, ended_at,
                 archived_at, status, session_metadata{private_col})
            VALUES (:id, :bot_id, :user_id, CURRENT_TIMESTAMP,
                    CURRENT_TIMESTAMP, CURRENT_TIMESTAMP, 'archived', {meta_expr}{private_val})
            ON CONFLICT (id) DO NOTHING
        """), {"id": new_id, "bot_id": bot_id, "user_id": user_id, "meta": meta})
        row = conn.execute(text(
            "SELECT bot_id, user_id, status FROM sessions WHERE id=:id"
        ), {"id": new_id}).mappings().one()
        if row["bot_id"] != bot_id or row["user_id"] != user_id or row["status"] == "deleted":
            raise ValueError("Dedicated session identity is not an available owned thread")
        return new_id

    def activate_session(
        self,
        session_id: str,
        bot_id: str | None = None,
        user_id: str | None = None,
    ) -> bool:
        """Make an existing thread the active one for (bot,user).

        TASK-284: switch primitive for the thread API. Deactivates the current
        active thread(s) for the pair, then flips ``session_id`` back to
        ``active`` — in ONE transaction, others-first so the one-active-row
        invariant is never transiently violated. Returns ``False`` if the target
        doesn't exist or belongs to a different (bot,user).
        """
        target_bot = self.bot_id if bot_id is None else bot_id
        target_user = self.user_id if user_id is None else user_id
        with self._backend.engine.begin() as conn:
            from ..utils.bot_lock import lock_target

            lock_target(conn, target_bot)
            owned = conn.execute(
                text("""
                    SELECT id FROM sessions
                    WHERE id = :id AND bot_id = :bot_id
                      AND (user_id = :user_id OR (:user_id IS NULL AND user_id IS NULL))
                      AND NOT COALESCE(is_private, FALSE)
                      AND session_metadata->>'side_of' IS NULL
                """),
                {"id": session_id, "bot_id": target_bot, "user_id": target_user},
            ).fetchone()
            # TASK-3887: nor is a side chat, which runs beside it.
            # A private session is never the active continuous thread: its
            # turns resolve only with an explicit session_id.
            if owned is None:
                return False
            # Deactivate the current active thread(s) BEFORE activating the
            # target, so a partial unique index never sees two active rows.
            conn.execute(
                text("""
                    UPDATE sessions
                    SET ended_at = CURRENT_TIMESTAMP,
                        archived_at = CURRENT_TIMESTAMP,
                        status = 'archived'
                    WHERE bot_id = :bot_id AND status = 'active' AND ended_at IS NULL
                      AND id <> :id
                      AND (user_id = :user_id OR (:user_id IS NULL AND user_id IS NULL))
                """),
                {"id": session_id, "bot_id": target_bot, "user_id": target_user},
            )
            conn.execute(
                text("""
                    UPDATE sessions
                    SET status = 'active', ended_at = NULL, archived_at = NULL
                    WHERE id = :id
                """),
                {"id": session_id},
            )
        return True

    @store_errors("update the conversation")
    def set_session_status(self, session_id: str, status: str) -> bool:
        """Set a session's lifecycle status to 'archived' or 'deleted' (TASK-250).

        - ``archived``: sets ``archived_at``/``ended_at`` if not already set.
          Also the restore target for a soft-deleted thread.
        - ``deleted``: soft delete — messages are retained; the row is excluded
          from default listings and its deep-links return 410.

        Reactivation is NOT handled here — that is :meth:`activate_session`,
        which owns the one-active-per-(bot,user) invariant.

        Returns ``False`` for an unknown status or a missing row.
        """
        if status not in ("archived", "deleted"):
            logger.warning(f"set_session_status: invalid status {status!r}")
            return False
        with self._backend.engine.begin() as conn:
            res = conn.execute(
                text("""
                    UPDATE sessions
                    SET status = :status,
                        ended_at = COALESCE(ended_at, CURRENT_TIMESTAMP),
                        archived_at = COALESCE(archived_at, CURRENT_TIMESTAMP)
                    WHERE id = :id
                """),
                {"id": session_id, "status": status},
            )
            return (res.rowcount or 0) > 0

    @store_errors("update the conversation")
    def update_session_metadata(self, session_id: str, patch: dict) -> bool:
        """Merge ``patch`` into a session row's ``session_metadata`` (jsonb).

        Backs canonical per-thread SDK identity/model maps. Shallow jsonb
        merge (``||``): existing top-level keys not in ``patch`` are preserved.
        Returns ``False`` when the row doesn't exist.
        """
        if not session_id or not patch:
            return False
        with self._backend.engine.begin() as conn:
            res = conn.execute(
                text("""
                    UPDATE sessions
                    SET session_metadata =
                        COALESCE(session_metadata, '{}'::jsonb) || CAST(:patch AS jsonb)
                    WHERE id = :id
                """),
                {"id": session_id, "patch": json.dumps(patch)},
            )
            return (res.rowcount or 0) > 0

    @store_errors("update the conversation")
    def release_agent_sessions(self, key_name: str, session_keys: list[str],
                               archived_days: int) -> int:
        """Detach archived threads, of every bot, from provider transcripts
        that retention is about to delete (TASK-3869).

        A thread left pointing at a deleted transcript reopens blank, because
        the app thinks it can resume. Without the key it is seeded from its own
        history instead. One statement decides, so a thread reopened meanwhile,
        even if it was archived again since, keeps its key. The old key is
        noted: a turn already queued may still resume it, so its files must
        outlive that turn. Side chats and private threads are never released: they
        resume without becoming active.
        """
        with self._backend.engine.begin() as conn:
            res = conn.execute(
                text("""
                    UPDATE sessions
                    SET session_metadata = (session_metadata
                            #- ARRAY['agent_session_key_places', CAST(:name AS text)]) || jsonb_build_object(
                        'agent_session_keys',
                            (session_metadata->'agent_session_keys') - CAST(:name AS text),
                        'agent_session_key_models',
                            COALESCE(session_metadata->'agent_session_key_models', '{}'::jsonb)
                                - CAST(:name AS text),
                        'agent_session_released', jsonb_build_object(
                            'key', session_metadata->'agent_session_keys'->CAST(:name AS text),
                            'at', CURRENT_TIMESTAMP))
                    WHERE session_metadata->'agent_session_keys'->>CAST(:name AS text) = ANY(:keys)
                      AND status <> 'active'
                      AND archived_at < LOCALTIMESTAMP - make_interval(days => :days)
                      AND session_metadata->>'side_of' IS NULL
                      AND NOT COALESCE(is_private, FALSE)
                """),
                {"name": key_name, "keys": session_keys, "days": archived_days},
            )
            return res.rowcount or 0

    def add_message(
        self,
        role: str,
        content: str,
        timestamp: float | None = None,
        message_id: str | None = None,
        attachments: list[dict] | None = None,
        reasoning: str | None = None,
        session_id: str | None = None,
        author: AuthorReference | None = None,
    ) -> str:
        """Store one message on its thread and return the message ID.

        ``session_id`` (TASK-251): explicit thread override for
        continue-old-thread turns — when set, the row lands on THAT thread
        instead of the active one. None = the active thread. Either way the
        write itself checks that the thread is this manager's bot's, and its
        user's when it has one, and that a reused ``message_id`` is already on
        that thread; it raises ``SessionOwnerDenied`` otherwise.
        A failed lookup of the active thread raises: no read of that user's
        history would ever show a row without a thread.

        A ``system`` author must be one of the app's own (TASK-1807).
        """
        if author is not None and author.entity_type == "system":
            author = require_system_author(author)
        self.ensure_schema()
        mid = (str(message_id).strip() if message_id else "") or str(uuid.uuid4())
        ts = timestamp or datetime.now(timezone.utc).timestamp()

        # EPIC TASK-217 / TASK-357: the backend now RAISES on a failed INSERT
        # (it no longer swallows + returns None). We deliberately do NOT wrap
        # this in try/except: the exception propagates so `mid` is returned
        # ONLY when the row actually committed. Previously this returned `mid`
        # unconditionally, handing the caller a valid-looking id for a row that
        # never persisted (the silent-swallow / orphan-turn_logs bug).
        target_session = session_id or self.get_or_create_active_session()
        owner = SessionOwnerConstraint(
            session_id=target_session, bot_id=self.bot_id, user_id=self.user_id,
            require_user=self.user_id is not None,
        )
        self._backend.add_message(
            message_id=mid,
            role=role,
            content=content,
            timestamp=ts,
            session_id=target_session,
            attachments=attachments,
            reasoning=reasoning,
            author=author,
            session_owner=owner,
        )
        self.last_write_session_id = target_session

        # TASK-2064: a generated title from the first user message, in the
        # background. Cosmetic: never raises or slows the write.
        if role == "user" and target_session:
            try:
                from ..sessions.generated_title import schedule_session_title

                schedule_session_title(
                    self._backend.engine, session_id=target_session,
                    bot_id=self.bot_id, user_id=self.user_id,
                    message_id=mid, content=content,
                )
            except Exception as e:
                logger.warning("session title hook failed (%s)", type(e).__name__)

        return mid
    
    def get_dreams(self, *, user_id: str, session_ids: list[str] | None = None) -> list:
        """The bot's newest dreams with this user, for a prompt (``memory.dreams.for_context``)."""
        from . import dreams

        with self._backend.engine.connect() as conn:
            return dreams.for_context(conn, self.bot_id, user_id, session_ids=session_ids)

    def has_dream(self, *, user_id: str) -> bool:
        from . import dreams

        with self._backend.engine.connect() as conn:
            return dreams.any_dream(conn, self.bot_id, user_id)

    def get_messages_for_summary(self, summary_id: str, *, user_id: str | None = None) -> list:
        """Get the original raw messages that a summary covers.

        Exact source IDs win over timestamps. Legacy ranges require explicit
        bounds AND durable session provenance; missing or malformed provenance
        never widens into a guess around the summary's timestamp.
        """
        import math

        from ..models.message import Message

        owner = self.user_id if user_id is None else user_id
        if owner is not None and not owner.strip():
            return []
        table = self._backend._messages_table_name
        with self._backend.engine.connect() as conn:
            sql = text(f"""
                SELECT id, session_id, summary_metadata
                FROM {table}
                WHERE id = :id AND role = 'summary'
            """)
            row = conn.execute(sql, {"id": summary_id}).fetchone()
            if not row:
                return []

            meta = row.summary_metadata or {}
            if not isinstance(meta, dict):
                return []
            session_ids = [row.session_id] if row.session_id else meta.get("source_session_ids")
            if not isinstance(session_ids, list) or not session_ids or any(
                not isinstance(ident, str) or not ident.strip() for ident in session_ids
            ):
                return []
            session_ids = list(dict.fromkeys(session_ids))
            params = {"sessions": session_ids, "bot": self.bot_id, "owner": owner}
            # Authorize the summary's complete owning-session provenance before
            # reading children. A foreign summary is denied as a whole.
            owned = conn.execute(text("""
                SELECT id FROM sessions
                WHERE id = ANY(:sessions) AND bot_id = :bot
                  AND (:owner IS NULL OR user_id = :owner)
            """), params).scalars().all()
            if set(owned) != set(session_ids):
                return []

            if "message_ids" in meta:
                source_ids = meta["message_ids"]
                if not isinstance(source_ids, list) or not source_ids or any(
                    not isinstance(ident, str) or not ident.strip() for ident in source_ids
                ):
                    return []
                source_clause = "m.id = ANY(:source_ids)"
                params["source_ids"] = list(dict.fromkeys(source_ids))
            else:
                start = meta.get("session_start", meta.get("start_timestamp"))
                end = meta.get("session_end", meta.get("end_timestamp"))
                if isinstance(start, bool) or isinstance(end, bool):
                    return []
                try:
                    start, end = float(start), float(end)
                except (TypeError, ValueError, OverflowError):
                    return []
                if not math.isfinite(start) or not math.isfinite(end) or start > end:
                    return []
                source_clause = "m.timestamp >= :start AND m.timestamp <= :end"
                params.update(start=start, end=end)

            # Recheck session ownership at the final read as well. Session IDs
            # come from the summary, not a time-adjacent in-memory transcript.
            msgs_sql = text(f"""
                SELECT m.id, m.role, m.content, m.timestamp, m.session_id,
                       m.author_entity_type, m.author_entity_id
                FROM {table} m JOIN sessions s ON s.id = m.session_id
                WHERE m.role IN ('user', 'assistant')
                  AND m.session_id = ANY(:sessions) AND {source_clause}
                  AND s.bot_id = :bot AND (:owner IS NULL OR s.user_id = :owner)
                ORDER BY m.timestamp ASC, m.id ASC
            """)
            rows = conn.execute(msgs_sql, params).fetchall()
            return [
                Message(role=r.role, content=r.content, timestamp=r.timestamp, db_id=r.id,
                        session_id=r.session_id, author_entity_type=r.author_entity_type,
                        author_entity_id=r.author_entity_id)
                for r in rows
            ]
