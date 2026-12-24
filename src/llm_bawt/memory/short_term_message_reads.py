"""Read side of the PostgreSQL short-term history manager.

Split out of ``postgresql_short_term.py`` (monolith gate, TASK-1774) so the
message-read queries live in one place. ``PostgreSQLShortTermManager`` mixes
this in; the mixin relies on its ``_backend``, ``bot_id``, ``user_id``,
``_current_session_id`` and ``get_active_session``.
"""

from __future__ import annotations

import time

from sqlalchemy import select, text
from sqlalchemy.orm import Session

from .ownership import not_private_sql


def history_owner_clause(params: dict, *, bot_id: str, user_id: str,
                         include_private: bool = False) -> str:
    """SQL predicate limiting a ``messages_p_<bot>`` read to one user (TASK-1774).

    A bot's partition holds every user's conversations; only the durable
    ``sessions`` row records whose thread a message belongs to. Context reads
    for a request must carry this predicate, or one user's history (raw turns
    and rolling summaries) is served to another. Adds its bind parameters to
    ``params`` and returns the clause. Private sessions are never history
    (TASK-3968); only a delete covers them.
    """
    params["owner_bot"] = bot_id
    params["owner_user"] = user_id
    return (
        "session_id IN (SELECT id FROM sessions"
        " WHERE bot_id = :owner_bot AND user_id = :owner_user"
        + (")" if include_private else " AND NOT COALESCE(is_private, FALSE))")
    )


def newest_summaries_sql(
    table: str, where: str, params: dict, *, limit: int | None, thread_id: str | None,
) -> str:
    """``where`` narrowed to the newest ``limit`` summaries, plus every one of
    ``thread_id``'s own: a prompt never drops those by count (TASK-3189).
    No limit reads them all."""
    if limit is None or limit < 0:
        return where
    params["summary_limit"] = limit
    newest = (f"id IN (SELECT id FROM {table} WHERE {where}"
              " ORDER BY timestamp DESC, id DESC LIMIT :summary_limit)")
    if not thread_id:
        return f"{where} AND {newest}"
    params["thread_id"] = thread_id
    return f"{where} AND (session_id = :thread_id OR {newest})"


class ShortTermMessageReadsMixin:
    def _with_captions(self, messages):
        """Append stored image captions to the read's messages (TASK-3611)."""
        if messages:
            from .image_captions import append_captions

            append_captions(messages, self._backend.engine, self._backend._messages_table_name)
        return messages

    """Message reads for ``PostgreSQLShortTermManager``."""

    def latest_conversation_rows(self, *, user_id: str, limit: int = 2) -> list:
        """Newest user/assistant rows for this bot and user, newest last.

        Reads every stored turn (summarized or not, any thread), so the
        time-gap note (TASK-2722) never depends on the loaded context window.
        """
        from types import SimpleNamespace

        params: dict = {"lim": int(limit)}
        owner = history_owner_clause(params, bot_id=self.bot_id, user_id=user_id)
        with self._backend.engine.connect() as conn:
            rows = conn.execute(
                text(f"""
                    SELECT role, timestamp
                    FROM {self._backend._messages_table_name}
                    WHERE role IN ('user', 'assistant') AND {owner}
                    ORDER BY timestamp DESC, id DESC
                    LIMIT :lim
                """),
                params,
            ).fetchall()
        return [SimpleNamespace(role=r.role, timestamp=r.timestamp) for r in reversed(rows)]

    def load_fork_scoped(
        self, *, session_id: str, parent_session_id: str, at_message_id: str,
        user_id: str | None = None,
    ) -> list | None:
        """A forked thread's pool (TASK-259): see ``memory.fork_history``.

        Both threads must belong to ``user_id``; returns None when the parent
        or the fork message can't be found.
        """
        from ..models.message import Message
        from .fork_history import compose_fork_chain, forked_from_of

        owner = user_id if user_id is not None else self.user_id
        if not (session_id and parent_session_id and at_message_id and owner):
            return None

        def _read(clauses: list[str], params: dict) -> list:
            params = dict(params)
            clauses = clauses + [
                history_owner_clause(params, bot_id=self.bot_id, user_id=owner)
            ]
            with self._backend.engine.connect() as conn:
                rows = conn.execute(
                    text(f"""
                        SELECT id, role, content, timestamp, session_id,
                               author_entity_type, author_entity_id, summary_metadata->'session_start' AS summary_start
                        FROM {self._backend._messages_table_name}
                        WHERE {' AND '.join(clauses)}
                        ORDER BY timestamp ASC
                    """),
                    params,
                ).fetchall()
            return [
                Message(
                    role=r.role, content=r.content, timestamp=r.timestamp or 0.0,
                    db_id=r.id, session_id=r.session_id,
                    author_entity_type=r.author_entity_type,
                    author_entity_id=r.author_entity_id,
                    summary_start=getattr(r, "summary_start", None),
                )
                for r in rows
            ]

        def _thread(sid: str) -> list:
            return _read(["role <> 'summary'", "session_id = :sid"], {"sid": sid})

        def _fork_of(sid: str) -> dict | None:
            return forked_from_of(
                self.get_session(sid, bot_id=self.bot_id, user_id=owner)
            )

        return self._with_captions(compose_fork_chain(
            _thread(session_id), _read(["role = 'summary'"], {}),
            session_id=session_id,
            fork_from={"session_id": parent_session_id, "at_message_id": at_message_id},
            read_rows=_thread, fork_of=_fork_of,
        ))

    def load_session_scoped(
        self,
        since_minutes: int | None = None,
        session_id: str | None = None,
        *,
        user_id: str | None = None,
        summary_limit: int | None = None,
    ) -> list | None:
        """Session-scoped history read (TASK-251) — direct-manager twin of the
        MCP adapter's ``load_session_scoped`` so embedded mode (no MCP server)
        supports explicit-thread context too.

        One thread's raw bubbles (role <> 'summary', not yet summarized)
        composed with the bot's rolling summary husks, chronological. When
        ``session_id`` is None resolves the active thread; returns None when
        no thread can be resolved (caller falls back to the continuous load).

        ``user_id`` (TASK-1774, default: this manager's user) scopes both the
        thread and the summaries to that user's sessions, so a session id
        belonging to someone else yields no rows.

        ``summary_limit`` reads only the newest N summaries and this thread's
        own; ``None`` reads all.
        """
        from ..models.message import Message

        owner = user_id if user_id is not None else self.user_id
        if not session_id:
            active = self.get_active_session(bot_id=self.bot_id, user_id=owner)
            if not active or not active.get("id"):
                return None
            session_id = active["id"]

        params: dict = {"session_id": session_id}
        raw_clauses = [
            "role <> 'summary'",
            "session_id = :session_id",
            "(summarized IS NULL OR summarized = FALSE)",
        ]
        if since_minutes is not None and since_minutes >= 0:
            # NOTE: legacy naming — value is seconds (matches get_messages).
            params["cutoff"] = time.time() - since_minutes
            raw_clauses.append("timestamp >= :cutoff")
        summary_params: dict = {}
        summary_clauses = ["role = 'summary'"]
        if owner is not None:
            raw_clauses.append(
                history_owner_clause(params, bot_id=self.bot_id, user_id=owner)
            )
            summary_clauses.append(
                history_owner_clause(summary_params, bot_id=self.bot_id, user_id=owner)
            )
        else:
            raw_clauses.append(not_private_sql())
            summary_clauses.append(not_private_sql())

        summary_where = newest_summaries_sql(
            self._backend._messages_table_name, " AND ".join(summary_clauses), summary_params,
            limit=summary_limit, thread_id=session_id,
        )

        with self._backend.engine.connect() as conn:
            raw_rows = conn.execute(
                text(f"""
                    SELECT id, role, content, timestamp, session_id,
                           author_entity_type, author_entity_id, summary_metadata->'session_start' AS summary_start
                    FROM {self._backend._messages_table_name}
                    WHERE {' AND '.join(raw_clauses)}
                    ORDER BY timestamp ASC
                """),
                params,
            ).fetchall()
            summary_rows = conn.execute(
                text(f"""
                    SELECT id, role, content, timestamp, session_id,
                           author_entity_type, author_entity_id, summary_metadata->'session_start' AS summary_start
                    FROM {self._backend._messages_table_name}
                    WHERE {summary_where}
                    ORDER BY timestamp ASC
                """),
                summary_params,
            ).fetchall()

        merged = [
            Message(
                role=r.role,
                content=r.content,
                timestamp=r.timestamp or 0.0,
                db_id=r.id,
                session_id=r.session_id,
                author_entity_type=r.author_entity_type,
                author_entity_id=r.author_entity_id,
                summary_start=getattr(r, "summary_start", None),
            )
            for r in (list(raw_rows) + list(summary_rows))
        ]
        merged.sort(key=lambda m: m.timestamp or 0.0)
        return self._with_captions(merged)

    def get_recent_messages(self, limit: int = 20) -> list[dict]:
        """Get recent messages regardless of session (for context building)."""
        with Session(self._backend.engine) as session:
            stmt = (
                select(self._backend.messages_table)
                .order_by(self._backend.messages_table.c.timestamp.desc())
                .limit(limit)
            )
            rows = session.execute(stmt).fetchall()
            
            return [
                {
                    "id": row.id,
                    "role": row.role,
                    "content": row.content,
                    "timestamp": row.timestamp,
                    "session_id": row.session_id,
                }
                for row in reversed(rows)
            ]
    def get_context_window(
        self,
        *,
        token_budget: int,
        summary_limit: int,
        user_id: str | None = None,
        min_rows: int = 4,
        page_size: int = 50,
    ) -> list:
        """Newest slice of ``get_messages()`` that a budgeted seed can use (TASK-2395).

        Returns the same rows ``get_messages()`` would, restricted to:
        - the newest ``summary_limit`` summaries (the assembler keeps at most
          ``summary_count`` of them, newest last), and
        - unsummarized non-system rows newest-first until they exceed
          ``token_budget`` by the assembler's own estimate and the newest user
          row has been read. ``token_budget`` is the raw cap the assembler
          applies (``history_tokens`` bounded by the physical budget). The row
          that crosses it is included, and the newest complete turn is always
          read, so the newest-turn floor and degrade decisions see exactly what
          they would see in the full list.
        System rows are not read: this window only feeds seed assembly, which
        drops them (agents carry their own system prompt). When fewer than
        ``min_rows`` rows result, up to ``min_rows`` of the full read's other
        rows are added, so small-history checks (cold-start priming counts
        ``<= 3``) see the full read's count without an unbounded read.

        Order and ties match ``get_messages()``: ``timestamp, id`` ascending.
        """
        from ..models.message import Message
        from ..utils.token_estimate import estimate_message_tokens

        params: dict = {}
        owner = (
            history_owner_clause(params, bot_id=self.bot_id, user_id=user_id)
            if user_id is not None
            else not_private_sql()
        )
        owner_sql = f" AND {owner}"
        cols = (
            "id, role, content, timestamp, session_id,"
            " author_entity_type, author_entity_id, summary_metadata->'session_start' AS summary_start"
        )
        table = self._backend._messages_table_name
        rows: list = []
        # One REPEATABLE READ snapshot for the summary query and every raw
        # page, like the single-statement full read: a summary committed in
        # between can't drop both itself and the rows it replaces, and an
        # insert or delete can't shift later OFFSET pages.
        with self._backend.engine.connect().execution_options(
            isolation_level="REPEATABLE READ",
        ) as conn, conn.begin():
            if summary_limit > 0:
                rows.extend(conn.execute(
                    text(f"""
                        SELECT {cols} FROM {table}
                        WHERE role = 'summary'{owner_sql}
                        ORDER BY timestamp DESC, id DESC
                        LIMIT :summary_limit
                    """),
                    {**params, "summary_limit": summary_limit},
                ).fetchall())
            used = 0
            raw_count = 0
            seen_user = False
            offset = 0
            while True:
                page = conn.execute(
                    text(f"""
                        SELECT {cols} FROM {table}
                        WHERE role NOT IN ('summary', 'system')
                          AND (summarized IS NULL OR summarized = FALSE){owner_sql}
                        ORDER BY timestamp DESC, id DESC
                        LIMIT :page_size OFFSET :offset
                    """),
                    {**params, "page_size": page_size, "offset": offset},
                ).fetchall()
                for row in page:
                    rows.append(row)
                    raw_count += 1
                    used += estimate_message_tokens(row.content or "")
                    seen_user = seen_user or row.role == "user"
                    if used > token_budget and raw_count >= min_rows and seen_user:
                        break
                else:
                    if len(page) == page_size:
                        offset += page_size
                        continue
                break
            if len(rows) < min_rows:
                # The caps above dropped older summaries and every system row.
                # Small-history checks (cold-start priming counts ``<= 3``
                # after the prompt is appended) must see the full read's
                # cardinality, so top up with at most ``min_rows`` more of the
                # full read's own rows in this snapshot. The seed assembler
                # drops system rows and keeps only the newest summaries, so
                # these never change the seed.
                seen = [row.id for row in rows]
                top_params = {**params, "need": min_rows - len(rows)}
                skip_sql = ""
                if seen:
                    top_params.update({f"seen_{i}": v for i, v in enumerate(seen)})
                    skip_sql = " AND id NOT IN ({})".format(
                        ", ".join(f":seen_{i}" for i in range(len(seen)))
                    )
                rows.extend(conn.execute(
                    text(f"""
                        SELECT {cols} FROM {table}
                        WHERE (role = 'summary'
                               OR summarized IS NULL OR summarized = FALSE)
                          {skip_sql}{owner_sql}
                        ORDER BY timestamp DESC, id DESC
                        LIMIT :need
                    """),
                    top_params,
                ).fetchall())

        def order(row):
            # Mirrors ORDER BY timestamp ASC, id ASC (NULL timestamps last).
            return (row.timestamp is None, row.timestamp or 0.0, row.id or "")

        return self._with_captions([
            Message(
                role=row.role,
                content=row.content,
                timestamp=row.timestamp,
                db_id=row.id,
                session_id=row.session_id,
                author_entity_type=row.author_entity_type,
                author_entity_id=row.author_entity_id,
                summary_start=getattr(row, "summary_start", None),
            )
            for row in sorted(rows, key=order)
        ])

    def count(self) -> int:
        """Count messages in current session."""
        with Session(self._backend.engine) as session:
            from sqlalchemy import func
            stmt = (
                select(func.count())
                .select_from(self._backend.messages_table)
                .where(self._backend.messages_table.c.session_id == self._current_session_id)
            )
            return session.execute(stmt).scalar() or 0

    def get_messages(
        self,
        since_minutes: int | None = None,
        include_summaries: bool = True,
        *,
        user_id: str | None = None,
    ) -> list:
        """Get messages with smart summary filtering.

        When include_summaries is True (default), returns:
        - All summary rows (role='summary')
        - All unsummarized user/assistant/system messages
        - Excludes messages with summarized=TRUE (their content is in a summary)

        This prevents double-loading: raw messages that have been summarized
        won't appear alongside their summaries.

        Args:
            since_minutes: If provided, only return messages from the last N seconds.
                          When None, returns all messages (token budget handles windowing).
            include_summaries: If True, include summary rows and exclude summarized messages.
            user_id: TASK-1774 — when given, only that user's sessions (raw
                rows and summaries). ``None`` reads the whole bot partition;
                request context assembly never passes ``None``
                (``HistoryManager.load_history`` fails closed first).

        Returns:
            List of Message objects.
        """
        from ..models.message import Message

        params: dict = {}
        owner = (
            history_owner_clause(params, bot_id=self.bot_id, user_id=user_id)
            if user_id is not None
            else not_private_sql()
        )
        with self._backend.engine.connect() as conn:
            if include_summaries:
                # Smart filtering: summaries + unsummarized messages
                clauses = [
                    "((role = 'summary') OR"
                    " (role != 'summary' AND (summarized IS NULL OR summarized = FALSE)))"
                ]
                if since_minutes is not None:
                    params["cutoff"] = time.time() - since_minutes
                    clauses.append("(timestamp >= :cutoff OR role = 'summary')")
                clauses.append(owner)
                sql = f"""
                    SELECT id, role, content, timestamp, session_id,
                           author_entity_type, author_entity_id, summary_metadata->'session_start' AS summary_start
                    FROM {self._backend._messages_table_name}
                    WHERE {' AND '.join(clauses)}
                    ORDER BY timestamp ASC, id ASC
                """
                rows = conn.execute(text(sql), params).fetchall()
            else:
                # Raw messages only (no summary filtering)
                stmt = (
                    select(self._backend.messages_table)
                    .order_by(self._backend.messages_table.c.timestamp.asc())
                )

                if since_minutes is not None:
                    cutoff = time.time() - since_minutes
                    stmt = stmt.where(self._backend.messages_table.c.timestamp >= cutoff)
                stmt = stmt.where(text(owner).bindparams(**params))

                rows = conn.execute(stmt).fetchall()

        messages = [
            Message(
                role=row.role,
                content=row.content,
                timestamp=row.timestamp,
                db_id=row.id,
                session_id=row.session_id,
                author_entity_type=row.author_entity_type,
                author_entity_id=row.author_entity_id,
                summary_start=getattr(row, "summary_start", None),
            )
            for row in rows
        ]
        # After the connection is back in the pool: the captions use their own.
        return self._with_captions(messages) if include_summaries else messages
