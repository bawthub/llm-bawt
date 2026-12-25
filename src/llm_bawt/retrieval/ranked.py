"""Ranked message lists: ``messages_search_all`` and the app's own search.

One statement serves both; a scope says which rows it may read. Words and exact
tokens match as in :mod:`llm_bawt.retrieval.query`: any match counts, a message
holding more exact tokens ranks higher.

Search rows are fully materialized before author enrichment starts.  Keeping
those phases separate is an important lock-safety invariant: enrichment may
need additional database connections and must never run while the search
connection still owns an open read transaction.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from sqlalchemy import text
from sqlalchemy.engine import Engine

from llm_bawt.bot_access import BotAccess, BotAccessError, PartitionScope
from llm_bawt.memory.dreams import CONTEXT_MARK, VISIBLE
from llm_bawt.memory.read_scope import OPERATOR_FROM, OPERATOR_WHERE, not_private_sql
from llm_bawt.message_authorship import AuthorReference, not_setup_orientation_sql

from .query import (
    MAX_QUERY_CHARS, STOP_WORDS, any_of, like_pattern, literal_param, literal_sql, parse,
)

AuthorHydrator = Callable[[list[dict[str, Any]], str], list[dict[str, Any]]]
MAX_RANKED_WORDS = 32


def match_any(query: str) -> tuple[str, str, dict[str, Any]] | None:
    """``(condition, rank, params)`` for any word or exact token of ``query``."""
    parsed = parse(query[:MAX_QUERY_CHARS], max_words=MAX_QUERY_CHARS)
    literals = [literal_sql(f"exact_{i}", token) for i, token in enumerate(parsed.exact)]
    params: dict[str, Any] = {f"exact_{i}": literal_param(token) for i, token in enumerate(parsed.exact)}
    asked = list(dict.fromkeys(word.lower() for word in parsed.words))
    words = [*parsed.short, *(word for word in asked if word not in STOP_WORDS)][:MAX_RANKED_WORDS]
    if not (literals or words):
        words = asked[:3]  # only common words: better searched than refused
    conditions = list(literals)
    ranks = [f"({literal})::int" for literal in literals]
    if words:
        params["words"] = any_of(words)
        conditions.append("m.content_tsv @@ to_tsquery('english', :words)")
        ranks.append("ts_rank(m.content_tsv, to_tsquery('english', :words))")
    if not conditions:
        return None
    return "(" + " OR ".join(conditions) + ")", "(" + " + ".join(ranks) + ")", params


def match_substring(query: str) -> tuple[str, str, dict[str, Any]]:
    """The whole query as one substring."""
    return ("m.content ILIKE :substring", "similarity(m.content, :query)",
            {"substring": like_pattern(query), "query": query})


def dream_search(
    partitions: tuple[tuple[str, str], ...], matched: tuple[str, str, dict[str, Any]] | None, *,
    limit: int, user_id: str | None = None, since: float | None = None, until: float | None = None,
    newest: bool = False,
) -> tuple[str, dict[str, Any]] | None:
    """``(statement, params)`` for the dreams a message search also found (TASK-4061).

    ``partitions`` are the searcher's own ``(bot_id, partition)`` pairs, so a
    dream is reachable exactly where that bot's messages are. The mark is part
    of the text, so the word "dream" finds them and no result lacks it.
    """
    if matched is None or not partitions:
        return None
    condition, rank, params = matched
    return f"""
        SELECT m.id, m.source, m.session_id, m.anchor_message_id, m.timestamp, m.content, {rank} AS rank, COUNT(*) OVER () AS total FROM (
            SELECT d.id, p.bot_id AS source, d.session_id, d.anchor_message_id,
                   d.dreamed_at AS timestamp, :mark || E'\\n' || d.content AS content,
                   to_tsvector('english', 'dream ' || d.content) AS content_tsv
            {VISIBLE}
        ) m
        WHERE {condition}
          AND (CAST(:since AS double precision) IS NULL OR m.timestamp >= :since)
          AND (CAST(:until AS double precision) IS NULL OR m.timestamp <= :until)
        ORDER BY {"m.timestamp DESC" if newest else "rank DESC, m.timestamp DESC"}
        LIMIT :dream_limit
    """, {**params, "bots": [bot for bot, _ in partitions], "partitions": [part for _, part in partitions],
          "user": user_id, "mark": CONTEXT_MARK, "since": since, "until": until, "dream_limit": limit}


@dataclass(frozen=True)
class CallerMessageScope:
    """A tool caller's search over exactly ``partitions`` (from its ``BotAccess``).

    There is no unscoped form: no partitions means nothing is searched.
    """

    partitions: tuple[PartitionScope, ...]

    extra: ClassVar[tuple[str, ...]] = ()
    filtered: ClassVar[bool] = False
    source_sql: ClassVar[str] = f"""
        FROM messages m
        JOIN unnest(CAST(:bots AS text[]), CAST(:partitions AS text[]))
             AS p(bot_id, partition) ON m.bot_id = p.partition
        WHERE m.bot_id = ANY(CAST(:partitions AS text[]))
          AND {not_private_sql('m.session_id')}"""

    @property
    def params(self) -> dict[str, Any]:
        return {"bots": [p.bot_id for p in self.partitions],
                "partitions": [p.partition for p in self.partitions]}


@dataclass(frozen=True)
class OperatorMessageScope:
    """Operator (Spotlight/REST) search over positive public partitions (TASK-1301).

    Built from a fresh, fail-closed ``BotAccess`` with no trusted caller, so
    membership is the live public set, never an exclusion list. Every row is
    classified by ``EffectiveAuthorRule.operator_case()``; an ``author``
    filter narrows on that same computed class in WHERE, before the window
    count and LIMIT. Unfiltered searches add no session, user or status
    eligibility predicates; they search public partitions' displayable rows,
    leaving out private sessions.
    """

    partitions: tuple[PartitionScope, ...]
    public_authors: frozenset[str]
    author: AuthorReference | None = None
    in_bot: str | None = None
    # Only this person's sessions; None searches everyone's.
    user_id: str | None = None

    extra: ClassVar[tuple[str, ...]] = ("author_class",)

    @property
    def filtered(self) -> bool:
        """Whether a filter alone may drive a search with no query text."""
        return self.author is not None or self.in_bot is not None

    @classmethod
    def from_access(
        cls,
        access: BotAccess,
        *,
        author: AuthorReference | None = None,
        in_bot: str | None = None,
        user_id: str | None = None,
    ) -> OperatorMessageScope:
        if access.caller is not None:
            # Operator search is not a trusted-caller surface; callers with an
            # identity use the scoped MCP path and its CallerScope semantics.
            raise BotAccessError("caller_unavailable")
        try:
            scope = access.aggregate_scope(in_bot)
        except BotAccessError as exc:
            if exc.code != "access_denied":
                raise
            # Unknown, private and no_global_search bots read as an ordinary empty match.
            return cls((), access.searchable_bots, author, in_bot, user_id)
        return cls(scope.partitions, scope.public_authors, author, in_bot, user_id)

    @property
    def params(self) -> dict[str, Any]:
        params: dict[str, Any] = {
            "op_bots": [p.bot_id for p in self.partitions],
            "op_partitions": [p.partition for p in self.partitions],
            "authority_authors": sorted(self.public_authors),
        }
        if self.author is not None:
            params["author_id"] = self.author.entity_id
        if self.user_id is not None:
            params["op_user"] = self.user_id
        return params

    @property
    def source_sql(self) -> str:
        owner = "" if self.user_id is None else "AND s.bot_id = p.bot_id AND s.user_id = :op_user"
        return f"""{OPERATOR_FROM}
            WHERE {OPERATOR_WHERE} AND {not_setup_orientation_sql('m')} {self._author_clause} {owner}"""

    @property
    def _author_clause(self) -> str:
        if self.author is None:
            return ""
        if self.author.entity_type == "user":
            return "AND c.author_class = 'user' AND m.author_entity_id = :author_id"
        return """AND ((c.author_class = 'bot' AND p.bot_id = :author_id)
                    OR (c.author_class = 'delivery' AND m.author_entity_id = :author_id))"""


class CrossBotMessageSearcher:
    """Run aggregate searches without nesting enrichment inside a DB scope."""

    def __init__(self, engine: Engine, hydrate_authors: AuthorHydrator):
        self._engine = engine
        self._hydrate_authors = hydrate_authors

    def search(
        self,
        query: str,
        scope: CallerMessageScope | OperatorMessageScope,
        *,
        mode: Literal["fts", "trgm"] = "fts",
        n_results: int,
        role_filter: str | None,
        sort_by: str,
        since: float | None,
        until: float | None,
    ) -> list[dict[str, Any]]:
        """The best (or, with ``sort_by="recent"``, newest) matches in ``scope``.

        ``mode="trgm"`` takes the whole query as one substring. An empty query
        is valid only with a scope filter; then rows are ordered newest first
        with rank 0 and ``sort_by`` does not apply.
        """
        if not scope.partitions:
            return []
        query = (query or "").strip()
        params: dict[str, Any] = {}
        if not query:
            if not scope.filtered:
                return []
            condition, rank, sort_by = "TRUE", "0.0", "recent"
        elif mode == "trgm":
            condition, rank, params = match_substring(query)
        else:
            matched = match_any(query)
            if matched is None:
                return []
            condition, rank, params = matched
        dreams = None
        # An author or role filter asks for things people said.
        if query and not role_filter and getattr(scope, "author", None) is None:
            dreams = dream_search(
                tuple((p.bot_id, p.partition) for p in scope.partitions), (condition, rank, params),
                limit=n_results, user_id=getattr(scope, "user_id", None), since=since, until=until,
                newest=sort_by == "recent")
        clauses = [condition, "m.role != 'system'"]
        for clause, name, value in (("m.role = :role_filter", "role_filter", role_filter or None),
                                    ("m.timestamp >= :since", "since", since),
                                    ("m.timestamp <= :until", "until", until)):
            if value is not None:
                clauses.append(clause)
                params[name] = value
        columns = "".join(f", c.{name}" for name in scope.extra)
        order = "m.timestamp DESC" if sort_by == "recent" else "rank DESC, m.timestamp DESC"
        statement = text(f"""
            SELECT m.id, m.role, m.content, m.timestamp, m.session_id,
                   m.author_entity_type, m.author_entity_id,
                   p.bot_id AS source{columns},
                   {rank} AS rank,
                   COUNT(*) OVER () AS total
            {scope.source_sql}
              AND {' AND '.join(clauses)}
            ORDER BY {order}
            LIMIT :limit
        """)
        rows = self._execute_then_hydrate(
            statement, {**scope.params, **params, "limit": n_results}, extra=scope.extra)
        if dreams is None:
            return rows
        with self._engine.connect() as conn:
            found = [dict(row) for row in conn.execute(text(dreams[0]), dreams[1]).mappings()]
        if not found:
            return rows
        total = (rows[0]["total"] if rows else 0) + found[0]["total"]
        for dream in found:
            dream["role"] = "dream"
        by_time = (lambda r: r["timestamp"]) if sort_by == "recent" else (lambda r: (r["rank"], r["timestamp"]))
        merged = sorted([*rows, *found], key=by_time, reverse=True)[:n_results]
        return [{**row, "total": total} for row in merged]

    def _execute_then_hydrate(
        self, statement, params: dict[str, Any], *, extra: tuple[str, ...] = (),
    ) -> list[dict[str, Any]]:
        """Materialize rows, close the read transaction, then enrich them."""
        with self._engine.connect() as conn:
            rows = [
                {
                    "id": row.id,
                    "role": row.role,
                    "content": row.content,
                    "timestamp": row.timestamp,
                    "session_id": row.session_id,
                    "author_entity_type": row.author_entity_type,
                    "author_entity_id": row.author_entity_id,
                    "source": row.source,
                    "rank": row.rank,
                    "total": int(row.total),
                    **{name: getattr(row, name) for name in extra},
                }
                for row in conn.execute(statement, params).fetchall()
            ]

        grouped: dict[str, list[dict[str, Any]]] = {}
        order: dict[tuple[str, str], int] = {}
        for index, row in enumerate(rows):
            source = str(row["source"])
            message_id = str(row["id"])
            order[(source, message_id)] = index
            grouped.setdefault(source, []).append(row)

        hydrated: list[dict[str, Any]] = []
        for source, source_rows in grouped.items():
            hydrated.extend(self._hydrate_authors(source_rows, source))
        hydrated.sort(key=lambda row: order[(str(row["source"]), str(row["id"]))])
        return hydrated
