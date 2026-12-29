"""Cross-bot discovery and search for the storage facade.

Every aggregate call runs under a ``BotAccess``: the caller's bound access, or
a fresh no-caller policy read (TASK-1323). There is no exclusion-list path, so
a policy or backend failure raises :class:`BotAccessError` instead of
returning ``[]`` or an unrestricted result.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING, Any

from llm_bawt.bot_access import BotAccess, BotAccessError, BotPolicyResolver
from llm_bawt.bot_access.context import current_bot_access
from llm_bawt.message_authorship import AuthorReference

if TYPE_CHECKING:
    from .storage import MemoryStorage

# Preserve the original logging namespace for existing filters and diagnostics.
logger = logging.getLogger("llm_bawt.memory.storage")


def _operator_author(row: dict[str, Any], source: str) -> AuthorReference:
    """Map an operator row's authoritative ``author_class`` to its author.

    ``bot``: the conversation's own bot (``source``, canonical slug); legacy
    when the row carries no author pair. ``user`` / ``delivery``: the stored
    id, which the rule already matched. ``app``: one of the app's own authors.
    Anything else is Unknown.
    """
    author_class = row.get("author_class")
    stored_id = row.get("author_entity_id")
    if author_class == "bot":
        reference = AuthorReference.bot(source)
        return reference if stored_id else AuthorReference("bot", reference.entity_id, "legacy")
    if author_class == "user" and stored_id:
        return AuthorReference.user(stored_id)
    if author_class == "delivery" and stored_id:
        return AuthorReference.bot(stored_id)
    if author_class == "app" and stored_id:
        return AuthorReference.system(stored_id)
    return AuthorReference.unknown()


def _with_row_status(envelope: dict[str, Any], reference: AuthorReference) -> dict[str, Any]:
    """Presentation is keyed by identity, so one bot's canonical and legacy
    rows share an envelope; keep each row's own status. A missing entity
    stays ``unknown``."""
    if envelope.get("status") == "unknown":
        return dict(envelope)
    return {**envelope, "status": reference.status}


class HistorySearch:
    """Message search across every bot the caller may read."""

    def __init__(self, storage: MemoryStorage) -> None:
        self._storage = storage

    async def _aggregate_access(self) -> BotAccess:
        """The bound caller's access, else a fresh no-caller policy read.

        Guarded MCP tools and the embedded client always bind one; the
        fallback serves direct in-process callers. Never a cached or
        best-effort list: a failed read raises ``policy_unavailable``.
        """
        access = current_bot_access()
        if access is not None:
            return access
        try:
            engine = self._storage.require_engine()
        except Exception:
            raise BotAccessError("source_unavailable") from None
        return await BotPolicyResolver(engine).resolve(None)

    async def search_all_messages(
        self,
        query: str,
        n_results: int = 10,
        role_filter: str | None = None,
        sort_by: str = "relevance",
        since: float | None = None,
        until: float | None = None,
        bot_id: str | None = None,
    ) -> list[dict[str, Any]]:
        """Full-text search across ALL bots' message histories.

        One query against the partitioned ``messages`` parent (TASK-571) so a
        single question like *"who was working on the stop button?"* returns
        ranked results from all bots in one call. A ``bot_id`` filter prunes
        to that bot's partition; the unfiltered form scans all partitions.

        Parameters drive the Spotlight modal's facet controls:

        * ``sort_by`` — ``"relevance"`` (default; rank then timestamp) or
          ``"recent"`` (timestamp only, ignores rank). The Spotlight UI
          exposes both for cases where the most-relevant doc is two months
          old and the user actually wants the latest match.
        * ``since`` / ``until`` — Unix seconds. Inclusive bounds; either can
          be omitted. Used by the time-range chips (24h / 7d / 30d / all).
        * ``bot_id`` — restrict to a single bot's history.  Omit to search
          all bots in scope. A bot outside the scope raises ``access_denied``.

        Each returned row also carries a ``total`` field (window COUNT(*)
        over the unbounded result set) so the UI can render "showing N of M
        matches" without a second roundtrip. ``total`` is identical on
        every row; callers can read it from the first row and ignore the
        rest. Empty result → no rows → caller should treat as ``total=0``.
        A failed search raises ``source_unavailable``; ``[]`` always means
        no match.
        """
        from llm_bawt.retrieval.ranked import CallerMessageScope, CrossBotMessageSearcher

        scope = (await self._aggregate_access()).aggregate_scope(bot_id or None)
        try:
            searcher = CrossBotMessageSearcher(
                self._storage.require_engine(),
                lambda rows, source: self._storage.hydrate_message_authors(rows, bot_id=source),
            )
            return await asyncio.to_thread(
                searcher.search,
                query,
                CallerMessageScope(scope.partitions),
                n_results=n_results,
                role_filter=role_filter,
                sort_by=sort_by,
                since=since,
                until=until,
            )
        except Exception as e:
            logger.error("search_all_messages failed: %s", e)
            raise BotAccessError("source_unavailable") from None

    async def search_messages_operator(
        self,
        query: str,
        *,
        mode: str = "fts",
        author: AuthorReference | None = None,
        in_bot: str | None = None,
        user_id: str | None = None,
        n_results: int = 10,
        role_filter: str | None = None,
        sort_by: str = "relevance",
        since: float | None = None,
        until: float | None = None,
    ) -> list[dict[str, Any]]:
        """Operator (Spotlight/REST) cross-bot search with ``from:``/``in:`` (TASK-1301).

        ``user_id`` keeps it to that person's own conversations.

        Membership comes from a fresh positive policy read; a policy or
        backend failure raises :class:`BotAccessError` instead of returning an
        empty or unrestricted result. Rows carry ``author_class``.

        ``mode="fts"`` matches as every message search does
        (:mod:`llm_bawt.retrieval.query`): words by stem with stop-words
        dropped; identifiers (``TASK-241``, ``snake_case``, paths, SHAs) and
        quoted text as substrings. ``mode="trgm"`` treats content as a flat
        character sequence: ``ILIKE`` substring match ranked by trigram
        similarity, backed by the per-partition ``gin_trgm_ops`` indexes, so
        the query matches literally or not.
        """
        from llm_bawt.bot_access import BotPolicyResolver
        from llm_bawt.retrieval.ranked import (
            CrossBotMessageSearcher,
            OperatorMessageScope,
        )

        try:
            engine = self._storage.require_engine()
            access = await BotPolicyResolver(engine).resolve(None)
            scope = OperatorMessageScope.from_access(access, author=author, in_bot=in_bot, user_id=user_id)
            searcher = CrossBotMessageSearcher(engine, self._hydrate_operator_authors)
            return await asyncio.to_thread(
                searcher.search,
                query,
                scope,
                mode="trgm" if mode == "trgm" else "fts",
                n_results=n_results,
                role_filter=role_filter,
                sort_by=sort_by,
                since=since,
                until=until,
            )
        except BotAccessError:
            raise
        except Exception as e:
            logger.error("search_messages_operator failed: %s", e)
            raise BotAccessError("source_unavailable") from None

    def _hydrate_operator_authors(
        self, rows: list[dict[str, Any]], source: str
    ) -> list[dict[str, Any]]:
        """Display envelopes derived only from the SQL ``author_class``.

        :class:`EffectiveAuthorRule` already decided who wrote each row, so
        the identity comes from that decision, not from LegacyAuthorResolver:
        legacy hydration would re-guess (a delivery record can reattribute a
        blank assistant row) or raise on a partial pair and fail the whole
        result set. Presentation only adds name, color and avatar.
        """
        from llm_bawt.entity_presentation import EntityPresentationResolver

        references = [_operator_author(row, source) for row in rows]
        presentation = EntityPresentationResolver(
            self._storage.require_engine()
        ).resolve_many_safe(references)
        return [
            {**row, "author": _with_row_status(presentation[(ref.entity_type, ref.entity_id)], ref)}
            for row, ref in zip(rows, references, strict=True)
        ]
