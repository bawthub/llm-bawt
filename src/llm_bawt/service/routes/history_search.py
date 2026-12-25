"""Cross-bot history search route."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from ..logging import get_service_logger
from ..http_errors import internal_error
from ..schemas import (
    HistorySearchAllMessage,
    HistorySearchAllResponse,
)
from .history_pages import _message_author_payload
from .service_auth import web_user

router = APIRouter()
log = get_service_logger(__name__)


def _parse_author_filter(author: str | None):
    """Split the ``type:id`` wire token once and validate it (TASK-1301 M3).

    A well-formed bot id is a filter, never authorization: membership is
    decided by the live policy inside the search.
    """
    from llm_bawt.message_authorship import normalize_author

    if author is None:
        return None
    entity_type, sep, entity_id = author.partition(":")
    if not sep:
        raise HTTPException(status_code=400, detail="author must be user:<id> or bot:<id>")
    try:
        return normalize_author(entity_type, entity_id)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from None


@router.post(
    "/v1/history/search_all",
    response_model=HistorySearchAllResponse,
    tags=["History"],
)
async def search_all_history(
    query: str = Query(
        "",
        description=(
            "Search query (FTS keywords or substring/literal). May be empty "
            "only when ``author`` or ``in_bot`` is set (newest first)."
        ),
    ),
    limit: int = Query(50, description="Maximum total results across all bots"),
    role_filter: str | None = Query(
        None,
        description="Only include messages with this role (user|assistant). System messages are always excluded.",
    ),
    mode: str = Query(
        "fts",
        description=(
            "Search mode. 'fts' (default) uses Postgres full-text search "
            "with the english config — words stem + drop stop-words; "
            "identifiers (TASK-241, snake_case, paths) and quoted text match "
            "as phrases, hex runs as commit-SHA prefixes; ranked by ts_rank. "
            "'trgm' uses the pg_trgm extension for a literal substring match "
            "against the content, ranked by trigram similarity — best for "
            "fragments FTS can't tokenize (partial words, punctuation runs)."
        ),
    ),
    sort_by: str = Query(
        "relevance",
        description=(
            "Result ordering. 'relevance' (default) sorts by rank (ts_rank "
            "for FTS, similarity for trgm) then timestamp; lets the densest "
            "match win even if it's old. 'recent' sorts by timestamp only — "
            "best when the query is a common token and you want the latest "
            "hit (e.g. '/new' in a chat history)."
        ),
    ),
    since: str | None = Query(
        None,
        description=(
            "Lower-bound (inclusive). Accepts ISO date ('2026-06-01'), "
            "ISO datetime ('2026-06-01T14:30:00'), or Unix seconds (1782857172.0). "
            "Omit for unbounded history."
        ),
    ),
    until: str | None = Query(
        None,
        description=(
            "Upper-bound (inclusive). Same formats as ``since``. Omit for now."
        ),
    ),
    author: str | None = Query(
        None,
        description=(
            "Spotlight ``from:`` filter, ``user:<id>`` or ``bot:<id>``. "
            "Matches the EffectiveAuthorRule class: a user's own messages, or "
            "a public bot's replies and deliveries. Unknown and protected "
            "bots return an ordinary empty result."
        ),
    ),
    in_bot: str | None = Query(
        None,
        description="Spotlight ``in:`` filter: one public bot's history.",
    ),
    signed_in: Annotated[str | None, Depends(web_user)] = None,
):
    """Cross-bot message search. A signed-in person finds only their own conversations.

    Both modes run through
    :meth:`llm_bawt.mcp_server.storage.MemoryStorage.search_messages_operator`
    over the live public partitions (TASK-1301):

    * ``mode=fts`` (default) — words match by stem; identifiers (``TASK-241``,
      ``snake_case``, paths, SHAs) and quoted text match as substrings
      (:mod:`llm_bawt.retrieval.query`). Exact hits rank first, then
      ``ts_rank``.
    * ``mode=trgm`` — pg_trgm substring match (``content ILIKE`` +
      ``similarity()`` rank). Matches the literal query string verbatim.

    ``author`` / ``in_bot`` drive Spotlight's ``from:`` / ``in:`` filters and
    apply before LIMIT and ``total_count``. Each row carries ``author_class``.

    Returns ranked rows with bot attribution so a global search UI can
    render "who said this and when" without N+1 fans-out. First
    HTTP-exposed endpoint of the Spotlight Search project's Messages
    provider.
    """
    from llm_bawt.bot_access import BotAccessError
    from llm_bawt.mcp_server.storage import get_storage
    from llm_bawt.mcp_server.timestamps import parse_timestamp

    try:
        since_ts = parse_timestamp(since)
        until_ts = parse_timestamp(until)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    author_ref = _parse_author_filter(author)
    in_bot = (in_bot or "").strip().lower() or None
    if not query.strip() and author_ref is None and in_bot is None:
        # Deliberate (TASK-1301): an empty query used to return [] silently.
        raise HTTPException(status_code=400, detail="query is required unless author or in_bot is set")

    try:
        # Operator membership is a fresh positive policy read (TASK-1301 M1):
        # public partitions only, fail closed, every row author-classified.
        rows = await get_storage().search_messages_operator(
            query,
            mode=mode,
            author=author_ref,
            in_bot=in_bot,
            user_id=signed_in,
            n_results=limit,
            role_filter=role_filter,
            sort_by=sort_by,
            since=since_ts,
            until=until_ts,
        )
    except BotAccessError as exc:
        log.error(f"Cross-bot history search unavailable: {exc.code}")
        raise HTTPException(status_code=503, detail=exc.code) from None
    except Exception as e:
        raise internal_error(e, "Failed cross-bot history search") from e

    try:
        messages = [
            HistorySearchAllMessage(
                id=str(row.get("id", "")),
                role=str(row.get("role", "")),
                # Dreams open only when clicked, so a hit doesn't show its text.
                content="Had a dream" if row.get("role") == "dream" else str(row.get("content", "")),
                dream_after=row.get("anchor_message_id"),
                timestamp=float(row.get("timestamp", 0.0) or 0.0),
                bot_id=str(row.get("source", "")),
                rank=float(row.get("rank", 0.0) or 0.0),
                author=_message_author_payload(row),
                author_class=row.get("author_class"),
            )
            for row in rows
        ]
        # The storage methods now stamp the unbounded total onto every row
        # via a window COUNT(*). Surface it as `total_count` so the UI can
        # render "showing N of M". Empty result → 0. Read from the first
        # row since the value is the same on all rows.
        unbounded_total = int(rows[0].get("total", 0)) if rows else 0
        return HistorySearchAllResponse(
            query=query,
            messages=messages,
            total_count=unbounded_total,
        )
    except Exception as e:
        raise internal_error(e, "Failed cross-bot history search") from e
