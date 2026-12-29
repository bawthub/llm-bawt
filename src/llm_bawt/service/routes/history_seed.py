"""Agent-session history seed assembly and preview route."""

from fastapi import APIRouter, Query, Request

from ..dependencies import get_service
from ..http_errors import internal_error
from ..logging import get_service_logger
from ..history_seed import build_context_seed
from .bot_visibility import current_view


router = APIRouter()
log = get_service_logger(__name__)
#: How the bot's settings size its seed, an admin's to see. The messages are the person's own.
SIZING = ("binding_limit", "budget", "budget_tokens", "sizing")


@router.get("/v1/history/context-seed", tags=["History"])
def get_context_seed(
    request: Request,
    bot_id: str = Query(..., description="Bot ID to build a session seed for"),
    model: str | None = Query(None, description="Optional model alias for context-window sizing"),
    user_id: str = Query(..., min_length=1, max_length=128, description="Requesting user; the seed is that user's history (TASK-1774)"),
):
    """Return the context payload a chat bot would receive, for seeding a fresh
    Claude Code SDK session (TASK-445). Thin HTTP wrapper over
    ``build_context_seed`` — kept for the bridge's legacy fallback path and any
    external callers.
    """
    service = get_service()
    effective_bot_id = current_view().named(bot_id or service._default_bot)
    from ...model_catalog import ModelResolutionError
    try:
        seed = build_context_seed(bot_id, model, service, user_id=user_id)
    except ModelResolutionError as e:
        # Not a server fault: this bot's model can't be resolved for a seed
        # (e.g. a chat-harness bot whose model falls back to a responses-only
        # endpoint). Return a graceful "not previewable" payload so the
        # context-management UI degrades instead of surfacing a 500. TASK-620.
        log.info(f"Context seed not previewable for {effective_bot_id}: {e}")
        return {
            "bot_id": effective_bot_id,
            "model": model,
            "unavailable": True,
            "reason": str(e),
            "budget_tokens": None,
            "messages": [],
            "stats": {
                "summary_count": 0,
                "message_count": 0,
                "total_count": 0,
                "approx_tokens": 0,
                "oldest_timestamp": None,
                "newest_timestamp": None,
            },
        }
    except Exception as e:
        raise internal_error(e, f"Failed to build context seed for {effective_bot_id}") from e
    # TASK-2892: the working-memory section the next fresh session's prompt
    # carries, from the same render a turn injects. Absent when none applies.
    from ...working_memory.turn import preview_section

    try:
        llm_bawt = service._get_llm_bawt(seed.get("model"), effective_bot_id, user_id)
        engine = service._turn_log_store.engine
        preview = preview_section(engine, llm_bawt, bot_id=effective_bot_id, user_id=user_id)
        # TASK-2985: the fleet (another bot, the shared bridge key) gets a
        # private bot's facts but never its item text.
        from ...working_memory.policy import fleet_reader_refused

        if preview and fleet_reader_refused(
                effective_bot_id, getattr(request.state, "api_principal", None), engine):
            preview = {k: v for k, v in preview.items() if k != "text"}
        seed["working_memory"] = preview
    except Exception:
        log.warning("working memory preview unavailable for %s", effective_bot_id, exc_info=True)
        seed["working_memory"] = None
    return {**seed, **dict.fromkeys(SIZING)} if current_view().limited else seed
