"""History summarization orchestration and summary-management routes."""

from datetime import UTC, datetime
from typing import Annotated

from fastapi import APIRouter, Depends, Query

from ..dependencies import get_service
from ..history_summarizer import build_history_summarizer, invalidate_bot_history, saved_job_settings
from ..http_errors import internal_error
from .bot_visibility import current_view
from .service_auth import change_limited_to, require_mutation_service_token, web_user
from ..schemas import (
    DeleteSummaryResponse,
    ListSummariesResponse,
    SummarizableSession,
    SummarizePreviewResponse,
    SummarizeResponse,
    SummaryInfo,
)

management_router = APIRouter()
delete_router = APIRouter()
# Same switch as history/memory mutations (TASK-2369).
_MUTATION = [Depends(require_mutation_service_token)]


def _build_as_the_job(service, bot_id: str, *, model: str | None = None, **options):
    """A summarizer with the scheduled job's saved settings, so both pick the same sessions."""
    saved = saved_job_settings(service, bot_id)
    return build_history_summarizer(
        service, bot_id, model=model or saved.get("model") or None, overrides=saved, **options)


@management_router.get("/v1/history/summarize/preview", response_model=SummarizePreviewResponse, tags=["History"])
def preview_summarizable_sessions(
    bot_id: str = Query(None, description="Bot ID"),
    signed_in: Annotated[str | None, Depends(web_user)] = None,
):
    """Preview sessions that would be summarized (dry run). A signed-in person sees only their own."""

    service = get_service()
    effective_bot_id = current_view().named(bot_id or service._default_bot)

    try:
        summarizer = _build_as_the_job(service, effective_bot_id, writes=False).summarizer
        sessions = summarizer.preview_summarizable_sessions(user_id=signed_in)

        session_infos = []
        total_messages = 0

        for session in sessions:
            total_messages += session.message_count

            # Get first and last user messages for preview
            user_msgs = [m for m in session.messages if m.get("role") == "user"]
            first_msg = user_msgs[0].get("content", "")[:100] if user_msgs else ""
            last_msg = user_msgs[-1].get("content", "")[:100] if len(user_msgs) > 1 else first_msg

            session_infos.append(SummarizableSession(
                start_timestamp=session.start_timestamp,
                end_timestamp=session.end_timestamp,
                start_time=datetime.fromtimestamp(session.start_timestamp).strftime("%Y-%m-%d %H:%M"),
                end_time=datetime.fromtimestamp(session.end_timestamp).strftime("%H:%M"),
                message_count=session.message_count,
                first_message=first_msg,
                last_message=last_msg,
            ))

        return SummarizePreviewResponse(
            bot_id=effective_bot_id,
            sessions=session_infos,
            total_messages=total_messages,
        )
    except Exception as e:
        raise internal_error(e, "Failed to preview summarizable sessions") from e

@management_router.post("/v1/history/summarize", response_model=SummarizeResponse, tags=["History"],
                        dependencies=_MUTATION)
def summarize_history(
    bot_id: str = Query(None, description="Bot ID"),
    use_heuristic: bool = Query(False, description="Fall back to heuristic if LLM fails"),
    model: str | None = Query(None, description="Optional model alias override"),
):
    """Summarize eligible history sessions."""
    service = get_service()
    effective_bot_id = current_view().named(bot_id or service._default_bot)

    try:
        setup = _build_as_the_job(
            service, effective_bot_id, job="history_summary_rebuild", model=model,
            heuristic_fallback=use_heuristic, batch=True,
            template_on_outage=use_heuristic,
        )
        result = setup.summarizer.summarize_eligible_sessions(
            use_heuristic_fallback=use_heuristic,
            max_tokens_per_chunk=setup.max_chunk_tokens,
        )
        invalidate_bot_history(service, effective_bot_id)

        return SummarizeResponse(
            success=True,
            sessions_summarized=result.get("sessions_summarized", 0),
            messages_summarized=result.get("messages_summarized", 0),
            sessions_targeted=result.get("sessions_targeted"),
            summaries_replaced=result.get("summaries_replaced"),
            errors=result.get("errors", []),
        )
    except Exception as e:
        raise internal_error(e, "Failed to summarize history") from e


@management_router.post("/v1/history/summarize/rebuild", response_model=SummarizeResponse, tags=["History"],
                        dependencies=_MUTATION)
def rebuild_history_summaries(
    bot_id: str = Query(None, description="Bot ID"),
    sessions: int = Query(5, ge=0, le=2000, description="How many recent eligible sessions to rebuild (0 = all eligible)"),
    use_heuristic: bool = Query(False, description="Fall back to heuristic if LLM fails"),
    start_ts: float | None = Query(None, description="Optional Unix start timestamp filter"),
    end_ts: float | None = Query(None, description="Optional Unix end timestamp filter"),
    purge_existing: bool = Query(False, description="After a successful rebuild, delete other historical summaries in range and mark their unreplaced source messages for re-summarization"),
    model: str | None = Query(None, description="Optional model alias override"),
):
    """Rebuild summaries for the last N eligible sessions from original history."""
    service = get_service()
    effective_bot_id = current_view().named(bot_id or service._default_bot)

    try:
        setup = _build_as_the_job(
            service, effective_bot_id, job="history_summary_rebuild", model=model,
            heuristic_fallback=use_heuristic, batch=True,
            template_on_outage=use_heuristic,
        )
        result = setup.summarizer.rebuild_recent_sessions(
            session_limit=sessions,
            use_heuristic_fallback=use_heuristic,
            max_tokens_per_chunk=setup.max_chunk_tokens,
            start_timestamp=start_ts,
            end_timestamp=end_ts,
            purge_existing=purge_existing,
        )
        invalidate_bot_history(service, effective_bot_id)
        return SummarizeResponse(
            success=True,
            sessions_summarized=result.get("sessions_summarized", 0),
            messages_summarized=result.get("messages_summarized", 0),
            sessions_targeted=result.get("sessions_targeted"),
            summaries_replaced=result.get("summaries_replaced"),
            summaries_purged=result.get("summaries_purged"),
            errors=result.get("errors", []),
        )
    except Exception as e:
        raise internal_error(e, "Failed to rebuild history summaries") from e

def _iso_utc(timestamp: float | None) -> str | None:
    """With its offset, so a client in any time zone shows the right hour."""
    return datetime.fromtimestamp(timestamp, tz=UTC).isoformat() if timestamp else None


@management_router.get("/v1/history/summaries", response_model=ListSummariesResponse, tags=["History"])
def list_summaries(
    bot_id: str = Query(None, description="Bot ID"),
    signed_in: Annotated[str | None, Depends(web_user)] = None,
):
    """List existing history summaries. A signed-in person sees only their own."""
    from ...memory.summarization import HistorySummarizer

    service = get_service()
    effective_bot_id = current_view().named(bot_id or service._default_bot)

    try:
        summarizer = HistorySummarizer(service.config, effective_bot_id)
        summaries = summarizer.list_summaries(user_id=signed_in)

        summary_infos = []
        for summ in summaries:
            summary_infos.append(SummaryInfo(
                id=summ.get("id", ""),
                content=summ.get("content", ""),
                timestamp=summ.get("timestamp", 0),
                session_start_time=_iso_utc(summ.get("session_start")),
                session_end_time=_iso_utc(summ.get("session_end")),
                message_count=summ.get("message_count", 0),
                method=summ.get("method", "unknown"),
            ))

        return ListSummariesResponse(
            bot_id=effective_bot_id,
            summaries=summary_infos,
            total_count=len(summary_infos),
        )
    except Exception as e:
        raise internal_error(e, "Failed to list summaries") from e

@delete_router.delete("/v1/history/summary/{summary_id}", response_model=DeleteSummaryResponse, tags=["History"],
                      dependencies=_MUTATION)
def delete_summary(
    summary_id: str,
    bot_id: str = Query(None, description="Bot ID"),
    limited: Annotated[str | None, Depends(change_limited_to)] = None,
):
    """Delete a summary and restore the original messages. A person who isn't an admin can
    delete only a summary of their own chat; anyone else's is "not found"."""
    from ...memory.summarization import HistorySummarizer

    service = get_service()
    effective_bot_id = current_view().named(bot_id or service._default_bot)

    try:
        summarizer = HistorySummarizer(service.config, effective_bot_id)
        result = summarizer.delete_summary(summary_id, user_id=limited)

        if result.get("success"):
            invalidate_bot_history(service, effective_bot_id)
            return DeleteSummaryResponse(
                success=True,
                summary_id=result.get("summary_id"),
                messages_restored=result.get("messages_restored", 0),
            )
        else:
            return DeleteSummaryResponse(
                success=False,
                detail=result.get("error", "Failed to delete summary"),
            )
    except Exception as e:
        raise internal_error(e, "Failed to delete summary") from e
