"""Message history routes: stats, forget/restore and previews."""

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Query

from ..dependencies import get_effective_bot_id, get_service
from .service_auth import require_mutation_service_token, web_user
from ..logging import get_service_logger
from ..http_errors import internal_error
from ..schemas import (
    MemoryForgetRequest,
    MemoryForgetResponse,
    MemoryRestoreResponse,
    MemoryStatsResponse,
    MessagePreview,
    MessagesPreviewResponse,
)

router = APIRouter()
log = get_service_logger(__name__)


def _owner_client(bot_id: str, user_id: str | None):
    """User-bound client for count/time selection (TASK-2279).

    A bot's history holds every user's threads; selecting "the newest N" or
    "the last M minutes" without an owner would reach other users' messages.
    """
    if not user_id or not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id is required to select messages")
    return _require_memory_client_for_bot(bot_id, user_id.strip())


def _scoped_client(bot_id: str, user_id: str | None):
    """User-bound client when the caller pins an owner; the operator's otherwise."""
    if user_id is not None and not user_id.strip():
        raise HTTPException(status_code=400, detail="user_id must be nonblank")
    return _require_memory_client_for_bot(bot_id, user_id.strip() if user_id else None)


# TASK-2279: mutations need the service credential (BawtHub's server, never a
# bot); a pinned user_id always narrows them to that user's own rows.
_SERVICE_ONLY = [Depends(require_mutation_service_token)]


def _build_preview_response(bot_id: str, messages: list[dict]) -> MessagesPreviewResponse:
    return MessagesPreviewResponse(
        bot_id=bot_id,
        messages=[
            MessagePreview(
                id=msg["id"],
                role=msg.get("role", "?"),
                content=msg.get("content", ""),
                timestamp=msg.get("timestamp"),
            )
            for msg in messages
        ],
        total_count=len(messages),
    )


def _require_memory_client_for_bot(bot_id: str, user_id: str | None = None):
    client = get_service().get_memory_client(bot_id, user_id) if user_id else get_service().get_memory_client(bot_id)
    if not client:
        raise HTTPException(status_code=503, detail="Memory service unavailable")
    return client


@router.get("/v1/memory/stats", response_model=MemoryStatsResponse, tags=["Memory"])
def get_memory_stats(
    user_id: str | None = Query(None, description="Count only this user's messages"),
    bot_id: str = Depends(get_effective_bot_id),
):
    """Get message statistics for a bot, narrowed to user_id when given."""
    client = _scoped_client(bot_id, user_id)
    try:
        stats = client.stats()
        return MemoryStatsResponse(
            bot_id=bot_id,
            messages=stats.get("messages", {}),
        )
    except Exception as e:
        raise internal_error(e, "Failed to get memory stats") from e


@router.get("/v1/memory/message", tags=["Memory"])
def get_message_by_id(
    message_id: str = Query(..., description="Message ID (supports prefix match)"),
    bot_id: str = Depends(get_effective_bot_id),
    signed_in: Annotated[str | None, Depends(web_user)] = None,
):
    """Get a specific message by ID. A signed-in person gets only their own."""
    client = _scoped_client(bot_id, signed_in)
    try:
        message = client.get_message_by_id(message_id)
    except Exception as e:
        raise internal_error(e, f"Failed to get message for bot '{bot_id}'") from e
    if not message:
        raise HTTPException(status_code=404, detail=f"Message '{message_id}' not found")
    return {"message": message}


@router.post("/v1/memory/forget", response_model=MemoryForgetResponse, tags=["Memory"],
             dependencies=_SERVICE_ONLY)
def forget_messages(
    request: MemoryForgetRequest,
    bot_id: str = Depends(get_effective_bot_id),
):
    """Forget recent messages (soft delete)."""
    try:
        if request.message_id:
            success = _scoped_client(bot_id, request.user_id).ignore_message_by_id(request.message_id)
            if success:
                return MemoryForgetResponse(
                    success=True,
                    messages_ignored=1,
                    message=f"Ignored message {request.message_id[:8]}...",
                )
            raise HTTPException(status_code=404, detail=f"Message {request.message_id} not found")

        if request.count:
            owner = _owner_client(bot_id, request.user_id)
            result = owner.forget_recent_messages(request.count, session_id=request.session_id)
        elif request.minutes:
            owner = _owner_client(bot_id, request.user_id)
            result = owner.forget_messages_since_minutes(request.minutes, session_id=request.session_id)
        else:
            raise HTTPException(status_code=400, detail="Must specify count, minutes, or message_id")

        messages_ignored = int(result.get("messages_ignored", 0))
        return MemoryForgetResponse(
            success=True,
            messages_ignored=messages_ignored,
            message=f"Ignored {messages_ignored} messages",
        )
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to forget messages for bot '{bot_id}'") from e


@router.post("/v1/memory/restore", response_model=MemoryRestoreResponse, tags=["Memory"],
             dependencies=_SERVICE_ONLY)
def restore_messages(
    user_id: Annotated[str | None, Query(description="Only restore this user's forgotten messages")] = None,
    bot_id: str = Depends(get_effective_bot_id),
):
    """Restore ignored messages."""
    try:
        restored = _scoped_client(bot_id, user_id).restore_ignored_messages()
        return MemoryRestoreResponse(
            success=True,
            messages_restored=restored,
            message=f"Restored {restored} messages",
        )
    except Exception as e:
        raise internal_error(e, f"Failed to restore messages for bot '{bot_id}'") from e


@router.get("/v1/memory/preview/recent", response_model=MessagesPreviewResponse, tags=["Memory"])
def preview_recent_messages(
    count: int = Query(10, description="Number of recent messages to preview"),
    user_id: str | None = Query(None, description="Owner whose messages to preview (required)"),
    bot_id: str = Depends(get_effective_bot_id),
):
    """Preview recent messages before forgetting."""
    try:
        messages = _owner_client(bot_id, user_id).preview_recent_messages(count)
        return _build_preview_response(bot_id, messages)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to preview messages for bot '{bot_id}'") from e


@router.get("/v1/memory/preview/minutes", response_model=MessagesPreviewResponse, tags=["Memory"])
def preview_messages_since_minutes(
    minutes: int = Query(..., description="Number of minutes to look back"),
    user_id: str | None = Query(None, description="Owner whose messages to preview (required)"),
    bot_id: str = Depends(get_effective_bot_id),
):
    """Preview messages from last N minutes before forgetting."""
    try:
        messages = _owner_client(bot_id, user_id).preview_messages_since_minutes(minutes)
        return _build_preview_response(bot_id, messages)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to preview messages by minutes for bot '{bot_id}'") from e


@router.get("/v1/memory/preview/ignored", response_model=MessagesPreviewResponse, tags=["Memory"])
def preview_ignored_messages(
    user_id: str | None = Query(None, description="Owner whose ignored messages to preview (required)"),
    bot_id: str = Depends(get_effective_bot_id),
):
    """Preview a user's newest ignored messages before restoring."""
    try:
        messages = _owner_client(bot_id, user_id).preview_ignored_messages()
        return _build_preview_response(bot_id, messages)
    except HTTPException:
        raise
    except Exception as e:
        raise internal_error(e, f"Failed to preview ignored messages for bot '{bot_id}'") from e
