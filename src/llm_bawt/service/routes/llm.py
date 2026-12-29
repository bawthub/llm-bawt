"""Raw LLM utility completion routes."""

from fastapi import APIRouter, Request

from ..schemas import RawCompletionRequest, RawCompletionResponse
# Preserve the existing import seam for in-process callers.
from ..utility_completion import complete_utility as complete_utility
from .bot_prompt import router as bot_prompt_router
from .recall_completion import router as recall_completion_router
from .search_completion import router as search_completion_router
from .settings import signed_bot
from .transcript_cleanup import router as transcript_cleanup_router

router = APIRouter()
router.include_router(bot_prompt_router)
router.include_router(recall_completion_router)
router.include_router(search_completion_router)
router.include_router(transcript_cleanup_router)


@router.post("/v1/llm/complete", response_model=RawCompletionResponse, tags=["LLM"])
def raw_completion(request: RawCompletionRequest, http_request: Request):
    """One-shot completion without history, tools or agent execution. A bot's call, or one about its text, is charged to it."""
    return complete_utility(request, bot_id=signed_bot(http_request) or request.usage_bot_id)
