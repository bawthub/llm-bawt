"""The deep web search's two model steps, isolated like recall's (TASK-4679).

The utility model gets the page text and nothing else: no bot, history or tools,
so a page that gives it orders has nothing to act with.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter
from pydantic import Field

from ...runtime_settings import resolve_job_model
from ...search.deep import MAX_SORT_TOKENS, SCHEMAS
from ...search.settings import MODEL_KEY
from ..dependencies import get_service
from ..jobs.job_model import own_choice
from .recall_completion import RecallCompletionRequest, RecallCompletionRunner, quiet_route

MAX_REQUEST_BYTES = 400_000


class SearchCompletionRequest(RecallCompletionRequest):
    step: Literal["plan", "sort"]
    prompt: str = Field(min_length=1, max_length=120_000)


class SearchCompletionRunner(RecallCompletionRunner):
    caller = "web_search"
    max_input_tokens = MAX_SORT_TOKENS + 1_500  # the instructions and JSON around the pages

    def schema(self, request: SearchCompletionRequest) -> dict:
        return SCHEMAS[request.step]

    def model(self, bot_id: str | None) -> str | None:
        config = get_service().config
        return None if own_choice(config, bot_id) else resolve_job_model(config, MODEL_KEY)


router = APIRouter(route_class=quiet_route(MAX_REQUEST_BYTES))
_runner = SearchCompletionRunner(capacity=4)


@router.post("/v1/llm/search-complete", tags=["LLM"])
async def search_completion(request: SearchCompletionRequest) -> dict[str, str]:
    """Use the search settings' model, or the maintenance model; no identity, history, tools or override."""
    return await _runner.run(request)
