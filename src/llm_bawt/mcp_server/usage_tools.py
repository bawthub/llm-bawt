"""``usage_utility_rollup``: what this BawtHub spent, chat and background (TASK-1538, TASK-4436).

A thin reader of ``GET /v1/usage/spending``. Aggregates only: no bot, prompt or
content appears in the result.
"""
from __future__ import annotations

import asyncio
from urllib.parse import urlencode

import httpx
from mcp.types import ToolAnnotations

from .inter_bot_tools import _get_json
from .registry import mcp
from .tool_access import Access
from .turn_user import current_user_id


@mcp.tool(
    name="usage_utility_rollup",
    access=Access.NOT_HISTORY,  # aggregate counts, no bot or content
    description=(
        "What BawtHub spent over a period: total cost of chat replies and background work, by model and job, "
        "plus the credit left at each provider. Use it for any question about money, API credit or usage cost; "
        "it is BawtHub's complete record of model charges, so computer access adds nothing. For \"overnight\" or \"since last night\" "
        "set since."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def usage_utility_rollup(days: int = 1, since: str | None = None, until: str | None = None) -> dict:
    """Spending over a period in the user's time zone.

    Args:
        days: The user's days back, today included (1-90). Ignored with since.
        since: Local start, 2026-05-31 or 2026-05-31T21:00.
        until: Local end, same form. Default now.
    """
    asked = {"days": min(max(int(days), 1), 90), "since": since, "until": until,
             "user_id": await asyncio.to_thread(current_user_id)}
    query = urlencode({key: value for key, value in asked.items() if value})
    try:
        return await _get_json(f"/v1/usage/spending?{query}") or {"error": "Spending is not available"}
    except httpx.HTTPStatusError as error:
        if error.response.status_code != 400:
            raise
        raise ValueError(error.response.json()["detail"]) from None
