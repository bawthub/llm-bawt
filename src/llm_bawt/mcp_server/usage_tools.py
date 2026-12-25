"""``usage_utility_rollup``: utility-model token use and cost per day and caller (TASK-1538).

A thin reader of ``GET /v1/usage/utility``. Aggregates only: no bot, prompt or
content appears in the result.
"""
from __future__ import annotations

from mcp.types import ToolAnnotations

from .inter_bot_tools import _get_json
from .registry import mcp
from .tool_access import Access


@mcp.tool(
    name="usage_utility_rollup",
    access=Access.NOT_HISTORY,  # TASK-1538: aggregate counts, no bot or content
    description=(
        "Utility-model calls and tokens per UTC day and caller (recall, title, ...). "
        "Aggregates only."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def usage_utility_rollup(days: int = 1) -> dict:
    """Background model calls, tokens and cost per UTC day and job (recall, titles, summaries, images).

    Args:
        days: UTC days back, today included (1-90).
    """
    days = min(max(int(days), 1), 90)
    return await _get_json(f"/v1/usage/utility?days={days}") or {"days": days, "rows": []}
