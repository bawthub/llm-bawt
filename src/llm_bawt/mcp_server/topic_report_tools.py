"""``topic_report`` (TASK-4073): the caller's own daily report for its own user."""
from __future__ import annotations

import asyncio
import os
from typing import Annotated, Any, Literal

import httpx
from mcp.types import ToolAnnotations
from pydantic import Field

from ..bot_access import BotAccessError
from .bot_access_identity import trusted_caller
from .registry import mcp
from .tool_access import Access

_APP_BASE_URL = os.getenv("LLM_BAWT_APP_BASE_URL", "http://localhost:8642").rstrip("/")


def _call(bot_id: str, user_id: str, body: dict[str, Any]) -> dict[str, Any]:
    url = f"{_APP_BASE_URL}/v1/topic-reports/{bot_id}"
    # The app process makes the report and sends it to open windows.
    with httpx.Client(timeout=20) as client:
        reply = (client.put(url, params={"user_id": user_id}, json=body) if body
                 else client.get(url, params={"user_id": user_id}))
    if reply.status_code == 422:
        return {"error": reply.json().get("detail")}
    reply.raise_for_status()
    return reply.json()["report"] or {"state": "none"}


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-4073: the signed caller's own watch
    description=(
        "Read or change the news report you give your user. No arguments reads it. Starting needs "
        "topic and local_time (HH:MM, in the user's own time zone unless you give timezone); the first "
        "report comes right away. The app collects "
        "the news and posts it itself: never write one yourself. state=on|paused|stopped."
    ),
    annotations=ToolAnnotations(destructiveHint=False, openWorldHint=False),
)
async def topic_report(
    topic: Literal["space", "tech", "sports", "world"] | None = None,
    local_time: Annotated[str | None, Field(max_length=5)] = None,
    timezone: Annotated[str | None, Field(max_length=64)] = None,
    cadence: Literal["daily", "weekly"] | None = None,
    state: Literal["on", "paused", "stopped"] | None = None,
) -> dict[str, Any]:
    """Read or change the caller's topic report."""
    try:
        caller = trusted_caller()
    except BotAccessError:
        caller = None
    if caller is None or caller.kind != "turn":
        return {"error": "unauthorized"}
    body = {key: value for key, value in {
        "topic": topic, "local_time": local_time, "timezone": timezone, "cadence": cadence, "state": state,
    }.items() if value is not None}
    try:
        return await asyncio.to_thread(_call, caller.bot_id, caller.user_id, body)
    except httpx.HTTPError as error:
        return {"error": f"The report service didn't answer ({type(error).__name__})."}
