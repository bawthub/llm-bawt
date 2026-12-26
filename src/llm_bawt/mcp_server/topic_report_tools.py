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


def _headlines(bot_id: str, user_id: str) -> dict[str, Any]:
    # The keyless search may be asked four times, and the feeds are read beside it.
    reply = httpx.get(f"{_APP_BASE_URL}/v1/topic-reports/{bot_id}/headlines", params={"user_id": user_id}, timeout=90)
    if reply.status_code == 422:
        return {"error": reply.json().get("detail")}
    reply.raise_for_status()
    found = reply.json()
    if not found["answered"]:
        return {"error": "No news source answered just now.", "next_report": found["next_report"]}
    return found


def _call(bot_id: str, user_id: str, body: dict[str, Any]) -> dict[str, Any]:
    url = f"{_APP_BASE_URL}/v1/topic-reports/{bot_id}"
    # The app process makes the report and sends it to open windows.
    with httpx.Client(timeout=40) as client:
        found = (client.get(f"{_APP_BASE_URL}/v1/topic-reports/topics/check", params={"topic": body["topic"]})
                 if "topic" in body else None)
        reply = (client.put(url, params={"user_id": user_id}, json=body) if body
                 else client.get(url, params={"user_id": user_id}))
    if reply.status_code == 422:
        return {"error": reply.json().get("detail")}
    reply.raise_for_status()
    stories = found.json() if found is not None and found.is_success else {}
    return {**(reply.json()["report"] or {"state": "none"}),
            **({"stories_today": stories["count"]} if stories.get("answered") else {})}


@mcp.tool(
    access=Access.NOT_HISTORY,  # TASK-4073: the signed caller's own watch
    description=(
        "Read (no arguments) or change your user's news report, which the app writes and posts. Starting needs "
        "topic (a few words) and local_time (HH:MM, their time zone by default); the first comes right away. "
        "If stories_today is 0, say so. Asked for another one or what's new: call once with headlines=true "
        "and list those, linked, in your reply. A day has one report; never restart or reschedule to force one."
    ),
    annotations=ToolAnnotations(destructiveHint=False, openWorldHint=False),
)
async def topic_report(
    topic: Annotated[str | None, Field(max_length=200)] = None,
    local_time: Annotated[str | None, Field(max_length=5)] = None,
    timezone: Annotated[str | None, Field(max_length=64)] = None,
    cadence: Literal["daily", "weekly"] | None = None,
    state: Literal["on", "paused", "stopped"] | None = None,
    headlines: Annotated[bool, Field(description="Only read what's new since the last report")] = False,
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
    if headlines and body:
        return {"error": "Ask for headlines on its own, without a change."}
    try:
        if headlines:
            return await asyncio.to_thread(_headlines, caller.bot_id, caller.user_id)
        return await asyncio.to_thread(_call, caller.bot_id, caller.user_id, body)
    except httpx.HTTPError as error:
        return {"error": f"The report service didn't answer ({type(error).__name__})."}
