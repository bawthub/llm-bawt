"""``topic_report`` (TASK-4073, TASK-4786): a person's news reports, for the bot talking with them."""
from __future__ import annotations

import asyncio
import os
from datetime import date, timedelta
from typing import Annotated, Any, Literal

import httpx
from mcp.types import ToolAnnotations
from pydantic import Field

from ..bot_access import BotAccessError
from .bot_access_identity import calling_turn, trusted_caller
from .registry import mcp
from .tool_access import Access

_URL = os.getenv("LLM_BAWT_APP_BASE_URL", "http://localhost:8642").rstrip("/") + "/v1/topic-reports"
#: Searching every source more than once may take two minutes.
_FIND_S, _CALL_S = 140, 40
_ENDED = {"nothing_new": "It found nothing new.", "no_sources": "The news search wasn't working.",
          "failed": "The turn failed, so there is no report."}
_BILLING = {"subscription": "covered by a subscription, no charge of its own", "local": "none, it ran on this computer",
            "unknown": "not known"}


def _answer(reply: httpx.Response) -> dict[str, Any]:
    if reply.status_code == 422:
        return {"error": reply.json().get("detail")}
    reply.raise_for_status()
    return reply.json()


def _find(bot_id: str, user_id: str, turn_id: str | None, look_for: list[str]) -> dict[str, Any]:
    return _answer(httpx.post(f"{_URL}/{bot_id}/find-stories", timeout=_FIND_S, params={
        "user_id": user_id, "look_for": look_for, **({"turn_id": turn_id} if turn_id else {})}))


def _change(bot_id: str, user_id: str, body: dict[str, Any]) -> dict[str, Any]:
    # The app process asks for the report and sends it to open windows.
    with httpx.Client(timeout=_CALL_S) as client:
        found = client.get(f"{_URL}/topics/check", params={"topic": body["topic"]}) if "topic" in body else None
        changed = _answer(client.put(f"{_URL}/{bot_id}", params={"user_id": user_id}, json=body))
    if "error" in changed:
        return changed
    stories = found.json() if found is not None and found.is_success else {}
    return {"settings": _settings(changed["report"]),
            **({"stories_today": stories["count"]} if stories.get("answered") else {}),
            **({"note": "Tell them there is nothing on this today."} if stories.get("answered") and not stories["count"] else {})}


def _read(bot_id: str, user_id: str, day: str | None, about: str | None) -> dict[str, Any]:
    with httpx.Client(timeout=_CALL_S) as client:
        own = _answer(client.get(f"{_URL}/{bot_id}", params={"user_id": user_id}))
        week = _answer(client.get(f"{_URL}/reports/recent", params={"user_id": user_id, "reader": bot_id}))
    today, reports = date.fromisoformat(week["today"]), week["reports"]
    if day:
        day = {"today": today, "yesterday": today - timedelta(days=1)}.get(day.strip().lower(), day.strip())
        reports = [report for report in reports if report["day"] == str(day)]
    if about:
        said = about.casefold()
        reports = [report for report in reports
                   if said in report["label"].casefold() or report["label"].casefold() in said]
    # One that came is what people mean, also when a later try failed.
    reports.sort(key=lambda report: not report["reply"])
    return {"today": week["today"], "your_own_settings": _settings(own["report"]),
            "report": _whole(reports[0]) if reports else None,
            "other_reports": [{"day": report["day"], "about": report["label"], "made_by": report["bot_name"],
                               "stories": len(report["stories"])} for report in reports[1:]]}


def _settings(watch: dict[str, Any] | None) -> dict[str, Any]:
    keys = ("topic", "state", "cadence", "local_time", "timezone", "next_at")
    return {key: watch[key] for key in keys} if watch else {"state": "none"}


def _whole(report: dict[str, Any]) -> dict[str, Any]:
    used = report["usage"]
    return {
        "about": report["label"], "day": report["day"], "made_by": report["bot_name"], "made_at": report["at"],
        **({"ended": _ENDED[report["status"]]} if report["status"] in _ENDED else {}),
        "as_written": report["reply"],
        "stories": [{"n": number, "headline": story["text"], "source": story["source"], "link": story["url"],
                     "published": story.get("published")} for number, story in enumerate(report["stories"], start=1)],
        "searched": [source["label"] for source in report["sources"] if source["found"]],
        "didnt_answer": report["missing"],
        "cost": None if used is None else {
            "charged": _BILLING.get(used["billing"]) or (
                _BILLING["unknown"] if used["cost_usd"] is None else f"${used['cost_usd']:.4f}"),
            **({"paid_searches": used["paid_searches"], "paid_searches_note": "their price isn't recorded"}
               if used["paid_searches"] else {}),
            "model": used["model"], "tokens_in": used["tokens_in"], "tokens_out": used["tokens_out"],
            "seconds": used["seconds"]},
    }


@mcp.tool(
    access=Access.NOT_HISTORY,  # the signed caller's own user, and only bots it may read
    description=(
        "Your user's news reports, from any bot. No arguments: the newest; day or about picks one from the last 7 days. "
        "Out loud: who made it, how many stories, the top few in a sentence each, no links; for more, web_fetch a "
        "story's link. To start your own: topic and local_time. "
        "find_stories=true: what's new now, when asked for a report."
    ),
    annotations=ToolAnnotations(destructiveHint=False, openWorldHint=False),
)
async def topic_report(
    day: Annotated[str | None, Field(max_length=10, description="today, yesterday or YYYY-MM-DD")] = None,
    about: Annotated[str | None, Field(max_length=60, description="Read the report on this topic")] = None,
    find_stories: bool = False,
    look_for: Annotated[list[Annotated[str, Field(max_length=60)]] | None, Field(
        max_length=15, description="With find_stories: short searches that cover every part of the topic")] = None,
    topic: Annotated[str | None, Field(max_length=200, description="Set your report's topic; the first report comes right away")] = None,
    local_time: Annotated[str | None, Field(max_length=5, description="HH:MM, in their time zone. Never change it to force a report")] = None,
    timezone: Annotated[str | None, Field(max_length=64)] = None,
    cadence: Literal["daily", "weekly"] | None = None,
    state: Literal["on", "paused", "stopped"] | None = None,
) -> dict[str, Any]:
    """Read the user's reports, or make or change the caller's own."""
    try:
        caller = trusted_caller()
    except BotAccessError:
        caller = None
    if caller is None or caller.kind != "turn":
        return {"error": "unauthorized"}
    who = caller.bot_id, caller.user_id
    body = {key: value for key, value in {
        "topic": topic, "local_time": local_time, "timezone": timezone, "cadence": cadence, "state": state,
    }.items() if value is not None}
    if (find_stories or day or about) and body:
        return {"error": "Read or look for stories on its own, without a change."}
    try:
        if find_stories:
            turn = calling_turn()
            return await asyncio.to_thread(_find, *who, turn.turn_id if turn else None, look_for or [])
        if body:
            return await asyncio.to_thread(_change, *who, body)
        return await asyncio.to_thread(_read, *who, day, about)
    except httpx.HTTPError as error:
        return {"error": f"The report service didn't answer ({type(error).__name__})."}
