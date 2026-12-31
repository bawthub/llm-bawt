"""Monitor tools over BawtHub's health-check API (TASK-1712).

BawtHub owns monitor definitions, verdicts and wakes; these tools only read
and edit them through ``/api/system/health*`` with the service client.
PATCH replaces ``config`` wholesale, so mute reads, merges and writes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import httpx

from llm_bawt.bot_access import BotAccessError

from .bot_access_identity import signed_caller
from .notify_tools import no_phone_note
from .registry import mcp
from .tool_access import Access
from .task_api import get_client, http_error, json_body
from mcp.types import ToolAnnotations

_CHECKS = "/api/system/health/checks"


async def _checks() -> list[dict]:
    return (json_body(await get_client().get(_CHECKS)) or {}).get("checks", [])


async def _find(monitor: str) -> dict | None:
    return next((c for c in await _checks() if monitor in (c.get("id"), c.get("slug"))), None)


@mcp.tool(
    name="monitors_list",
    access=Access.NOT_HISTORY,
    description="List BawtHub monitors with config and current verdict.",
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def monitors_list() -> dict:
    """List monitor definitions (slug, kind, enabled, config) with their current verdicts."""
    try:
        checks = await _checks()
        health = json_body(await get_client().get("/api/system/health"))
    except httpx.HTTPStatusError as error:
        return http_error(error)
    verdicts = {c.get("slug"): c for c in (health or {}).get("checks", [])}
    # Said here too, and first: with computer access off, monitors_upsert is refused before it can say it.
    note = await _no_phone_note({})
    return {**({"phone_note": note} if note else {}), "monitors": [
        {**c, "status": verdicts.get(c.get("slug"), {}).get("status"),
         "reason": verdicts.get(c.get("slug"), {}).get("reason")}
        for c in checks
    ]}


@mcp.tool(
    name="monitors_upsert",
    access=Access.NOT_HISTORY,
    description="Create a monitor, or patch one by id or slug; config replaces the whole object.",
)
async def monitors_upsert(definition: dict[str, Any], monitor: str | None = None) -> dict:
    """Create a monitor, or patch the one named by id or slug. config is replaced whole."""
    try:
        if monitor is None:
            saved = json_body(await get_client().post(_CHECKS, json=definition))
        else:
            found = await _find(monitor)
            if not found:
                return {"error": f"no monitor {monitor!r}"}
            saved = json_body(await get_client().patch(f"{_CHECKS}/{found['id']}", json=definition))
    except httpx.HTTPStatusError as error:
        return http_error(error)
    # Who is told is decided on creating it or changing its config, not on a rename or a switch-off.
    check = (saved or {}).get("check")
    note = await _no_phone_note(check) if check and (monitor is None or "config" in definition) else None
    return {**saved, "phone_note": note} if note else saved


async def _no_phone_note(check: dict) -> str | None:
    wake = (check.get("config") or {}).get("wake") or {}
    try:
        user = wake.get("user") or signed_caller().user_id
    except BotAccessError:
        return None
    waker = wake.get("bot") or ("the woken bot" if wake else None)
    return await no_phone_note(user, "under the bell" + (f" and as a message in {waker}'s chat" if waker else ""))


@mcp.tool(
    name="monitors_mute",
    access=Access.NOT_HISTORY,
    description="Mute a monitor's alerts for N minutes (0 unmutes); recovery notices still send.",
)
async def monitors_mute(monitor: str, minutes: int = 60) -> dict:
    """Mute a monitor's alerts for minutes (0 unmutes); recovery notices still go out."""
    try:
        found = await _find(monitor)
        if not found:
            return {"error": f"no monitor {monitor!r}"}
        config = dict(found.get("config") or {})
        if minutes > 0:
            until = datetime.now(timezone.utc) + timedelta(minutes=minutes)
            config["mutedUntil"] = until.isoformat().replace("+00:00", "Z")
        else:
            config.pop("mutedUntil", None)
        return json_body(await get_client().patch(f"{_CHECKS}/{found['id']}", json={"config": config}))
    except httpx.HTTPStatusError as error:
        return http_error(error)


@mcp.tool(
    name="monitors_test",
    access=Access.NOT_HISTORY,
    description="Run checks now and return one monitor's fresh verdict.",
)
async def monitors_test(monitor: str) -> dict:
    """Probe this monitor now (even if its interval isn't due) and return its verdict."""
    try:
        found = await _find(monitor)
        if not found:
            return {"error": f"no monitor {monitor!r}"}
        health = json_body(await get_client().get("/api/system/health", params={"fresh": "1", "probe": found.get("slug")}, timeout=35.0))
    except httpx.HTTPStatusError as error:
        return http_error(error)
    row = next((c for c in (health or {}).get("checks", []) if c.get("slug") == found.get("slug")), None)
    return row or {"error": f"monitor {monitor!r} produced no verdict"}
