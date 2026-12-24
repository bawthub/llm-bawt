"""The MCP tools' one client for ``/v1/bots/{slug}/profile``.

Every profile request carries the calling turn's signed capability, so the app
records the bot that made a change (TASK-1610), and :func:`write_profile` pins
each changed field to the value the caller read, so a concurrent change is a
409 instead of being overwritten.
"""
from __future__ import annotations

import os
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER

from .task_api import path_id
from .task_association import current_task_turn_capability

_APP_BASE_URL = os.getenv("LLM_BAWT_APP_BASE_URL", "http://localhost:8642").rstrip("/")
_TIMEOUT_S = 30.0


async def request_profile(method: str, slug: str, body: dict[str, Any] | None = None) -> httpx.Response:
    """Send one profile request; the caller reads the status."""
    capability = current_task_turn_capability()
    headers = {TASK_TURN_CONTEXT_HEADER: capability} if capability else None
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        return await client.request(method, f"{_APP_BASE_URL}/v1/bots/{path_id(slug)}/profile",
                                    json=body, headers=headers, timeout=_TIMEOUT_S)


async def read_profile(slug: str) -> dict[str, Any]:
    response = await request_profile("GET", slug)
    response.raise_for_status()
    return response.json()


async def write_profile(slug: str, changes: dict[str, Any], read: dict[str, Any]) -> dict[str, Any]:
    """Save ``changes`` only if those fields still hold what ``read`` showed."""
    response = await request_profile("PATCH", slug, {
        **changes, "expected_fields": {field: read.get(field) for field in changes}})
    response.raise_for_status()
    return response.json()


def http_error(prefix: str, exc: Exception) -> str:
    """One line saying why an app request failed, for a tool's ``error`` field."""
    if not isinstance(exc, httpx.HTTPStatusError):
        return f"{prefix}: {exc}"
    try:
        detail = exc.response.json().get("detail")
    except Exception:
        detail = exc.response.text
    if isinstance(detail, dict) and detail.get("message"):
        detail = detail["message"]  # a conflict's detail also carries the full current values
    return f"{prefix} ({exc.response.status_code}): {detail}"
