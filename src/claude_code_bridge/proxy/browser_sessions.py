"""Close each turn's Playwright MCP session when the turn ends (TASK-3162).

The Claude CLI talks to playwright-mcp over streamable HTTP and exits without
sending the session DELETE, and playwright-mcp never expires a session. Every
turn that opened a page and skipped ``browser_close`` therefore left its
browser context (and tabs) running until the container restarted; enough of
them pegged echo's CPU in Chrome's GPU process.

The bridge routes each run's browser connection through
``/browser/{run_id}/mcp`` on its local proxy, records the session ids
playwright-mcp assigns, and DELETEs them when the run is torn down. Requests
are passed through unchanged, streaming in both directions.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator

import httpx
from fastapi import APIRouter, Request
from starlette.background import BackgroundTask
from starlette.responses import StreamingResponse

logger = logging.getLogger(__name__)

SESSION_HEADER = "mcp-session-id"
# Hop-by-hop or recomputed headers that must not be copied across the proxy.
_DROP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}

_upstream_url: str | None = None
_sessions: dict[str, set[str]] = {}
_client: httpx.AsyncClient | None = None


def configure(upstream_url: str | None) -> None:
    """Set the real playwright-mcp URL (``http://playwright-mcp:8931/mcp``)."""
    global _upstream_url
    _upstream_url = upstream_url


def run_url(base_url: str, run_id: str) -> str:
    return f"{base_url}/browser/{run_id}/mcp"


def _http() -> httpx.AsyncClient:
    global _client
    if _client is None:
        # No read timeout: the GET stream stays open for the whole run.
        _client = httpx.AsyncClient(timeout=httpx.Timeout(10.0, read=None))
    return _client


router = APIRouter()


@router.api_route("/browser/{run_id}/mcp", methods=["GET", "POST", "DELETE"])
async def browser_mcp(run_id: str, request: Request) -> StreamingResponse:
    if not _upstream_url:
        return StreamingResponse(iter([b"browser proxy not configured"]), status_code=503)
    headers = {k: v for k, v in request.headers.items() if k.lower() not in _DROP}
    body = await request.body()
    upstream = await _http().send(
        _http().build_request(request.method, _upstream_url, headers=headers, content=body),
        stream=True,
    )
    session = upstream.headers.get(SESSION_HEADER)
    if session:
        if request.method == "DELETE":
            _sessions.get(run_id, set()).discard(session)
        else:
            _sessions.setdefault(run_id, set()).add(session)

    async def _body() -> AsyncIterator[bytes]:
        async for chunk in upstream.aiter_raw():
            yield chunk

    return StreamingResponse(
        _body(),
        status_code=upstream.status_code,
        headers={k: v for k, v in upstream.headers.items() if k.lower() not in _DROP},
        background=BackgroundTask(upstream.aclose),
    )


async def close_run(run_id: str) -> int:
    """DELETE every session this run opened; returns how many were closed."""
    sessions = _sessions.pop(run_id, set())
    if not sessions or not _upstream_url:
        return 0
    closed = 0
    for session in sessions:
        try:
            await _http().delete(_upstream_url, headers={SESSION_HEADER: session}, timeout=5.0)
            closed += 1
        except httpx.HTTPError as exc:
            logger.warning("browser session close failed run=%s: %s", run_id, exc)
    if closed:
        logger.info("Closed %d browser session(s) for run %s", closed, run_id)
    return closed
