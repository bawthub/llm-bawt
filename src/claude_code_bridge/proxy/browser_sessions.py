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

import asyncio
import logging
from collections import OrderedDict
from collections.abc import AsyncIterator

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import APIRouter, Request
from starlette.responses import StreamingResponse

logger = logging.getLogger(__name__)

SESSION_HEADER = "mcp-session-id"
# Hop-by-hop or recomputed headers that must not be copied across the proxy.
_DROP = {"host", "content-length", "transfer-encoding", "connection", "keep-alive"}

_upstream_url: str | None = None
_sessions: dict[str, set[str]] = {}
_client: httpx.AsyncClient | None = None
# Runs already torn down: a session that arrives late (an initialize still in
# flight when the CLI died) is deleted at once instead of registered.
_closed: OrderedDict[str, None] = OrderedDict()
_CLOSED_LIMIT = 1000
_tasks: set[asyncio.Task] = set()
_DELETE_ATTEMPTS = 4
_RETRY_BASE_S = 0.5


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
        _client = httpx.AsyncClient(verify=shared_tls(), timeout=httpx.Timeout(10.0, read=None))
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
        elif run_id in _closed:
            _spawn(_delete_session(run_id, session))
        else:
            _sessions.setdefault(run_id, set()).add(session)

    async def _body() -> AsyncIterator[bytes]:
        try:
            async for chunk in upstream.aiter_raw():
                yield chunk
        finally:
            await upstream.aclose()

    return _UpstreamResponse(
        upstream,
        _body(),
        status_code=upstream.status_code,
        headers={k: v for k, v in upstream.headers.items() if k.lower() not in _DROP},
    )


class _UpstreamResponse(StreamingResponse):
    """Closes the upstream stream however the response ends, send failures included."""

    def __init__(self, upstream: httpx.Response, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self._upstream = upstream

    async def __call__(self, scope, receive, send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            await self._upstream.aclose()


def _spawn(coro) -> asyncio.Task:
    task = asyncio.get_running_loop().create_task(coro)
    _tasks.add(task)
    task.add_done_callback(_tasks.discard)
    return task


async def _delete_session(run_id: str, session: str) -> bool:
    """DELETE one session, retrying transient failures; 404 means already gone."""
    if not _upstream_url:
        return False
    for attempt in range(_DELETE_ATTEMPTS):
        try:
            response = await _http().delete(_upstream_url, headers={SESSION_HEADER: session}, timeout=5.0)
            if response.status_code < 400 or response.status_code == 404:
                return True
            if response.status_code < 500 and response.status_code != 429:
                logger.warning("browser session close rejected run=%s status=%s", run_id, response.status_code)
                return False
            error = f"status {response.status_code}"
        except httpx.HTTPError as exc:
            error = str(exc)
        if attempt + 1 < _DELETE_ATTEMPTS:
            await asyncio.sleep(_RETRY_BASE_S * 2**attempt)
    logger.warning("browser session close failed run=%s: %s", run_id, error)
    return False


async def close_run(run_id: str) -> int:
    """DELETE every session this run opened; returns how many were closed.

    Marks the run closed first so a late-arriving session is deleted too.
    """
    _closed[run_id] = None
    while len(_closed) > _CLOSED_LIMIT:
        _closed.popitem(last=False)
    sessions = _sessions.pop(run_id, set())
    if not sessions:
        return 0
    results = await asyncio.gather(*(_delete_session(run_id, s) for s in sessions))
    closed = sum(results)
    if closed:
        logger.info("Closed %d browser session(s) for run %s", closed, run_id)
    return closed


def schedule_close(run_id: str) -> asyncio.Task:
    """Run ``close_run`` as an owned task that a cancelled caller cannot skip."""
    return _spawn(close_run(run_id))
