"""Native Claude SDK HTTP gateway with request-scoped OAuth recovery (TASK-845).

This is a transport, not a model adapter: preserve the CLI's request bytes,
beta headers, model IDs and response bytes. Only replace the bearer. Every
request resolves the app-owned token; one HTTP 401 may be retried BEFORE
sending response headers/body downstream. Never restart the SDK turn, replay
tools, retry a partial stream, or refresh the OAuth chain in this process.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from collections.abc import AsyncIterator, Mapping

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse
from starlette.background import BackgroundTask

from agent_bridge import bridge_token

from .._bridge_helpers import _fetch_broker_token

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/claude-oauth")

# Hop-by-hop headers must not cross either connection. httpx will compute the
# outgoing request length; response compression is preserved via aiter_raw().
_HOP_HEADERS = frozenset({
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailer", "transfer-encoding", "upgrade", "host",
})


def _headers(headers: Mapping[str, str]) -> dict[str, str]:
    items = {k.lower(): v for k, v in headers.items()}
    connection = {v.strip().lower() for v in items.get("connection", "").split(",")}
    return {k: v for k, v in items.items() if k.lower() not in _HOP_HEADERS | connection}


# Seconds without a single upstream byte before a started stream is dropped.
STREAM_IDLE_TIMEOUT = 75.0


class UpstreamStreamIdle(Exception):
    """A started upstream stream went silent; the downstream connection is cut."""


class ClaudeOAuthGateway:
    """Own upstream connections; leave the SDK's native agent loop untouched."""

    stream_idle_timeout: float = STREAM_IDLE_TIMEOUT

    def __init__(self, client: httpx.AsyncClient | None = None) -> None:
        self.client = client or httpx.AsyncClient(
            verify=shared_tls(),
            timeout=httpx.Timeout(600.0, connect=20.0), follow_redirects=False,
        )

    async def close(self) -> None:
        await self.client.aclose()

    async def forward(
        self, request: Request, path: str, account: int = 1,
    ) -> StreamingResponse | JSONResponse:
        body = await request.body()
        headers = _headers(request.headers)
        for key in ("authorization", "x-api-key", "content-length", bridge_token.HEADER.lower()):
            headers.pop(key, None)
        # Deliberately fixed origin. A model/request cannot select an upstream
        # host or forward subscription credentials to a third-party adapter.
        url = httpx.URL(f"https://api.anthropic.com/v1/{path}").copy_with(
            query=request.url.query.encode(),
        )
        # Only a later account names itself; the first keeps the plain call.
        which = {"account": account} if account != 1 else {}
        token, _ = await asyncio.to_thread(lambda: _fetch_broker_token(**which))
        if not token:
            return JSONResponse(status_code=503, content={
                "type": "error", "error": {
                    "type": "api_error", "message": "Claude token broker unavailable",
                },
            })

        response: httpx.Response | None = None
        try:
            for attempt in range(2):
                headers["authorization"] = f"Bearer {token}"
                outgoing = self.client.build_request(
                    request.method, url, content=body, headers=headers,
                )
                response = await self.client.send(outgoing, stream=True)
                if response.status_code != 401 or attempt:
                    break
                rejected_hash = hashlib.sha256(token.encode()).hexdigest()
                current, _ = await asyncio.to_thread(
                    lambda: _fetch_broker_token(
                        force=True, rejected_token_sha256=rejected_hash, **which,
                    ),
                )
                if not current or current == token:
                    break  # no new credential; preserve the real upstream 401
                await response.aclose()
                response = None
                token = current
                logger.info("Claude request rejected rotated token; retrying once with current broker token")
        except BaseException:
            if response is not None:
                await response.aclose()
            raise

        assert response is not None

        # Only SSE gets the idle cut; JSON (count_tokens, errors, non-streaming)
        # keeps the client's ordinary read timeout.
        is_sse = response.headers.get("content-type", "").startswith("text/event-stream")
        idle_limit = self.stream_idle_timeout if is_sse else None

        async def stream() -> AsyncIterator[bytes]:
            chunks = response.aiter_raw()
            try:
                # No parsing/splicing/retry after a response has started. This
                # preserves signed thinking, tools and all native SSE semantics.
                while True:
                    try:
                        chunk = await asyncio.wait_for(anext(chunks), idle_limit)
                    except StopAsyncIteration:
                        break
                    except TimeoutError:
                        # TASK-3226: a heuristic. Anthropic may send pings (no
                        # promised cadence) and no tool runs while the model
                        # streams, so 75 s of silence is treated as a dead
                        # upstream. A live but silent stream would be resent,
                        # which the CLI handles cleanly. Dropping the
                        # downstream connection makes the CLI resend the same
                        # request at once instead of waiting out its own
                        # 5-minute idle limit. The proxy still never replays.
                        logger.warning(
                            "Claude upstream stream silent for %.0fs; dropping it so the SDK retries (request-id=%s)",
                            idle_limit, response.headers.get("request-id", "?"),
                        )
                        raise UpstreamStreamIdle(idle_limit) from None
                    yield chunk
            finally:
                await response.aclose()

        return StreamingResponse(
            stream(), status_code=response.status_code, headers=_headers(response.headers),
            background=BackgroundTask(response.aclose),
        )


@router.post("/v1/messages")
async def messages(request: Request):
    return await request.app.state.claude_oauth_gateway.forward(request, "messages")


@router.post("/v1/messages/count_tokens")
async def count_tokens(request: Request):
    return await request.app.state.claude_oauth_gateway.forward(request, "messages/count_tokens")


# TASK-3033: a later Claude subscription. The account number only selects
# which app-owned bearer is swapped in; the upstream stays fixed.
@router.post("/account/{account}/v1/messages")
async def account_messages(request: Request, account: int):
    if account < 2:
        return _bad_account()
    return await request.app.state.claude_oauth_gateway.forward(request, "messages", account)


@router.post("/account/{account}/v1/messages/count_tokens")
async def account_count_tokens(request: Request, account: int):
    if account < 2:
        return _bad_account()
    return await request.app.state.claude_oauth_gateway.forward(
        request, "messages/count_tokens", account,
    )


def _bad_account() -> JSONResponse:
    return JSONResponse(status_code=404, content={
        "type": "error", "error": {"type": "not_found_error", "message": "unknown Claude account"},
    })
