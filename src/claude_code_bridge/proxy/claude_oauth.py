"""Native Claude SDK HTTP gateway with request-scoped credentials (TASK-845).

This is a transport, not a model adapter: preserve the CLI's request bytes,
beta headers, model IDs and response bytes. Only replace the credential: the
subscription's bearer, or a connected API key (TASK-4889). Every request
resolves the app-owned one; one HTTP 401 may be retried BEFORE
sending response headers/body downstream. Never restart the SDK turn, replay
tools, retry a partial stream, or refresh the OAuth chain in this process.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from abc import ABC, abstractmethod
from collections.abc import AsyncIterator, Mapping

import httpx
from agent_bridge.shared_tls import shared_tls
from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse, StreamingResponse

from agent_bridge import bridge_token

from llm_bawt.providers.account_numbers import numbered

from .._bridge_helpers import _fetch_broker_token
from ..provider_key_broker import BrokerKeyError, fetch_provider_api_key
from .client_gone import ClosingStreamingResponse, while_connected
from .stream_idle import UpstreamStreamIdle, cut_when_idle

logger = logging.getLogger(__name__)
router = APIRouter()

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


class GatewayCredential(ABC):
    """The app-owned credential one gateway path signs with. Blocking reads."""

    @abstractmethod
    def current(self) -> str | None:
        """The credential, or None when the app has none to give."""

    @abstractmethod
    def replacement(self, rejected: str) -> str | None:
        """What to use after Anthropic refused ``rejected`` with a 401."""

    @abstractmethod
    def header(self, secret: str) -> tuple[str, str]: ...


class Subscription(GatewayCredential):
    """TASK-3033: ``account`` picks which connected Claude subscription."""

    def __init__(self, account: int = 1) -> None:
        # Only a later account names itself; the first keeps the plain call.
        self._which = {"account": account} if account != 1 else {}

    def current(self) -> str | None:
        return _fetch_broker_token(**self._which)[0]

    def replacement(self, rejected: str) -> str | None:
        digest = hashlib.sha256(rejected.encode()).hexdigest()
        return _fetch_broker_token(force=True, rejected_token_sha256=digest, **self._which)[0]

    def header(self, secret: str) -> tuple[str, str]:
        return "authorization", f"Bearer {secret}"


class ApiKey(GatewayCredential):
    """TASK-4889: connected Anthropic API key ``number``."""

    def __init__(self, number: int = 1) -> None:
        self._provider = numbered("anthropic-api", number)

    def current(self) -> str | None:
        try:
            return fetch_provider_api_key(self._provider)
        except BrokerKeyError as exc:
            logger.warning("No %s key for a Claude request: %s", self._provider, exc)
            return None

    def replacement(self, rejected: str) -> str | None:
        return self.current()  # static, so only a key replaced meanwhile differs

    def header(self, secret: str) -> tuple[str, str]:
        return "x-api-key", secret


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
        self, request: Request, path: str, credential: GatewayCredential | None = None,
    ) -> StreamingResponse | JSONResponse:
        credential = credential or Subscription()
        body = await request.body()
        headers = _headers(request.headers)
        for key in ("authorization", "x-api-key", "content-length", bridge_token.HEADER.lower()):
            headers.pop(key, None)
        # Deliberately fixed origin. A model/request cannot select an upstream
        # host or forward the credential to a third-party adapter.
        url = httpx.URL(f"https://api.anthropic.com/v1/{path}").copy_with(
            query=request.url.query.encode(),
        )
        token = await asyncio.to_thread(credential.current)
        if not token:
            return JSONResponse(status_code=503, content={
                "type": "error", "error": {
                    "type": "api_error", "message": "Claude credential unavailable from the app",
                },
            })

        response: httpx.Response | None = None
        try:
            for attempt in range(2):
                name, value = credential.header(token)
                headers[name] = value
                outgoing = self.client.build_request(
                    request.method, url, content=body, headers=headers,
                )
                response = await self.client.send(outgoing, stream=True)
                if response.status_code != 401 or attempt:
                    break
                current = await asyncio.to_thread(credential.replacement, token)
                if not current or current == token:
                    break  # no new credential; preserve the real upstream 401
                await response.aclose()
                response = None
                token = current
                logger.info("Claude request rejected a replaced credential; retrying once with the current one")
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
            try:
                # No parsing/splicing/retry after a response has started. This
                # preserves signed thinking, tools and all native SSE semantics.
                async for chunk in cut_when_idle(response.aiter_raw(), idle_limit):
                    yield chunk
            except UpstreamStreamIdle:
                # TASK-3226: a heuristic. Anthropic may send pings (no promised
                # cadence) and no tool runs while the model streams, so 75 s of
                # silence is treated as a dead upstream. A live but silent
                # stream would be resent, which the CLI handles cleanly.
                # Dropping the downstream connection makes the CLI resend the
                # same request at once instead of waiting out its own 5-minute
                # idle limit. The proxy still never replays.
                logger.warning(
                    "Claude upstream stream silent for %.0fs; dropping it so the SDK retries (request-id=%s)",
                    idle_limit, response.headers.get("request-id", "?"),
                )
                raise
            finally:
                await response.aclose()

        return ClosingStreamingResponse(
            stream(), status_code=response.status_code, headers=_headers(response.headers),
            close=response.aclose,
        )


async def _forward(request: Request, path: str, credential: GatewayCredential):
    """Forward to Anthropic, giving up if the CLI leaves before it answers."""
    await request.body()  # cached for the gateway; while_connected eats the rest
    return await while_connected(
        request, request.app.state.claude_oauth_gateway.forward(request, path, credential),
    )


@router.post("/claude-oauth/v1/messages")
async def messages(request: Request):
    return await _forward(request, "messages", Subscription())


@router.post("/claude-oauth/v1/messages/count_tokens")
async def count_tokens(request: Request):
    return await _forward(request, "messages/count_tokens", Subscription())


# TASK-3033: a later Claude subscription. The account number only selects
# which app-owned bearer is swapped in; the upstream stays fixed.
@router.post("/claude-oauth/account/{account}/v1/messages")
async def account_messages(request: Request, account: int):
    if account < 2:
        return _unknown("Claude account")
    return await _forward(request, "messages", Subscription(account))


@router.post("/claude-oauth/account/{account}/v1/messages/count_tokens")
async def account_count_tokens(request: Request, account: int):
    if account < 2:
        return _unknown("Claude account")
    return await _forward(request, "messages/count_tokens", Subscription(account))


@router.post("/anthropic-api/{number}/v1/messages")
async def api_key_messages(request: Request, number: int):
    if number < 1:
        return _unknown("Anthropic API key")
    return await _forward(request, "messages", ApiKey(number))


@router.post("/anthropic-api/{number}/v1/messages/count_tokens")
async def api_key_count_tokens(request: Request, number: int):
    if number < 1:
        return _unknown("Anthropic API key")
    return await _forward(request, "messages/count_tokens", ApiKey(number))


def _unknown(what: str) -> JSONResponse:
    return JSONResponse(status_code=404, content={
        "type": "error", "error": {"type": "not_found_error", "message": f"unknown {what}"},
    })
