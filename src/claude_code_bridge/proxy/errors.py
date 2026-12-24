"""Anthropic-shaped error envelopes.

The Claude Agent SDK's HTTP client matches against Anthropic's error
shape — ``{type: "error", error: {type, message}}`` — when deciding
whether a turn failed. Wrap every proxy/upstream failure so retry,
auth-recovery, and surface-to-user behaviors stay correct.
"""

from __future__ import annotations

import json
from typing import Any

from fastapi import HTTPException, Request
from fastapi.exception_handlers import http_exception_handler
from fastapi.responses import JSONResponse

from agent_bridge.usage_exhaustion import PROXY_MARKER, classify_payload
from starlette.exceptions import HTTPException as StarletteHTTPException

from . import sse_frames


async def anthropic_http_exception_handler(
    request: Request, exc: StarletteHTTPException,
):
    """Send our envelope as the body, not FastAPI's ``{detail: ...}`` wrapper.

    Unrelated framework errors retain the default handler. Native OAuth
    responses are returned directly and never pass through this handler.
    """
    detail = exc.detail
    if (isinstance(detail, dict) and detail.get("type") == "error"
            and isinstance(detail.get("error"), dict)):
        return JSONResponse(status_code=exc.status_code, content=detail, headers=exc.headers)
    return await http_exception_handler(request, exc)


# Maps OpenAI-ish error codes onto Anthropic error type strings. Anthropic's
# canonical set is small; everything we don't recognize falls under
# ``api_error`` (5xx) or ``invalid_request_error`` (4xx).
_TYPE_MAP = {
    "invalid_request_error": "invalid_request_error",
    "invalid_api_key": "authentication_error",
    "authentication_error": "authentication_error",
    "permission_error": "permission_error",
    "rate_limit_error": "rate_limit_error",
    "rate_limit_exceeded": "rate_limit_error",
    "not_found_error": "not_found_error",
    "overloaded_error": "overloaded_error",
    "api_error": "api_error",
}


def anthropic_error(
    status_code: int,
    message: str,
    error_type: str | None = None,
) -> HTTPException:
    """Return a FastAPI HTTPException carrying an Anthropic-shaped body.

    Use this from routes for non-stream failures. For mid-stream failures,
    emit :func:`final_error_frame` instead.
    """
    if error_type:
        atype = _TYPE_MAP.get(error_type, error_type)
    else:
        atype = (
            "invalid_request_error"
            if 400 <= status_code < 500
            else "api_error"
        )
    detail: dict[str, Any] = {
        "type": "error",
        "error": {"type": atype, "message": message},
    }
    return HTTPException(status_code=status_code, detail=detail)


def final_error_frame(error_type: str, message: str, *, usage_exhausted: bool = False) -> bytes:
    """One Anthropic SSE error shape for adapter and route failures.

    ``usage_exhausted`` (TASK-2836) adds the quota marker to the error object
    and its message, so it survives the CLI's terminal-result text.
    """
    if usage_exhausted:
        return sse_frames.error(
            error_type, f"{message} [{PROXY_MARKER}]", **{PROXY_MARKER: True},
        )
    return sse_frames.error(error_type, message)


class UpstreamError(RuntimeError):
    """A provider call failed; ``status_code`` alone decides the error type."""

    def __init__(self, message: str, status_code: int) -> None:
        super().__init__(message)
        self.status_code = status_code


class UpstreamUsageExhausted(RuntimeError):
    """TASK-2836: a passthrough upstream reported spent quota (structured code)."""


#: Upstream answers that the same request can only get again.
_PERMANENT_STATUSES = frozenset({400, 404, 413, 422})


class UpstreamRequestRejected(RuntimeError):
    """TASK-3748: the model server refused this request; resending can't help."""


def upstream_request_rejected(label: str, detail: str, status: int) -> UpstreamRequestRejected | None:
    """The model server's own reason in plain words, or None if a retry may help."""
    if status not in _PERMANENT_STATUSES:
        return None
    reason = detail.strip()
    try:
        error = json.loads(detail).get("error")
        reason = (error.get("message") if isinstance(error, dict) else error) or reason
    except (AttributeError, TypeError, ValueError):
        pass
    return UpstreamRequestRejected(
        f"{label} upstream {status}: the model server rejected this request: {str(reason)[:500]}"
    )


def upstream_failure(label: str, detail: str, status: int) -> RuntimeError:
    """The typed error for a provider's HTTP error answer."""
    if upstream_usage_exhausted(detail, status):
        return UpstreamUsageExhausted(f"{label} upstream {status}: {detail[:500]}")
    return upstream_request_rejected(label, detail, status) or UpstreamError(
        f"{label} upstream {status}: {detail[:500]}", status,
    )


def upstream_usage_exhausted(detail: str, status: int) -> bool:
    """Classify a passthrough upstream error body with the shared classifier."""
    try:
        payload = json.loads(detail)
    except (TypeError, ValueError):
        return False
    return bool(classify_payload(payload, status=status))
