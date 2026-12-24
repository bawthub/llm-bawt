"""HTTP error bodies for unexpected exceptions (TASK-1565).

An unexpected exception's text can name infrastructure: a psycopg2 connect
error carries the DB host, IP and user, and tenants publish the app port. So a
route that catches *any* exception logs the full text and traceback here and
answers with a generic message plus the exception type and a correlation ref.

The text helpers live in :mod:`llm_bawt.utils.error_text` (no web
dependencies) and are re-exported here for service code.

Deliberate client-facing errors (validation ``ValueError``s, domain errors
whose message is written for the caller) keep their own text; this helper is
for catch-all handlers only. ``tests/test_http_error_bodies.py`` ratchets the
number of catch-all handlers that still echo exception text.

An error is answered as ``{"detail": ...}``. When a client must act on which
error it was, ``detail`` is ``{"code": ..., "message": ...}``, never text to match.
"""

from __future__ import annotations

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse

from ..media.object_store import BlobBackendUnavailable
from ..utils.error_text import (
    SEE_LOG,
    StoreUnavailable,
    client_error_text,
    internal_error_detail,
    logger,
    names_infrastructure,
    new_error_ref,
    safe_error_text,
    store_errors,
)

__all__ = [
    "SEE_LOG",
    "StoreUnavailable",
    "UNAVAILABLE_ERRORS",
    "client_error_text",
    "install_error_handlers",
    "internal_error",
    "internal_error_detail",
    "names_infrastructure",
    "new_error_ref",
    "safe_error_text",
    "store_errors",
]


#: An outage of the database or the media storage: always a 503, never "no data".
UNAVAILABLE_ERRORS = (StoreUnavailable, BlobBackendUnavailable)


def _unavailable_detail(exc: BaseException) -> str:
    """Caller-safe text; a storage error's own text can name a path or endpoint."""
    if isinstance(exc, StoreUnavailable):
        return str(exc)
    return "Media storage backend unavailable; try again shortly"


async def store_unavailable_response(request: Request, exc: Exception) -> JSONResponse:
    """App-wide handler for :data:`UNAVAILABLE_ERRORS`."""
    logger.error("%s %s: %s", request.method, request.url.path, exc, exc_info=exc)
    return JSONResponse(status_code=503, content={"detail": _unavailable_detail(exc)})


async def unexpected_error_response(request: Request, exc: Exception) -> JSONResponse:
    """App-wide handler for anything no route caught: a 500 with a log reference."""
    error = internal_error(exc, f"{request.method} {request.url.path}")
    return JSONResponse(status_code=error.status_code, content={"detail": error.detail})


def install_error_handlers(app: FastAPI) -> None:
    """Answer every error a route lets through: 503 for :data:`UNAVAILABLE_ERRORS`, else 500."""
    for error in UNAVAILABLE_ERRORS:
        app.add_exception_handler(error, store_unavailable_response)
    app.add_exception_handler(Exception, unexpected_error_response)


def internal_error(
    exc: BaseException,
    context: str,
    *,
    status_code: int = 500,
    public: str = "Internal error",
) -> HTTPException:
    """Log ``exc`` in full under ``context`` and return a sanitized HTTPException.

    Use as ``raise internal_error(e, "Failed to list memories") from e``.
    """
    ref = new_error_ref()
    logger.error("%s [ref %s]: %s", context, ref, exc, exc_info=exc)
    if isinstance(exc, UNAVAILABLE_ERRORS):
        return HTTPException(status_code=503, detail=_unavailable_detail(exc))
    return HTTPException(status_code=status_code, detail=internal_error_detail(exc, public, ref))
