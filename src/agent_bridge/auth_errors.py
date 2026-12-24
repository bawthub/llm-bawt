"""Whether a failed run's text says its provider login was refused.

A status code counts only where the text names it as one ("HTTP 401",
"unexpected status 401 Unauthorized"). The text can carry a program's whole
stderr, where a bare "403" is a byte count or a line number.
"""

from __future__ import annotations

import re

_REASONS = {401: "unauthorized", 403: "forbidden"}
_MARKERS = (
    "oauth access token has been revoked",
    "failed to authenticate",
    "authentication failed",
    "authentication_failed",
    "authentication_error",
    "invalid api key",
    "invalid token",
    "token has expired",
    "invalid_grant",
    "refresh token not found or invalid",
    "claude oauth refresh failed",
)


def _names_status(text: str, status: int) -> bool:
    return bool(re.search(
        r"\b(?:http(?:/[\d.]+)?|status(?:[ _]?code)?|api error|error code)\W{0,3}"
        rf"{status}\b|\b{status}\W{{0,3}}{_REASONS[status]}\b", text,
    ))


def names_auth_failure(
    text: str, *extra: str, statuses: tuple[int, ...] = (401,),
) -> bool:
    """``extra`` are one CLI's own phrases, matched beside the shared ones."""
    lowered = text.lower()
    return any(_names_status(lowered, status) for status in statuses) or any(
        marker in lowered for marker in (*_MARKERS, *extra)
    )


__all__ = ["names_auth_failure"]
