"""Remember a failed OAuth refresh, so callers don't repeat it per request.

A model request asks for a token every time. While a login can't renew, each
of those would otherwise wait on the same failing call under the refresh lock.
"""

from __future__ import annotations

import hashlib
import time
from typing import NamedTuple

RETRY_SECONDS = 30.0
#: The provider's words for a refresh token that will never work again.
_DEAD = ("invalid_grant", "refresh_token_reused", "refresh_token_expired",
         "refresh_token_invalidated")


class _Failure(NamedTuple):
    token_sha256: str
    error: str
    retry_at: float | None  # monotonic; None: only a new token can help


def _digest(token: str | None) -> str:
    return hashlib.sha256((token or "").encode()).hexdigest()


class FailedRefreshes:
    """The last failure per provider. Use under that provider's refresh lock."""

    def __init__(self) -> None:
        self._last: dict[str, _Failure] = {}

    def still_failing(self, provider: str, refresh_token: str | None) -> str | None:
        """The remembered error while this exact token isn't worth retrying."""
        last = self._last.get(provider)
        if last is None or last.token_sha256 != _digest(refresh_token):
            return None
        if last.retry_at is not None and time.monotonic() >= last.retry_at:
            return None
        return last.error

    def remember(self, provider: str, refresh_token: str | None, error: str) -> None:
        dead = any(marker in error for marker in _DEAD)
        self._last[provider] = _Failure(
            _digest(refresh_token), error, None if dead else time.monotonic() + RETRY_SECONDS)


__all__ = ["RETRY_SECONDS", "FailedRefreshes"]
