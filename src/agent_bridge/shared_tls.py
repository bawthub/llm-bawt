"""One TLS context for every short-lived HTTP client in this process.

``httpx.AsyncClient()`` loads the certificate bundle each time it is built, about
9 ms of CPU on the event loop even for a plain-http call inside Compose
(TASK-3998, F265). Passing ``verify=shared_tls()`` leaves 0.06 ms.
"""

from __future__ import annotations

import ssl
from functools import lru_cache

import httpx


@lru_cache(maxsize=1)
def shared_tls() -> ssl.SSLContext:
    """httpx's own default verification settings, loaded once."""
    return httpx.create_ssl_context()
