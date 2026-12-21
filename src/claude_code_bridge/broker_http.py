"""GET from the app's credential brokers, waiting out an app restart (TASK-3731).

Every turn asks the app for its credential before the model runs. While the
app restarts (about 20 s) nothing listens there, and failing at once lost the
message for good. A connection that can't be made or drops is retried until
``APP_RESTART_WAIT_S`` has passed. An HTTP answer of any status is returned as
is, so a login that really isn't connected still fails right away.

Blocking: call it off the event loop.
"""

from __future__ import annotations

import logging
import time

import httpx

logger = logging.getLogger(__name__)

APP_RESTART_WAIT_S = 60.0
RETRY_INTERVAL_S = 1.0

# The app is gone or going away. Read timeouts are left out: there the app is
# up but slow, and the caller's own timeout already waited.
_APP_DOWN = (httpx.NetworkError, httpx.ConnectTimeout, httpx.RemoteProtocolError)


def broker_get(url: str, *, wait_s: float | None = None, **kwargs) -> httpx.Response:
    """``httpx.get`` that waits up to ``wait_s`` for the app to come back.

    Raises the last transport error when it doesn't.
    """
    deadline = time.monotonic() + (APP_RESTART_WAIT_S if wait_s is None else wait_s)
    waiting = False
    while True:
        try:
            response = httpx.get(url, **kwargs)
        except _APP_DOWN as exc:
            if time.monotonic() + RETRY_INTERVAL_S > deadline:
                raise
            if not waiting:
                waiting = True
                logger.warning("App credential broker unreachable (%s); waiting for the app", exc)
            time.sleep(RETRY_INTERVAL_S)
            continue
        if waiting:
            logger.info("App credential broker is back")
        return response
