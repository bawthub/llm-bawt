"""How long a finished ``req_delivery_*`` run stream stays in Redis (TASK-2191).

The bridge keeps these streams seven days so a restarted app can reattach. Once
the app has durably settled the run nothing reattaches to it, and seven days of
finished runs fills Redis until it evicts live keys. Every path that settles
such a run calls :func:`shorten_settled_runs`, including restart recovery and
approval continuations (TASK-3899).
"""
from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

logger = logging.getLogger(__name__)

SETTLED_RUN_STREAM_TTL_S = 900


async def shorten_settled_runs(service: Any, request_ids: Iterable[str]) -> None:
    """Cap settled run streams at 15 minutes; never raises into the settle path."""
    subscriber = getattr(service, "_redis_subscriber", None)
    ids = list(request_ids)
    if subscriber is None or not ids:
        return
    try:
        await subscriber.shorten_run_streams(ids, SETTLED_RUN_STREAM_TTL_S)
    except Exception:
        logger.warning("could not shorten settled run streams", exc_info=True)
