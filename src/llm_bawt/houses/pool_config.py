"""The deployment's configured house pool, read by the app (TASK-2118/2120).

``BAWT_HOUSE_POOL_FILE`` points at the deployment's ``houses.json``
(docs/HOUSES.md), mounted read-only. Only id, harness, preview origin and the
optional mansion origin leave this module. Unset, empty (the compose default
mounts ``/dev/null``) or unreadable means no pool is configured: callers that
hand out houses refuse, listings fall back to what they observe.
"""
from __future__ import annotations

import json
import logging
import os

logger = logging.getLogger(__name__)

POOL_FILE_ENV = "BAWT_HOUSE_POOL_FILE"


_cache: tuple[tuple, dict | None] | None = None


def _validated_pool() -> dict | None:
    """The validated pool, re-read only when the file changes (TASK-2672).

    Async routes call this on the event loop; reading and validating the file
    on every call stalled it. A stat is cheap; the read and validate are not.
    """
    global _cache
    path = os.environ.get(POOL_FILE_ENV, "").strip()
    if not path:
        return None
    try:
        st = os.stat(path)
        key = (path, st.st_mtime_ns, st.st_size, st.st_ino)
    except OSError:
        key = (path, None)
    if _cache is not None and _cache[0] == key and key[1] is not None:
        return _cache[1]
    ok, pool = _read_pool(path)
    # A failed read is not remembered: the next call tries again.
    _cache = (key, pool) if ok else None
    return pool


def _read_pool(path: str) -> tuple[bool, dict | None]:
    """(read succeeded, pool). An empty file is a successful read of no pool."""
    try:
        from agent_bridge.house_pool import validate_pool

        try:
            with open(path, encoding="utf-8") as handle:
                raw = handle.read()
        except OSError:  # transient: not cached, retried on the next call
            logger.warning("house pool file %s unreadable", path, exc_info=True)
            return False, None
        if not raw.strip():
            return True, None
        # The app only reads the pool; renderer-only keys (image, networks,
        # volumes) belong to the echo-style renderers, not a tenant's file.
        return True, validate_pool(json.loads(raw), renderer=False)
    except Exception:
        # Bad content stays bad until the file changes: cache it, log once.
        logger.warning("house pool file %s invalid", path, exc_info=True)
        return True, None


def configured_pool() -> list[dict] | None:
    """``[{id, harness, preview_host}]`` from the pool file; None when not set or unreadable."""
    pool = _validated_pool()
    if pool is None:
        return None
    return [{"id": h["id"], "harness": h["harness"], "preview_host": h["origin"]}
            for h in pool["houses"]]


def mansion_origin() -> str | None:
    """The shared dev site's origin (pool ``mansion_origin``), if configured (TASK-2131)."""
    pool = _validated_pool()
    return pool.get("mansion_origin") if pool else None


__all__ = ["POOL_FILE_ENV", "configured_pool", "mansion_origin"]
