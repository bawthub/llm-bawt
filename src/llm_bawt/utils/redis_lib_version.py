"""Resolve redis-py's library version once per process (TASK-2665).

redis-py 8 builds a ``DriverInfo`` for every new connection, and its default
calls ``redis.utils.get_lib_version()``, which runs ``importlib.metadata``.
That lookup ``stat``s each ``sys.path`` entry. It is fast on an idle host,
but under host I/O pressure those stats block for hundreds of milliseconds,
and an async client opening a connection does it on the serving event loop.
The installed version cannot change under a running process, so resolve it
once and reuse it.
"""

from __future__ import annotations

from collections.abc import Callable

_PINNED_ATTR = "_llm_bawt_pinned_version"


def pin_redis_lib_version() -> str | None:
    """Replace ``redis.utils.get_lib_version`` with a constant; idempotent.

    Call from a thread that may block (startup, before serving). ``DriverInfo``
    imports the function from ``redis.utils`` at call time, so replacing the
    module attribute covers sync and asyncio clients alike. Returns the pinned
    version, or None when redis is not installed.
    """
    try:
        import redis.utils as redis_utils
    except ImportError:
        return None
    current: Callable[[], str] | None = getattr(redis_utils, "get_lib_version", None)
    if current is None:
        return None
    pinned = getattr(current, _PINNED_ATTR, None)
    if pinned is not None:
        return pinned
    version = current()

    def get_lib_version() -> str:
        return version

    setattr(get_lib_version, _PINNED_ATTR, version)
    redis_utils.get_lib_version = get_lib_version
    return version
