"""The ``api_auth_mode`` setting, resolved so that failures never open the API.

Contract (design rev 3, reviewed under TASK-2380):

* The global runtime setting ``api_auth_mode`` (``off|log|enforce``) is read
  through a 5 s cache. ``LLM_BAWT_API_AUTH_MODE`` is only the default for a
  store that was read successfully and has no row.
* A read error never changes the effective mode: a warm cache keeps the last
  value read; before the first successful read the mode is ``unresolved``,
  which the middleware treats as enforce-with-503.
* Only a successful read of ``off`` (the rollback write) lowers the mode.
* ``LLM_BAWT_API_AUTH_MODE_FORCE=off|log|enforce`` overrides everything, for an
  operator running without the database; it is logged at startup.
"""

from __future__ import annotations

import asyncio
import logging
import os
import threading
import time
from collections.abc import Callable, Mapping
from typing import Any

logger = logging.getLogger(__name__)

SETTING_KEY = "api_auth_mode"
DENYLIST_KEY = "api_auth_denylist"
MODE_ENV = "LLM_BAWT_API_AUTH_MODE"
FORCE_ENV = "LLM_BAWT_API_AUTH_MODE_FORCE"
MODES = ("off", "log", "enforce")
UNRESOLVED = "unresolved"
TTL_SECONDS = 5.0


def _parse(value: Any) -> str | None:
    text = str(value).strip().lower() if value is not None else ""
    return text if text in MODES else None


class ModeResolver:
    def __init__(self, settings: Callable[[], Mapping[str, Any]], *,
                 environ: Mapping[str, str] | None = None,
                 setting_key: str = SETTING_KEY, mode_env: str = MODE_ENV,
                 force_env: str = FORCE_ENV,
                 ttl: float = TTL_SECONDS, clock: Callable[[], float] = time.monotonic):
        env = os.environ if environ is None else environ
        self._settings = settings
        self._ttl = ttl
        self._clock = clock
        self._key = setting_key
        self._default = _parse(env.get(mode_env)) or "off"
        self._force = _parse(env.get(force_env))
        if (env.get(force_env) or "").strip() and self._force is None:
            logger.error("%s=%r is not a mode; ignored", force_env, env.get(force_env))
        if self._force:
            logger.warning("API auth mode forced to %r by %s; the database setting is ignored",
                           self._force, force_env)
        self._lock = threading.Lock()
        self._mode: str | None = None  # last successfully read mode
        self._denylist: frozenset[str] = frozenset()
        self._read_at: float | None = None
        self._failing = False

    def _refresh(self) -> None:
        now = self._clock()
        if self._read_at is not None and now - self._read_at < self._ttl:
            return
        with self._lock:
            if self._read_at is not None and now - self._read_at < self._ttl:
                return
            try:
                values = self._settings() or {}
            except Exception as error:  # keep last-known-good; never fall back to env
                if not self._failing:
                    logger.error("API auth settings unreadable (%s); keeping mode %s",
                                 type(error).__name__, self._mode or UNRESOLVED)
                self._failing = True
                self._read_at = self._clock()  # retry after one TTL, not every request
                return
            # Only an absent key takes the default; a present value that isn't a
            # mode (JSON null included) is garbled and must not open anything.
            raw = values.get(self._key)
            mode = self._default if self._key not in values else _parse(raw)
            if mode is None:  # a garbled row must not open anything
                logger.error("%s=%r is not a mode; treating as enforce", self._key, raw)
                mode = "enforce"
            deny = values.get(DENYLIST_KEY, [])
            if isinstance(deny, list):
                self._denylist = frozenset(str(p) for p in deny)
            else:  # a garbled denylist keeps the last good one, never empties it
                logger.error("%s is not a list; keeping the previous denylist", DENYLIST_KEY)
            if mode == "off" and self._mode != "off":
                logger.warning("%s is off: login checks are disabled, so anyone who can reach this "
                               "port can read chats and drive agents (docs/API_AUTH.md)", self._key)
            if self._failing:
                logger.info("API auth settings readable again; mode %s", mode)
            self._mode, self._read_at, self._failing = mode, self._clock(), False

    async def aresolve(self) -> tuple[str, frozenset[str]]:
        """This request's (mode, denylist), read off the event loop (TASK-2672).

        The settings read is a synchronous DB query; on the loop thread it
        stalled every request behind it. A stale cache refreshes in a worker
        thread, and the answer comes from that one refresh: no synchronous
        fallback re-reads on the loop. Forced mode and last-known-good hold.
        """
        if self._force == "off":  # forced off: nothing is checked, nothing read
            return "off", self._denylist
        if self._read_at is None or self._clock() - self._read_at >= self._ttl:
            await asyncio.to_thread(self._refresh)
        return (self._force or self._mode or UNRESOLVED), self._denylist

    def mode(self) -> str:
        if self._force:
            return self._force
        self._refresh()
        return self._mode or UNRESOLVED

    def denylist(self) -> frozenset[str]:
        self._refresh()
        return self._denylist
