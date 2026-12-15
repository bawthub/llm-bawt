"""Report synchronous database use on a running asyncio event loop (TASK-3293).

A sync SQLAlchemy checkout on the loop thread blocks every request and stream
the process serves until PostgreSQL answers. The stall watchdog only catches
such calls when one happens to be slow at the moment it samples; this guard
reports each offending call site the first time it runs, so the whole class
shows up in the app log after normal use instead of one page at a time.

It never changes behaviour: the checkout proceeds, and the guard only logs.
"""

from __future__ import annotations

import asyncio
import logging
import sys
import threading

from sqlalchemy import event
from sqlalchemy.engine import Engine

logger = logging.getLogger(__name__)

# Frames from these modules are plumbing, not the caller to fix.
_SKIP_PREFIXES = ("sqlalchemy", "sqlmodel", "llm_bawt.utils.db", "llm_bawt.utils.loop_db_guard",
                  "contextlib", "psycopg2")
_MAX_SITES = 200
_MAX_FRAMES = 6

_reported: set[str] = set()
_lock = threading.Lock()


def _call_site(skip: int = 2) -> list[str]:
    """Return the first application frames above the SQLAlchemy plumbing."""
    frame = sys._getframe(skip)
    out: list[str] = []
    while frame is not None and len(out) < _MAX_FRAMES:
        module = frame.f_globals.get("__name__", "")
        if not module.startswith(_SKIP_PREFIXES):
            out.append(f"{module}.{frame.f_code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    return out


def on_checkout(dbapi_connection, connection_record, connection_proxy) -> None:
    if asyncio._get_running_loop() is None:  # C-fast, no exception path
        return
    frames = _call_site()
    site = frames[0] if frames else "unknown"
    with _lock:
        if site in _reported or len(_reported) >= _MAX_SITES:
            return
        _reported.add(site)
    logger.warning("sync_db_on_loop site=%s stack=%s", site, " < ".join(frames))


def install(engine: Engine) -> None:
    """Attach the guard to ``engine``'s pool checkout."""
    if not event.contains(engine, "checkout", on_checkout):
        event.listen(engine, "checkout", on_checkout)


def reported_sites() -> set[str]:
    with _lock:
        return set(_reported)


def reset_for_tests() -> None:
    with _lock:
        _reported.clear()
