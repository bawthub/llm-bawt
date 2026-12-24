"""Report synchronous database use on a running asyncio event loop (TASK-3293).

A sync SQLAlchemy checkout on the loop thread blocks every request and stream
the process serves until PostgreSQL answers. The stall watchdog only catches
such calls when one happens to be slow at the moment it samples; this guard
reports each offending call site the first time it runs, so the whole class
shows up in the app log after normal use instead of one page at a time.

In a running service it never changes behaviour: the checkout proceeds, and the
guard only logs. Under pytest it raises instead when application code made the
call, so a route test fails on a new case (TASK-3998). Startup is exempt: the
app's ``lifespan`` runs before anything is served.
"""

from __future__ import annotations

import asyncio
import inspect
import logging
import os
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


# Threads whose loop is shared: the app's main loop and the in-process MCP
# server (background_service names its thread). Other threads run private
# loops (a turn worker's asyncio.run, _run_async), where a sync checkout only
# delays that one caller, so they are not reported (TASK-3313).
SHARED_LOOP_THREAD_NAMES = frozenset({"llm-bawt-mcp"})


def _on_shared_loop_thread() -> bool:
    thread = threading.current_thread()
    return thread is threading.main_thread() or thread.name in SHARED_LOOP_THREAD_NAMES


class SyncDatabaseOnLoop(RuntimeError):
    """Application code used the database on the event loop (tests only)."""


_COROUTINE = inspect.CO_COROUTINE | inspect.CO_ASYNC_GENERATOR
_STARTUP = ("llm_bawt.service.api", "lifespan")


def _app_coroutine() -> bool:
    """Whether the code to blame is the app's own, not startup or the test itself.

    The blame is on the innermost coroutine: the last place that could have
    handed the work to a thread.
    """
    frame = sys._getframe(2)
    while frame is not None:
        if frame.f_code.co_flags & _COROUTINE:
            module = frame.f_globals.get("__name__", "")
            return module.startswith("llm_bawt.") and (module, frame.f_code.co_name) != _STARTUP
        frame = frame.f_back
    return False


def on_checkout(dbapi_connection, connection_record, connection_proxy) -> None:
    if asyncio._get_running_loop() is None:  # C-fast, no exception path
        return
    if not _on_shared_loop_thread():
        return
    frames = _call_site()
    site = frames[0] if frames else "unknown"
    if "PYTEST_CURRENT_TEST" in os.environ and _app_coroutine():
        raise SyncDatabaseOnLoop(
            "database call on the event loop; use asyncio.to_thread: " + " < ".join(frames))
    with _lock:
        if site in _reported or len(_reported) >= _MAX_SITES:
            return
        _reported.add(site)
    logger.warning("sync_db_on_loop site=%s thread=%s stack=%s",
                   site, threading.current_thread().name, " < ".join(frames))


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
