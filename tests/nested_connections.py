"""Find code that opens a second database connection while holding one (TASK-4371).

When PostgreSQL is slow, a caller that needs two pool connections at once can
wait for one that only another such caller would give back. ``record()`` lists
each case where application code opens a connection while the same thread, or
the coroutine that handed it work, still holds another.

A detached holder doesn't count: it no longer takes a place in the pool.
It watches ``Connection`` rather than pool events, because an in-memory SQLite
pool shares one connection and never reports the second checkout.
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
import sys
import threading
import weakref

import pytest
from sqlalchemy.engine import Connection

_PLUMBING = ("sqlalchemy", "sqlmodel", "contextlib", "llm_bawt.utils.db", "tests.nested_connections")
_FRAMES = 7


@dataclass(frozen=True)
class Nested:
    """Application frames, innermost first, that hold and that open."""

    held: tuple[str, ...]
    opened: tuple[str, ...]

    def __str__(self) -> str:
        return f"{' < '.join(self.opened)}\n    while held by {' < '.join(self.held)}"


def _application_frames() -> tuple[str, ...]:
    """The app frames of this call, or nothing when a test made it itself."""
    frame = sys._getframe(2)
    out: list[str] = []
    while frame is not None and len(out) < _FRAMES:
        module = frame.f_globals.get("__name__", "")
        if module.startswith("llm_bawt.") and not module.startswith(_PLUMBING):
            out.append(f"{module}.{frame.f_code.co_name}:{frame.f_lineno}")
        elif not out and not module.startswith(_PLUMBING):
            return ()
        frame = frame.f_back
    return tuple(out)


@contextmanager
def record():
    """Yield the list that collects every ``Nested`` opened inside the block."""
    found: list[Nested] = []
    by_thread = threading.local()
    by_context: ContextVar[tuple] = ContextVar("open_connections", default=())
    real_init = Connection.__init__

    def still_open(entries):
        live = []
        for ref, frames in entries:
            connection = ref()
            if connection is not None and not connection.closed and not connection.connection.is_detached:
                live.append((ref, frames))
        return tuple(live)

    def watched_init(self, engine, connection=None, *args, **kwargs):
        frames = _application_frames()
        own = still_open(getattr(by_thread, "entries", ()))
        inherited = still_open(by_context.get())
        if frames:
            # One finding per open: the outermost holder is the one to fix.
            for ref, held in (*inherited, *own):
                if held and ref().engine.pool is engine.pool:
                    found.append(Nested(held, frames))
                    break
        real_init(self, engine, connection, *args, **kwargs)
        entry = (weakref.ref(self), frames)
        by_thread.entries = (*own, entry)
        by_context.set((*inherited, entry))

    Connection.__init__ = watched_init
    try:
        yield found
    finally:
        Connection.__init__ = real_init


@pytest.fixture
def one_connection_at_a_time():
    """Fail a test whose application code needs two pool connections at once."""
    with record() as found:
        yield
    # A process's first use loads the prompt catalog and the bot list; startup does both.
    found = [nested for nested in found if not any(
        name in frame for frame in nested.opened for name in ("._seed_defaults_once:", "._load_bots_config"))]
    assert not found, "\n".join(map(str, found))
