"""Read each stored value once while building one prompt."""
from __future__ import annotations

from collections.abc import Callable, Hashable, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any



class _Reads:
    """What was read so far. Work started inside a build copies its context and can
    outlive it, so an ended build must stop answering."""

    def __init__(self) -> None:
        self.held: dict[Hashable, Any] = {}
        self.open = True


_reads: ContextVar[_Reads | None] = ContextVar("reads_once", default=None)


def _current() -> _Reads | None:
    reads = _reads.get()
    return reads if reads is not None and reads.open else None


@contextmanager
def reads_once() -> Iterator[None]:
    """Answer a repeated ``read_once`` from its first read until this ends.

    Building a prompt looks up many texts and settings, some of them over and
    over; this also keeps an edit saved halfway through from landing in half of
    it. Works as a decorator, and nests.
    """
    if _current() is not None:
        yield
        return
    reads = _Reads()
    token = _reads.set(reads)
    try:
        yield
    finally:
        reads.open = False
        _reads.reset(token)


def reading_once() -> bool:
    return _current() is not None


def read_once(key: Hashable, read: Callable[[], Any]) -> Any:
    """``read()``, or what it returned before for ``key`` inside the same ``reads_once``."""
    reads = _current()
    if reads is None:
        return read()
    held = reads.held
    if key in held:
        return held[key]
    value = read()
    held[key] = value
    return value


def forget_reads() -> None:
    """After a write: what was read before it may no longer hold."""
    reads = _current()
    if reads is not None:
        reads.held = {}
