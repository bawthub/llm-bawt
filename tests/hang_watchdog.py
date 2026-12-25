"""A test that runs too long prints every thread's stack, so a hang names itself.

This replaces pytest's ``faulthandler_timeout`` (TASK-4029). That option uses
``faulthandler.dump_traceback_later``, whose C thread reads the other threads'
stacks without holding the GIL. When the hung test is a busy loop, its frames
are freed while they are being read and Python itself segfaults, which hides
the test's name instead of printing it. Here a Python thread does the dump, so
it holds the GIL and nothing moves under it.

The one hang it can't report is C code that never releases the GIL.
"""

from __future__ import annotations

import _thread
from collections.abc import Iterator
import contextlib
import faulthandler
import os

from _pytest.faulthandler import fault_handler_stderr_fd_key
import pytest

INI = "hang_dump_seconds"
FAIL_INI = "hang_fail_seconds"


@contextlib.contextmanager
def watch(name: str, seconds: float, fd: int, *, exit: bool = False) -> Iterator[None]:
    """Dump all stacks to ``fd`` if the block is still running after ``seconds``."""
    # A lock's timeout is counted in C, so a test's fake clock can't change it.
    # A raw thread keeps this out of threading.enumerate(), which tests inspect.
    running = _thread.allocate_lock()
    running.acquire()

    def wait() -> None:
        if running.acquire(timeout=seconds):
            return
        with contextlib.suppress(OSError):  # the run ended and closed fd
            os.write(fd, f"\nStill running after {seconds:g}s: {name}\n".encode())
            faulthandler.dump_traceback(file=fd, all_threads=True)
        if exit:
            os._exit(1)

    _thread.start_new_thread(wait, ())
    try:
        yield
    finally:
        running.release()


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addini(INI, "print every thread's stack when a test runs longer than this (0: never)", default="0")
    parser.addini(FAIL_INI, "end the process when a test runs longer than this", default="300")


@pytest.hookimpl(wrapper=True, trylast=True)
def pytest_runtest_protocol(item: pytest.Item):
    seconds = float(item.config.getini(INI))
    if seconds <= 0:
        return (yield)
    fd = item.config.stash[fault_handler_stderr_fd_key]
    # Under pytest-xdist the worker that exits is replaced and this test is reported failed.
    with watch(item.nodeid, seconds, fd), watch(item.nodeid, float(item.config.getini(FAIL_INI)), fd, exit=True):
        return (yield)
