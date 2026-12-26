"""Cancellation-safe off-loop execution; excess work is refused or waits briefly."""
from __future__ import annotations

import asyncio
import threading
from concurrent.futures import ThreadPoolExecutor


# Long enough to outlast a burst of short database checks, and shorter than the
# 5 s a bridge allows its exposure request before it blocks the tool.
BRIEF_WAIT_SECONDS = 3.0


class WorkerBusy(RuntimeError):
    """All execution slots are occupied."""


class BoundedWorker:
    """Cancelled waiters retain their slot until synchronous work actually ends.

    With ``wait_seconds`` a call that finds every slot taken queues for one, in
    arrival order, and is refused only if its work has not started by then.
    Without it, a busy worker refuses at once.
    """

    busy_error = WorkerBusy

    def __init__(self, count: int, name: str, *, wait_seconds: float = 0):
        self._slots = threading.BoundedSemaphore(count)
        self._pool = ThreadPoolExecutor(max_workers=count, thread_name_prefix=name)
        self._wait_seconds = wait_seconds

    async def run(self, function, *args):
        if self._wait_seconds:
            return await self._run_queued(function, *args)
        if not self._slots.acquire(blocking=False):
            raise self.busy_error("busy")
        try:
            future = self._pool.submit(function, *args)
        except BaseException:
            self._slots.release()
            raise
        future.add_done_callback(lambda _: self._slots.release())
        return await asyncio.shield(self._wrap(future))

    async def _run_queued(self, function, *args):
        # The pool has one thread per slot, so its own queue is the wait line.
        future = self._pool.submit(function, *args)
        wrapped = self._wrap(future)
        try:
            await asyncio.wait({wrapped}, timeout=self._wait_seconds)
        except asyncio.CancelledError:
            future.cancel()  # Drops work still in line; started work runs on.
            raise
        # cancel() succeeds only while the work has not started.
        if not wrapped.done() and future.cancel():
            raise self.busy_error("busy")
        return await asyncio.shield(wrapped)

    @staticmethod
    def _wrap(future):
        wrapped = asyncio.wrap_future(future)
        wrapped.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        return wrapped
