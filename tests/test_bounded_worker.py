"""A briefly busy worker makes callers wait in line instead of refusing them."""
import asyncio
import threading

import pytest

from llm_bawt.utils.bounded_worker import BoundedWorker, WorkerBusy


@pytest.fixture
def make_worker():
    made = []

    def make(count, **kwargs):
        made.append(BoundedWorker(count, "bounded-test", **kwargs))
        return made[-1]

    yield make
    for worker in made:
        worker._pool.shutdown(wait=True)


async def _occupy(worker, gate):
    """Fill the worker's only slot; returns once the work is running."""
    started = threading.Event()

    def hold():
        started.set()
        return gate.wait(10)

    task = asyncio.create_task(worker.run(hold))
    assert await asyncio.to_thread(started.wait, 10)
    return task


@pytest.mark.asyncio
async def test_a_waiting_call_runs_when_a_slot_frees(make_worker):
    worker, gate = make_worker(1, wait_seconds=10), threading.Event()
    held = await _occupy(worker, gate)
    waiting = asyncio.create_task(worker.run(lambda: "ran"))
    await asyncio.sleep(0)
    assert not waiting.done()
    gate.set()
    assert await waiting == "ran" and await held


@pytest.mark.asyncio
async def test_work_that_never_got_a_slot_is_refused_and_never_runs(make_worker):
    worker, gate, ran = make_worker(1, wait_seconds=0.01), threading.Event(), []
    held = await _occupy(worker, gate)
    try:
        with pytest.raises(WorkerBusy):
            await worker.run(ran.append, "late")
    finally:
        gate.set()
    # Started work outlives the wait: the limit is on queueing, not running.
    assert await held
    assert await worker.run(lambda: "next") == "next"
    assert ran == []


@pytest.mark.asyncio
async def test_a_cancelled_waiter_leaves_the_line(make_worker):
    worker, gate, ran = make_worker(1, wait_seconds=10), threading.Event(), []
    held = await _occupy(worker, gate)
    waiting = asyncio.create_task(worker.run(ran.append, "cancelled"))
    await asyncio.sleep(0)
    waiting.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiting
    gate.set()
    assert await held
    assert await worker.run(lambda: "next") == "next"
    assert ran == []


@pytest.mark.asyncio
async def test_without_a_wait_a_busy_worker_refuses_at_once(make_worker):
    worker, gate = make_worker(1), threading.Event()
    held = await _occupy(worker, gate)
    try:
        with pytest.raises(WorkerBusy):
            await worker.run(lambda: 1)
    finally:
        gate.set()
    assert await held
