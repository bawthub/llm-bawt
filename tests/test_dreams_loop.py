"""The scheduler looks for bots owed a dream on its own timer (TASK-4061)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from llm_bawt.service.jobs import dreams
from llm_bawt.service.scheduler import JobScheduler


def test_a_failed_look_does_not_end_the_dreams(monkeypatch):
    looks, dreamed = [], []

    def owed(service):
        looks.append(service)
        if len(looks) == 1:
            raise RuntimeError("database away")
        return ["al", "bo"]

    async def process_task(task):
        dreamed.append((task.task_type.value, task.bot_id))

    monkeypatch.setattr(dreams, "bots_owed_a_dream", owed)
    monkeypatch.setattr(dreams, "CHECK_SECONDS", 0)
    service = SimpleNamespace(process_task=process_task)
    scheduler = JobScheduler(engine=None, task_processor=service)

    async def scenario():
        scheduler._running = True
        loop = asyncio.create_task(scheduler._run_dreams_loop())
        while len(dreamed) < 2:
            await asyncio.sleep(0.01)
        loop.cancel()

    asyncio.run(asyncio.wait_for(scenario(), 5))
    assert looks[0] is service
    assert dreamed[:2] == [("dreams", "al"), ("dreams", "bo")]
