"""The scheduler looks for bots owed a dream on its own timer (TASK-4061)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from llm_bawt.service.jobs import dreams
from llm_bawt.service.runtime_health import check_loops, start_loop, stop_loops
from llm_bawt.service.scheduler import JobScheduler
from llm_bawt.service.tasks import TaskResult, TaskStatus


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


def test_a_failed_dream_shows_in_the_health_checks_until_one_works(monkeypatch):
    """The task runner answers a failure instead of raising it (TASK-4168)."""
    outcomes = {"al": [TaskStatus.FAILED, TaskStatus.COMPLETED], "bo": [TaskStatus.COMPLETED] * 2}
    seen = []

    def owed(service):
        seen.append(check_loops())
        return ["al", "bo"] if outcomes["al"] else []

    async def process_task(task):
        status = outcomes[task.bot_id].pop(0)
        return TaskResult(task.task_id, status, error="no model" if status is TaskStatus.FAILED else None)

    monkeypatch.setattr(dreams, "bots_owed_a_dream", owed)
    monkeypatch.setattr(dreams, "CHECK_SECONDS", 0)
    scheduler = JobScheduler(engine=None, task_processor=SimpleNamespace(process_task=process_task))

    async def scenario():
        scheduler._running = True
        start_loop("dreams", scheduler._run_dreams_loop())
        while len(seen) < 3:
            await asyncio.sleep(0.01)
        await stop_loops()

    asyncio.run(asyncio.wait_for(scenario(), 5))
    assert outcomes == {"al": [], "bo": []}  # one bot's failure never holds up the next
    assert [check["status"] for check in seen[:3]] == ["ok", "degraded", "ok"]
    assert "no model" in seen[1]["reason"]
