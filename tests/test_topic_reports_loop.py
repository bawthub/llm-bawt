"""The scheduler looks for due topic reports on its own timer (TASK-4073)."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

from llm_bawt.service.jobs import topic_reports
from llm_bawt.service.scheduler import JobScheduler


def test_reports_run_only_when_due_and_survive_a_failed_look(monkeypatch):
    looks, ran = [], []

    def any_due(service):
        looks.append(service)
        if len(looks) == 1:
            raise RuntimeError("database away")
        return len(looks) == 3

    async def process_task(task):
        ran.append((task.task_type.value, len(looks)))

    monkeypatch.setattr(topic_reports, "any_due", any_due)
    monkeypatch.setattr(topic_reports, "CHECK_SECONDS", 0)
    service = SimpleNamespace(process_task=process_task)
    scheduler = JobScheduler(engine=None, task_processor=service)

    async def scenario():
        scheduler._running = True
        loop = asyncio.create_task(scheduler._run_topic_reports_loop())
        while len(looks) < 5:
            await asyncio.sleep(0.01)
        loop.cancel()

    asyncio.run(asyncio.wait_for(scenario(), 5))
    assert looks[0] is service
    assert ran == [("topic_reports", 3)]
