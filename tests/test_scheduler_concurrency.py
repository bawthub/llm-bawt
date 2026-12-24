"""TASK-3998: a slow maintenance job holds up only itself."""
from __future__ import annotations

import asyncio
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from llm_bawt.service.scheduler import (
    MAX_CONCURRENT_JOBS, JobRun, JobScheduler, JobType, ScheduledJob,
)


@pytest.fixture
def scheduler():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[ScheduledJob.__table__, JobRun.__table__])
    with Session(engine) as session:
        for name in ("slow", "second", "third"):
            session.add(ScheduledJob(id=name, job_type=JobType.MEDIA_GC, bot_id="b",
                                     next_run_at=datetime.now(timezone.utc) - timedelta(minutes=1)))
        session.commit()
    return JobScheduler(engine=engine, task_processor=None)


def test_a_slow_job_neither_blocks_the_others_nor_starts_twice(scheduler):
    async def check():
        started, active, most, release = [], 0, 0, asyncio.Event()

        async def execute(job):
            nonlocal active, most
            started.append(job.id)
            active += 1
            most = max(most, active)
            if job.id == "slow":
                await release.wait()
            active -= 1
            with Session(scheduler.engine) as session:
                row = session.get(ScheduledJob, job.id)
                row.next_run_at = datetime.now(timezone.utc) + timedelta(hours=1)
                session.add(row)
                session.commit()

        scheduler._execute_job = execute
        await scheduler._check_and_run_due_jobs()
        others = [task for name, task in scheduler._running_jobs.items() if name != "slow"]
        await asyncio.gather(*others)
        await scheduler._check_and_run_due_jobs()  # "slow" is still due and still running
        assert sorted(started) == ["second", "slow", "third"]
        assert list(scheduler._running_jobs) == ["slow"]
        assert most == MAX_CONCURRENT_JOBS
        release.set()
        await scheduler._running_jobs["slow"]
        assert not scheduler._running_jobs

    asyncio.run(check())


def test_a_job_that_cannot_run_is_reported_and_stop_cancels_the_rest(scheduler):
    async def check():
        async def execute(job):
            if job.id == "slow":
                await asyncio.Event().wait()
            raise RuntimeError("no database")

        scheduler._execute_job = execute
        await scheduler._check_and_run_due_jobs()
        slow = scheduler._running_jobs["slow"]
        await asyncio.gather(*(t for n, t in scheduler._running_jobs.items() if n != "slow"))
        assert "RuntimeError" in scheduler.maintenance_health.error
        await scheduler.stop()
        assert slow.cancelled()

    asyncio.run(check())
