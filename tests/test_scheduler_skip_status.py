"""TASK-1727: a task result's skipped/error shape is persisted on the JobRun."""
from __future__ import annotations

import asyncio
from types import SimpleNamespace

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine, select

from llm_bawt.service.scheduler import JobRun, JobScheduler, JobStatus, JobType, ScheduledJob
from llm_bawt.service.tasks import TaskStatus


class _Processor:
    def __init__(self, result):
        self.result = result

    async def process_task(self, task):
        return SimpleNamespace(status=TaskStatus.COMPLETED, result=self.result, error=None)


def _run(result) -> JobRun:
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[ScheduledJob.__table__, JobRun.__table__])
    job = ScheduledJob(job_type=JobType.MEDIA_GC, bot_id="test")
    with Session(engine) as session:
        session.add(job)
        session.commit()
        session.refresh(job)
    scheduler = JobScheduler(engine=engine, task_processor=_Processor(result))
    scheduler._has_new_activity_for_job = lambda _job: (True, None)
    scheduler._create_task_for_job = lambda _job: object()
    asyncio.run(scheduler._execute_single_job(job))
    with Session(engine) as session:
        return session.exec(select(JobRun)).one()


@pytest.mark.parametrize(("result", "expected"), [
    ({"skipped": True, "reason": "No human-authored messages in window"}, JobStatus.SKIPPED),
    ({"skipped": True, "error": "boom"}, JobStatus.FAILED),
    ({"deleted": 2}, JobStatus.SUCCESS),
])
def test_task_result_shape_persists_job_run_status(result, expected):
    run = _run(result)
    assert run.status == expected
    if expected == JobStatus.FAILED:
        assert run.error_message == "boom"


def test_a_run_cut_off_by_shutdown_is_closed_and_its_job_stays_due():
    """F205: it stayed "in progress" for up to an hour beside the rerun."""
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[ScheduledJob.__table__, JobRun.__table__])
    job = ScheduledJob(id="job", job_type=JobType.MEDIA_GC, bot_id="test")
    with Session(engine, expire_on_commit=False) as session:
        session.add(job)
        session.commit()

    async def check():
        working = asyncio.Event()

        async def process_task(_task):
            working.set()
            await asyncio.Event().wait()

        scheduler = JobScheduler(engine=engine, task_processor=SimpleNamespace(process_task=process_task))
        scheduler._has_new_activity_for_job = lambda _job: (True, None)
        scheduler._create_task_for_job = lambda _job: object()
        run = asyncio.create_task(scheduler._execute_single_job(job))
        await working.wait()
        run.cancel()
        await asyncio.gather(run, return_exceptions=True)
        assert run.cancelled()

    asyncio.run(check())
    with Session(engine) as session:
        run = session.exec(select(JobRun)).one()
        assert (run.status, run.finished_at is not None) == (JobStatus.FAILED, True)
        assert run.error_message.startswith("interrupted")
        assert session.get(ScheduledJob, "job").last_run_at is None
