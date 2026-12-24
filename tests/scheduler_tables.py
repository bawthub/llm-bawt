"""The scheduler tables, built from the row models, for tests that don't run the migrations."""

from __future__ import annotations

from sqlmodel import SQLModel

from llm_bawt.service.prompt_schedule_models import PromptOccurrence, PromptSchedule
from llm_bawt.service.scheduler import JobRun, ScheduledJob

MODELS = (ScheduledJob, JobRun, PromptSchedule, PromptOccurrence)


def create_scheduler_tables(engine) -> None:
    SQLModel.metadata.create_all(engine, tables=[model.__table__ for model in MODELS])
