"""The scheduler tables, built from the row models, for tests that don't run the migrations."""

from __future__ import annotations

from unittest.mock import patch
from uuid import uuid4

from sqlmodel import SQLModel

from llm_bawt.service.scheduled_prompts.management import PromptManagement
from llm_bawt.service.scheduled_prompts.models import PromptOccurrence, PromptSchedule
from llm_bawt.service.scheduler import JobRun, ScheduledJob

MODELS = (ScheduledJob, JobRun, PromptSchedule, PromptOccurrence)


def create_scheduler_tables(engine) -> None:
    SQLModel.metadata.create_all(engine, tables=[model.__table__ for model in MODELS])


def create_schedule(engine, *, timing, now, owner="owner", bot_id="test", name="Test",
                    prompt="Saved prompt", creator_bot_id=None, **fields) -> str:
    """Create a schedule the way the API does, as if at ``now``; returns its id."""
    from llm_bawt.service.routes.prompt_schedules import CreateSchedule

    request = CreateSchedule(idempotency_key=uuid4(), bot_id=bot_id, name=name, prompt=prompt,
                             timing=timing, **fields)
    with patch("llm_bawt.service.scheduled_prompts.management.now_utc", lambda: now):
        return PromptManagement(engine).create(owner, request, creator_bot_id=creator_bot_id)["id"]
