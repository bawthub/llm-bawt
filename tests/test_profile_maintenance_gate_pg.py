"""TASK-4049: profile maintenance runs only when there are new facts to curate."""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from sqlmodel import Session, SQLModel

from llm_bawt.profiles import (
    STATUS_CANDIDATE, STATUS_LIVE, STATUS_RETIRED, EntityProfile, EntityType, ProfileAttribute,
    ProfileManager,
)
from llm_bawt.service.scheduler import JobScheduler, JobType, ScheduledJob
from tests.private_postgres import private_module_db, private_pg  # noqa: F401
from tests.test_alembic_ops_store_pg import make_db  # noqa: F401

pytestmark = [pytest.mark.integration]


@pytest.fixture
def engine(make_db, monkeypatch):  # noqa: F811
    engine = make_db()
    SQLModel.metadata.create_all(engine, tables=[ProfileAttribute.__table__, EntityProfile.__table__])
    manager = ProfileManager.__new__(ProfileManager)
    manager.engine = engine
    monkeypatch.setattr("llm_bawt.service.dependencies.get_profile_manager", lambda _config: manager)
    return engine


def _add(engine, status, entity_type=EntityType.USER, entity_id="sam"):
    with Session(engine) as session:
        session.add(ProfileAttribute(entity_type=entity_type, entity_id=entity_id, category="fact",
                                     key="city", value="Boston", status=status))
        session.commit()


def _gate(engine, entity_type="user"):
    job = ScheduledJob(job_type=JobType.PROFILE_MAINTENANCE, bot_id="*",
                       config_json=json.dumps({"entity_id": "sam", "entity_type": entity_type}))
    return JobScheduler(engine, SimpleNamespace(config=None))._has_new_activity_for_job(job)


def test_a_profile_with_nothing_new_is_skipped(engine, caplog):
    _add(engine, STATUS_LIVE)
    _add(engine, STATUS_RETIRED)
    _add(engine, STATUS_CANDIDATE, entity_id="alex")
    _add(engine, STATUS_CANDIDATE, entity_type=EntityType.BOT)
    assert _gate(engine) == (False, "No new profile facts to review")
    assert "Activity-gate check failed" not in caplog.text


@pytest.mark.parametrize("entity_type", list(EntityType))
def test_a_new_fact_runs_the_job(engine, entity_type):
    _add(engine, STATUS_CANDIDATE, entity_type=entity_type)
    assert _gate(engine, entity_type.value) == (True, "1 new profile fact(s) to review")
