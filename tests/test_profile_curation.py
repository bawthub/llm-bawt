"""TASK-1720: which saved facts a profile uses, and whose they are."""

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from llm_bawt.profiles import (
    STATUS_LIVE, EntityProfile, EntityType, ProfileAttribute,
    ProfileManager,
)

U = EntityType.USER


@pytest.fixture
def pm():
    engine = create_engine("sqlite://", poolclass=StaticPool,
                           connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[ProfileAttribute.__table__,
                                                 EntityProfile.__table__])
    manager = ProfileManager.__new__(ProfileManager)
    manager.engine = engine
    return manager


def test_get_attribute_prefers_viewers_private_value_over_newer_shared_twin(pm):
    from datetime import datetime, timezone

    with Session(pm.engine) as session:
        for owner, value, day in [(None, "black", 3), ("example-bot", "green", 2),
                                  ("example-bot", "mint", 1)]:
            session.add(ProfileAttribute(
                entity_type=U, entity_id="alex", category="preferences", key="tea",
                value=value, owner_bot_id=owner, status=STATUS_LIVE,
                updated_at=datetime(2026, 1, day, tzinfo=timezone.utc),
            ))
        session.commit()

    key = (U, "alex", "preferences", "tea")
    assert pm.get_attribute(*key, viewer_bot_id="example-bot").value == "green"
    assert pm.get_attribute(*key, viewer_bot_id="other-bot").value == "black"
    assert pm.get_attribute(*key, viewer_bot_id=None).value == "black"


def test_profile_editor_preserves_private_owner_and_shared_twin(pm):
    from llm_bawt.service.dependencies import attribute_to_response

    pm.get_or_create_profile(U, "alex")
    with Session(pm.engine) as session:
        private = ProfileAttribute(entity_type=U, entity_id="alex", category="preferences",
                                   key="tea", value="green", owner_bot_id="example-bot",
                                   status=STATUS_LIVE)
        session.add(private)
        session.commit()
        session.refresh(private)
        private_id = private.id

    shared = pm.set_attribute(U, "alex", "preferences", "tea", "black")
    assert shared.id != private_id
    rows = {a.id: attribute_to_response(a) for a in pm.get_all_attributes(U, "alex")}
    assert rows[shared.id].owner_bot_id is None
    assert rows[private_id].owner_bot_id == "example-bot"
    assert rows[private_id].value == "green"
    assert pm.update_attribute_by_id(private_id, value="mint").owner_bot_id == "example-bot"
    assert pm.delete_attribute_by_id(private_id)
    assert [a.value for a in pm.get_all_attributes(U, "alex")] == ["black"]


def _summary_profile(pm, summary="Legacy summary text.\nSecond line."):
    profile, _ = pm.get_or_create_profile(U, "alex")
    with Session(pm.engine) as session:
        row = session.get(EntityProfile, profile.id)
        row.display_name = "Alex"
        row.summary = summary
        session.add(row)
        session.commit()


def test_only_live_facts_are_shown(pm):
    _summary_profile(pm)
    pm.set_attribute(U, "alex", "preference", "replies", "Short answers", source="explicit")
    with Session(pm.engine) as session:
        session.add(ProfileAttribute(entity_type=U, entity_id="alex", category="fact", key="age",
                                     value="45-year-old", status="retired"))
        session.commit()

    text = pm.get_user_profile_summary("alex")
    assert "Short answers" in text
    assert "Legacy summary" not in text
    assert "45-year-old" not in text
