"""TASK-2723: a trait learned with a personal bot stays private to that bot."""

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from llm_bawt.profiles import EntityProfile, EntityType, ProfileAttribute, ProfileManager

U = EntityType.USER


@pytest.fixture
def manager():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[EntityProfile.__table__, ProfileAttribute.__table__])
    m = ProfileManager.__new__(ProfileManager)
    m.engine = engine
    m.set_attribute(U, "sam", "fact", "time_zone", "Eastern Time")
    with Session(engine) as session:
        session.add(ProfileAttribute(entity_type=U, entity_id="sam", category="fact", key="family",
                                     value="Has two sisters", owner_bot_id="companion"))
        session.commit()
    yield m
    engine.dispose()


def test_prompt_summary_shows_private_traits_only_to_their_bot(manager):
    own = manager.get_user_profile_summary("sam", viewer_bot_id="companion")
    agent = manager.get_user_profile_summary("sam", viewer_bot_id="helper")
    shared = manager.get_user_profile_summary("sam")
    assert "two sisters" in own and "Eastern" in own
    assert "two sisters" not in agent and "Eastern" in agent
    assert "two sisters" not in shared


def test_stored_summary_adds_only_the_viewers_private_traits(manager):
    manager.update_profile(U, "sam", summary="Shared summary.")
    assert "two sisters" in manager.get_user_profile_summary("sam", viewer_bot_id="companion")
    assert "two sisters" not in manager.get_user_profile_summary("sam", viewer_bot_id="helper")


def test_list_readers_scope_when_asked_and_operator_sees_all(manager):
    keys = lambda rows: {r.key for r in rows}  # noqa: E731
    assert keys(manager.get_all_attributes(U, "sam")) == {"time_zone", "family"}
    assert keys(manager.get_all_attributes(U, "sam", "helper")) == {"time_zone"}
    assert keys(manager.get_all_attributes(U, "sam", None)) == {"time_zone"}
    assert manager.get_attribute(U, "sam", "fact", "family", "helper") is None
    assert manager.get_attribute(U, "sam", "fact", "family", "companion") is not None
