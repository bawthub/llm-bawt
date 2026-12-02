"""TASK-2723: a trait learned with a personal bot stays private to that bot."""

from types import SimpleNamespace

import pytest
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

from llm_bawt.memory import profile_maintenance
from llm_bawt.mcp_server import extraction
from llm_bawt.profiles import (
    STATUS_CANDIDATE, STATUS_LIVE, EntityProfile, EntityType, ProfileAttribute, ProfileManager,
)

U = EntityType.USER


@pytest.fixture
def manager():
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[EntityProfile.__table__, ProfileAttribute.__table__])
    m = ProfileManager.__new__(ProfileManager)
    m.engine = engine
    m.set_attribute(U, "sam", "fact", "time_zone", "Eastern Time")
    private = m.add_candidate(U, "sam", "fact", "family", "Has two sisters", 0.9, "extracted",
                              owner_bot_id="companion")
    m.apply_curation(U, "sam", [{"id": private.id, "status": STATUS_LIVE}],
                     {private.id: ProfileManager.curation_snapshot(private)})
    yield m
    engine.dispose()


def test_prompt_summary_shows_private_traits_only_to_their_bot(manager):
    own = manager.get_user_profile_summary("sam", curated=True, viewer_bot_id="companion")
    agent = manager.get_user_profile_summary("sam", curated=True, viewer_bot_id="helper")
    shared = manager.get_user_profile_summary("sam", curated=True)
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


def test_owner_follows_the_bot_type(monkeypatch):
    bots = {"companion": SimpleNamespace(slug="companion", bot_type="chat"),
            "helper": SimpleNamespace(slug="helper", bot_type="agent")}
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda _c: SimpleNamespace(get_bot=bots.get))
    assert extraction.private_owner("companion", object()) == "companion"
    assert extraction.private_owner("helper", object()) is None
    assert extraction.private_owner("missing", object()) is None
    assert extraction.private_owner(None, object()) is None


def test_curation_never_mixes_owners(manager):
    shared = manager.add_candidate(U, "sam", "fact", "family", "Visited family", 0.9, "extracted")
    seen: list[set[str]] = []

    def query(messages, **_kw):
        text = messages[0].content
        seen.append({k for k in ("two sisters", "Visited family", "Eastern") if k in text})
        return '{"ops": []}'

    service = profile_maintenance.ProfileCurationService(manager, SimpleNamespace(query=query))
    monkeypatch_prompt = profile_maintenance.get_profile_curation_prompt
    try:
        profile_maintenance.get_profile_curation_prompt = lambda live, candidates: live + candidates
        service.run("sam")
    finally:
        profile_maintenance.get_profile_curation_prompt = monkeypatch_prompt
    # Only the shared group has a candidate; it never sees the private live trait.
    assert seen == [{"Visited family", "Eastern"}]
    assert shared.status == STATUS_CANDIDATE
