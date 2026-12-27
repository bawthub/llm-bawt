"""TASK-2723: a trait learned with a personal bot stays private to that bot."""

from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import Session, SQLModel, create_engine

from llm_bawt.profiles import EntityProfile, EntityType, ProfileAttribute, ProfileManager
from llm_bawt.service.routes import profiles as routes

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


@pytest.fixture
def ask(manager, monkeypatch):
    """Call a profile route as a bot (by its signed turn), or as anyone else with ``bot=None``."""
    manager.get_or_create_profile(U, "sam")
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(routes, "get_profile_manager", lambda _config: manager)
    monkeypatch.setattr(routes, "signed_bot", lambda request: request.headers.get("x-test-bot"))
    app = FastAPI()
    app.include_router(routes.router)
    client = TestClient(app)
    return lambda bot, method, path, **kw: client.request(
        method, path, headers={"x-test-bot": bot} if bot else {}, **kw)


CALLERS = [("helper", {"time_zone"}), ("companion", {"time_zone", "family"}), (None, {"time_zone", "family"})]


@pytest.mark.parametrize(("bot", "expected"), CALLERS)
def test_routes_show_a_bot_only_its_own_private_entries(ask, bot, expected):
    keys = lambda body: {a["key"] for a in body["attributes"]}  # noqa: E731
    assert keys(ask(bot, "GET", "/v1/profiles?entity_type=user").json()["profiles"][0]) == expected
    assert keys(ask(bot, "GET", "/v1/profiles/sam").json()) == expected
    assert keys(ask(bot, "GET", "/v1/profiles/user/sam").json()) == expected
    assert keys(ask(bot, "PATCH", "/v1/profiles/user/sam", json={"color": "#112233"}).json()) == expected
    rows = ask(bot, "GET", "/v1/profiles/attribute?entity_id=sam").json()
    assert keys(rows) == expected and rows["total_count"] == len(expected)


@pytest.mark.parametrize(("bot", "status"), [("helper", 404), ("companion", 200), (None, 200)])
def test_a_bot_cannot_change_or_delete_another_bots_private_entry(ask, manager, bot, status):
    private = manager.get_attribute(U, "sam", "fact", "family").id
    changed = ask(bot, "PATCH", f"/v1/profiles/attribute/{private}", json={"confidence": 0.5})
    deleted = ask(bot, "DELETE", f"/v1/profiles/attribute/{private}")
    assert (changed.status_code, deleted.status_code) == (status, status)
    assert "two sisters" not in changed.text + deleted.text or status == 200
    assert (manager.get_attribute_by_id(private) is None) == (status == 200)
