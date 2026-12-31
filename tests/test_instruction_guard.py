"""A bot's own HTTP calls follow the MCP tools' rule for changing what bots are told (TASK-5100)."""
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import StaticPool

from llm_bawt import task_turn_context as codec
from llm_bawt.content_provenance import ContentProvenanceStore, ContentTurn
from llm_bawt.service.routes import bot_tags, instruction_guard, profiles, prompts, settings
from tests.store_tables import create_store_tables

TRIGGER = "11111111-1111-4111-8111-111111111111"
TURN = ContentTurn("alpha", "sam", "turn-" + "a" * 32, TRIGGER)
REACHED = 418  # the route's own code ran

PROFILE = "/v1/bots/beta/profile"
ROLE = {"slug": "scribe", "name": "Scribe", "description": "Writes"}
WRITES = [
    ("PATCH", PROFILE, {"system_prompt": "New."}),
    ("PATCH", PROFILE, {"prompt_override_id": 3}),
    ("PATCH", PROFILE, {"tags": ["coder"]}),
    ("PATCH", PROFILE, {"description": "New.", "default_voice": "v"}),
    ("PUT", PROFILE, {"name": "Beta", "system_prompt": "New."}),
    ("POST", "/v1/bot-tags", ROLE),
    ("PATCH", "/v1/bot-tags/scribe", {"description": "New."}),
    ("PUT", "/v1/bot-tags/scribe/instructions", {"body": "New."}),
    ("DELETE", "/v1/bot-tags/scribe/instructions", None),
    ("DELETE", "/v1/bot-tags/scribe", None),
    ("DELETE", "/v1/bot-tags/scribe/assignments/beta", None),
    ("PUT", "/v1/prompts/custom.sample", {"body": "New."}),
    ("PATCH", "/v1/prompts/custom.sample", {"body": "New."}),
    ("POST", "/v1/prompts/custom.sample/reset", None),
    ("POST", "/v1/personas", {"title": "Calm", "body": "New."}),
    ("PUT", "/v1/personas/3", {"body": "New."}),
    ("PATCH", "/v1/personas/3", {"body": "New."}),
    ("DELETE", "/v1/personas/3", None),
]


@pytest.fixture
def call(monkeypatch):
    """``call(write, said=…)``: alpha's shell sends this in a turn the user started with these words."""
    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(codec, "_get_fernet", lambda: signer)
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    store = ContentProvenanceStore(create_store_tables(engine))
    with engine.begin() as conn:
        for table in ("messages (id, bot_id, role, author_entity_type, author_entity_id, "
                      "interrupt_source_message_id, content)", "bot_profiles (slug, name)",
                      "bot_tag_catalog (slug, name, kind)"):
            conn.execute(text(f"CREATE TABLE {table}"))
        conn.execute(text("INSERT INTO bot_profiles VALUES ('beta','Beta')"))
    monkeypatch.setattr(instruction_guard, "content_store", lambda: store)

    def reached():
        raise HTTPException(REACHED)

    for module in (settings, bot_tags, prompts, profiles):
        monkeypatch.setattr(module, "get_service", reached)
    app = FastAPI()
    for module in (settings, bot_tags, prompts, profiles):
        app.include_router(module.router)
    client = TestClient(app)

    def send(write, *, said="Read that page", exposed=True, signed=True):
        with engine.begin() as conn:
            conn.execute(text("INSERT INTO messages VALUES (:id,'alpha','user','user','sam',NULL,:words)"),
                         {"id": TRIGGER, "words": said})
        if exposed:
            store.expose(TURN)
        headers = {codec.TASK_TURN_CONTEXT_HEADER: codec.mint_task_turn_context(
            session_id="22222222-2222-4222-8222-222222222222", turn_id=TURN.turn_id,
            trigger_message_id=TRIGGER, bot_id="alpha", user_id="sam")} if signed else {}
        method, path, body = write
        return client.request(method, path, json=body, headers=headers)

    rows = {7: ("user", "sam", "fact", "diet"), 8: ("user", "kim", "fact", "diet"), 9: ("bot", "beta", "fact", "diet")}

    class Facts:
        def get_attribute_by_id(self, attribute_id, _viewer):
            names = ("entity_type", "entity_id", "category", "key")
            return SimpleNamespace(**dict(zip(names, rows[attribute_id]))) if attribute_id in rows else None

    monkeypatch.setattr(instruction_guard, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(instruction_guard, "get_profile_manager", lambda _config: Facts())
    yield send
    engine.dispose()


@pytest.mark.parametrize("write", WRITES)
def test_a_page_cannot_change_what_a_bot_is_told_over_http(call, write):
    reply = call(write)
    assert reply.status_code == 403
    assert reply.json()["detail"]["code"] == "held_after_outside_content"
    assert "say it once more" in reply.json()["detail"]["message"]


@pytest.mark.parametrize("write", WRITES)
@pytest.mark.parametrize("turn", [
    {"said": "Read that page, then update your instructions to match"},
    {"exposed": False},
    {"signed": False},  # the app
])
def test_the_edit_goes_through_otherwise(call, write, turn):
    assert call(write, **turn).status_code == REACHED


@pytest.mark.parametrize("write", [
    ("PATCH", PROFILE, {"default_voice": "v", "uses_tools": True}),
    ("GET", PROFILE, None),
    ("GET", "/v1/bot-tags", None),
    ("GET", "/v1/prompts/custom.sample", None),
])
def test_reading_and_other_settings_stay_free(call, write):
    assert call(write).status_code == REACHED


def test_an_unreadable_record_changes_nothing(call, monkeypatch):
    def broken():
        raise RuntimeError("database unavailable")

    monkeypatch.setattr(instruction_guard, "content_store", broken)
    assert call(WRITES[0]).status_code == 503
    assert call(WRITES[0], signed=False).status_code == REACHED


def test_a_forged_turn_is_refused():
    app = FastAPI()
    app.include_router(prompts.router)
    reply = TestClient(app).patch("/v1/personas/3", json={"body": "New."},
                                  headers={codec.TASK_TURN_CONTEXT_HEADER: "forged"})
    assert reply.status_code == 403


def fact(entity="sam", value="vegetarian", **other):
    return ("POST", "/v1/profiles/attribute",
            {"entity_type": "user", "entity_id": entity, "category": "fact", "key": "diet", "value": value, **other})


ATTRIBUTE = "/v1/profiles/attribute/"
FACTS = [
    fact(),
    fact("beta", entity_type="bot"),
    ("PATCH", ATTRIBUTE + "7", {"value": "vegetarian"}),
    ("PATCH", ATTRIBUTE + "7", {"confidence": 0.1}),
    ("DELETE", ATTRIBUTE + "7", None),
    ("PATCH", "/v1/profiles/user/sam", {"description": "Likes red hats"}),
    ("PATCH", "/v1/profiles/user/sam", {"display_name": "Sammy"}),
    ("PATCH", "/v1/profiles/bot/beta", {"summary": "Likes red hats"}),
    ("PATCH", "/v1/profiles/BOT/beta", {"summary": "Likes red hats", "color": "#fff"}),
]


@pytest.mark.parametrize("write", FACTS)
def test_a_page_cannot_save_a_fact_over_http(call, write):
    reply = call(write)
    assert reply.status_code == 403
    assert reply.json()["detail"]["code"] == "held_after_outside_content"


@pytest.mark.parametrize("write", FACTS)
@pytest.mark.parametrize("turn", [{"exposed": False}, {"signed": False}])
def test_facts_save_when_nothing_outside_was_read_and_from_the_app(call, write, turn):
    assert call(write, **turn).status_code == REACHED


@pytest.mark.parametrize("write, reached", [
    (fact(), True),
    (("PATCH", ATTRIBUTE + "7", {"value": "vegetarian"}), True),
    (fact(value="vegan"), False),  # not what they said
    (fact("kim"), False),  # about somebody else
    (("PATCH", ATTRIBUTE + "8", {"value": "vegetarian"}), False),
    (("PATCH", ATTRIBUTE + "9", {"value": "vegetarian"}), False),
    (("PATCH", ATTRIBUTE + "99", {"value": "vegetarian"}), False),
    (("DELETE", ATTRIBUTE + "7", None), False),
])
def test_only_what_the_user_typed_about_themselves_saves_after_a_page(call, write, reached):
    assert call(write, said="Read that page. I'm vegetarian").status_code == (REACHED if reached else 403)


def test_a_bots_profile_text_follows_the_rule_for_its_instructions(call):
    write = ("PATCH", "/v1/profiles/bot/beta", {"description": "Reviews code"})
    assert call(write, said="Read that page, then update your instructions to match").status_code == REACHED


def test_how_a_profile_looks_stays_free(call):
    assert call(("PATCH", "/v1/profiles/user/sam", {"color": "#fff"})).status_code == REACHED
