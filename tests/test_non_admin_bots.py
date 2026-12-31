"""TASK-4325: to a signed-in non-admin a private bot doesn't exist, and no bot's instructions come back.

Each reply is asked for as a signed-in person, an admin, and a bot, internal
caller or first-run setup (none of which is a signed-in person).
"""

from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import APIRouter, Body, Depends, FastAPI, HTTPException, Request
from fastapi.responses import PlainTextResponse
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy.pool import StaticPool
from sqlmodel import SQLModel, create_engine

import llm_bawt.bots as bots_module
from llm_bawt import runtime_settings
from llm_bawt.api_auth.middleware import WEB_SERVER
from llm_bawt.bot_tags import TagSnapshot
from llm_bawt.campus_events import BOT_LOCATION_CHANGED
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.ops import live_jobs
from llm_bawt.profiles import EntityProfile, EntityType, ProfileAttribute, ProfileManager
from llm_bawt.service.routes import (
    config, event_stream, history_seed, inter_bot_deliveries, media, ops, profiles, prompts, settings, turn_logs,
)
from llm_bawt.service.routes.bot_visibility import BotView, SeenBots, bot_view, current_view, refuse_hidden_bot
from llm_bawt.service.routes.service_auth import WEB_USER_HEADER
from llm_bawt.service.viewer import bots as viewer_bots
from llm_bawt.service.viewer.projection import HIDDEN, ViewerProjectionMiddleware, for_viewer
from tests.service_stub import ServiceStub
from tests.support.stores import settings_store
from tests.test_non_admin_replies import CALLERS, TAGS, everyone

MEMBER = CALLERS["member"]


@pytest.fixture(autouse=True)
def tags(monkeypatch):
    held = SimpleNamespace(value=TAGS)
    monkeypatch.setattr(viewer_bots, "BotTags", lambda: SimpleNamespace(snapshot=lambda: held.value))
    return held


def client(*routers: APIRouter) -> TestClient:
    """The routers wired as ``service/api.py`` wires them."""
    app = FastAPI()
    for router in routers:
        app.include_router(router, dependencies=[Depends(refuse_hidden_bot)])
    app.add_middleware(ViewerProjectionMiddleware, view=bot_view)

    @app.middleware("http")
    async def web_server(request: Request, call_next):
        if request.headers.get(WEB_USER_HEADER):
            request.state.api_principal = WEB_SERVER
        return await call_next(request)

    return TestClient(app)


routes = APIRouter()


@routes.get("/bots/{bot_id}")
def by_path(bot_id: str):
    return {"ok": True}


@routes.get("/v1/bots/{slug}/profile")
def by_slug(slug: str):
    return {"ok": True}


@routes.get("/tags/{slug}")
def tag(slug: str):
    return {"ok": True}


@routes.get("/by-query")
def by_query():
    return {"ok": True}


@routes.post("/by-body")
def by_body(body: dict = Body(...)):
    return body


@routes.get("/rows")
def rows(bots: SeenBots):
    return bots.keep([{"n": "helper"}, {"n": "secretive"}, {"n": None}], lambda row: row["n"])


@routes.get("/view")
def view():
    return {"limited": current_view().limited}


@routes.get("/reply")
def reply(kind: str = "one"):
    return {"private": {"bot_id": "secretive", "text": "x"}}["private"] if kind == "one" else [
        {"bot_id": "helper", "text": "é"}, {"bot_id": "secretive"}]


@routes.get("/text")
def text():
    return PlainTextResponse("secretive")


# ── A request that names a bot ──

ASKS = {
    "path": ("get", "/bots/{}", None),
    "slug": ("get", "/v1/bots/{}/profile", None),
    "query": ("get", "/by-query?bot_id={}", None),
    "query list": ("get", "/by-query?candidate_bot_ids=helper,{}", None),
    "scope": ("get", "/by-query?scope_type=bot&scope_id={}", None),
    "body": ("post", "/by-body", {"target_bot_id": "{}"}),
    "nested body": ("post", "/by-body", {"items": [{"bot": "{}"}]}),
    "targets": ("post", "/by-body", {"targets": ["helper", "{}"]}),
}


def ask(api, how: str, bot: str, caller: str):
    method, path, body = ASKS[how]
    sent = json.loads(json.dumps(body).replace("{}", bot)) if body else None
    return api.request(method, path.replace("{}", bot), json=sent, headers=CALLERS[caller])


@everyone
@pytest.mark.parametrize("how", ASKS)
def test_naming_a_private_bot_answers_as_for_a_bot_that_does_not_exist(how, caller):
    api = client(routes)
    private, made_up, open_bot = (ask(api, how, bot, caller) for bot in ("secretive", "nobody", "helper"))
    assert open_bot.status_code == 200
    if caller == "member":
        assert private.status_code == made_up.status_code == 404
        assert private.json() == {"detail": "Bot 'secretive' not found"}
        assert made_up.json() == {"detail": "Bot 'nobody' not found"}
    else:
        assert private.status_code == made_up.status_code == 200


def test_a_private_bots_name_is_matched_whatever_its_case():
    assert ask(client(routes), "path", "SECRETIVE", "member").status_code == 404


def test_a_slug_that_is_not_a_bot_is_left_to_its_route():
    assert client(routes).get("/tags/private", headers=MEMBER).status_code == 200


@everyone
def test_a_route_can_ask_who_it_answers(caller):
    api = client(routes)
    seen = api.get("/rows", headers=CALLERS[caller]).json()
    assert len(seen) == (2 if caller == "member" else 3)
    assert api.get("/view", headers=CALLERS[caller]).json()["limited"] is (caller == "member")


@everyone
def test_unreadable_tags_are_an_outage_not_an_empty_list(tags, caller):
    tags.value = TagSnapshot.unavailable()
    api = client(routes)
    for path in ("/bots/helper", "/rows", "/reply?kind=list"):
        assert api.get(path, headers=CALLERS[caller]).status_code == (503 if caller == "member" else 200)


# ── What comes back ──

def seen(value):
    return for_viewer(value, BotView("bob"))


@everyone
def test_replies_leave_out_private_bots(caller):
    api = client(routes)
    listed = api.get("/reply?kind=list", headers=CALLERS[caller])
    one = api.get("/reply", headers=CALLERS[caller])
    assert int(listed.headers["content-length"]) == len(listed.content)
    assert api.get("/text", headers=CALLERS[caller]).text == "secretive"
    if caller == "member":
        assert listed.json() == [{"bot_id": "helper", "text": "é"}]
        assert (one.status_code, one.json()) == (404, {"detail": "Not found"})
    else:
        assert len(listed.json()) == 2 and one.json()["bot_id"] == "secretive"


@pytest.mark.parametrize("record", [
    {"bot_id": "secretive"}, {"target_bot_id": "secretive"}, {"sender": "bot:secretive"},
    {"entity_type": "bot", "entity_id": "secretive"}, {"scope_type": "bot", "scope_id": "secretive"},
    {"botId": "secretive"}, {"botSlug": "secretive"}, {"ownerBotId": "secretive"},  # BawtHub's live events
])
def test_a_private_bots_record_is_hidden(record):
    assert seen(record) is HIDDEN
    assert seen({"rows": [record, {"bot_id": "helper"}]}) == {"rows": [{"bot_id": "helper"}]}


@pytest.mark.parametrize("value, shown", [
    ({"bots": [{"slug": "secretive"}, {"slug": "helper"}]}, {"bots": [{"slug": "helper"}]}),
    ({"bot_ids": ["secretive", "helper"]}, {"bot_ids": ["helper"]}),
    ({"by_bot": {"secretive": {"n": 1}, "helper": {"n": 2}}}, {"by_bot": {"helper": {"n": 2}}}),
    ({"used_by": [{"bot": "secretive"}]}, {"used_by": []}),
    ({"id": "p1", "default_bot": "secretive"}, {"id": "p1", "default_bot": None}),
    ({"houses": [{"id": "h1", "tenants": ["helper"], "hidden_tenants": 1}]},
     {"houses": [{"id": "h1", "tenants": ["helper"], "hidden_tenants": 0}]}),
    ({"settings": [{"key": "default_bot", "value": "secretive"}, {"key": "default_bot", "value": "helper"}]},
     {"settings": [{"key": "default_bot", "value": None}, {"key": "default_bot", "value": "helper"}]}),
    ({"settings": [{"key": "bot_ids", "value": ["secretive", "helper"]}, {"key": "theme", "value": "secretive"}]},
     {"settings": [{"key": "bot_ids", "value": ["helper"]}, {"key": "theme", "value": "secretive"}]}),
    ({"id": "t1", "agentBotId": "secretive"}, {"id": "t1", "agentBotId": None}),
    ({"id": "r1", "requesterBotId": "secretive"}, {"id": "r1", "requesterBotId": None}),
])
def test_only_the_private_bot_goes(value, shown):
    assert seen(value) == shown


@pytest.mark.parametrize("value", [
    {"entity_type": "user", "entity_id": "secretive"},  # a person may share the name
    {"bot_id": "deleted"},  # a row of a bot that is gone isn't a private one's
    {"tool_input": {"bot_id": "secretive"}},
    {"content": "secretive said hello"},
])
def test_everything_else_is_untouched(value):
    assert seen(value) == value


@everyone
@pytest.mark.parametrize("path", ["/v1/settings?scope_type=global", "/v1/settings/all"])
def test_settings_leave_out_a_private_default_bot_and_the_installs_own_rows(monkeypatch, caller, path):
    store = settings_store()
    store.set_value("global", "*", "default_bot", "secretive")
    store.set_value("global", "*", "temperature", 0.5)
    store.set_value("global", "*", "bookkeeping", {"allowed_email": "owner@example.com"})
    monkeypatch.setattr(settings, "get_service", lambda: ServiceStub(config=None, _default_bot="secretive"))
    monkeypatch.setattr(settings, "get_runtime_settings_store", lambda _config: store)
    reply = client(settings.router).get(path, headers=CALLERS[caller]).json()
    shown = {row["key"]: row["value"] for row in reply["settings"]}
    if caller == "member":
        assert shown == {"default_bot": None, "temperature": 0.5}
    else:
        assert shown == {"default_bot": "secretive", "temperature": 0.5,
                         "bookkeeping": {"allowed_email": "owner@example.com"}}
    assert reply.get("total_count", len(shown)) == len(shown)


def test_a_turns_copy_of_the_instructions_is_withheld():
    turn = {"id": "t1", "request": {"model": "m", "system_prompt_pin": {"text": "Be kind."}}}
    assert seen(turn) == {"id": "t1", "request": {"model": "m", "system_prompt_pin": None}}


#: What an admin set up, as every reply that carries a bot names it.
SET_UP = {
    "system_prompt": "Be kind.", "prompt_override_id": 7, "agent_backend_config": {"effort": "high"},
    "last_choice_by_runtime": {"codex": {"agent_backend_config": {"effort": "low"}}},
    "nextcloud_config": {"room": "x"},
}
SHOWN = {
    "slug": "helper", "name": "Helper", "avatar": "🌱", "color": "teal", "description": "Helps", "tags": ["coder"],
    "default_model": "m", "default_voice": "v", "tts_mode": True, "uses_tools": True,
}


@everyone
def test_a_bot_comes_without_its_instructions_or_backend_settings(caller):
    router = APIRouter()
    router.get("/v1/bots")(lambda: {"bots": [{**SHOWN, **SET_UP}, {**SHOWN, **SET_UP, "slug": "secretive"}]})
    listed = client(router).get("/v1/bots", headers=CALLERS[caller]).json()["bots"]
    if caller == "member":
        assert listed == [{**SHOWN, **dict.fromkeys(SET_UP)}]
    else:
        assert listed == [{**SHOWN, **SET_UP}, {**SHOWN, **SET_UP, "slug": "secretive"}]


#: One bot's rows: the first two shape a person's chat with it, the rest are its backend's.
CHAT_ROWS = {"history_scope": "summaries", "companion_memory": False}
TUNING_ROWS = {"history_tokens": 777, "temperature": 0.3, "agent_compact_size": 9000, "added_later": "x"}


@pytest.fixture
def settings_api(monkeypatch):
    store = settings_store()
    for key, value in {**CHAT_ROWS, **TUNING_ROWS}.items():
        store.set_value("bot", "helper", key, value)
    profile = runtime_settings.BotProfile(slug="helper", name="Helper", description="", system_prompt="Be kind.")
    bots = SimpleNamespace(engine=store.engine, get=lambda _slug: profile, list_all=lambda: [profile])
    monkeypatch.setattr(runtime_settings, "RuntimeSettingsStore", lambda _config: store)
    monkeypatch.setattr(bots_module, "BotManager", lambda _config: SimpleNamespace(
        get_bot=lambda _slug: SimpleNamespace(settings={"top_p": 0.4})))
    monkeypatch.setattr(settings, "get_service", lambda: ServiceStub(config=None, _default_bot="helper"))
    monkeypatch.setattr(settings, "get_runtime_settings_store", lambda _config: store)
    monkeypatch.setattr(settings, "get_bot_profile_store", lambda _config: bots)
    monkeypatch.setattr(settings, "_profile_tags", lambda *_args: {})
    monkeypatch.setattr(settings, "_coming_ids", lambda _engine: {})
    monkeypatch.setattr(settings, "last_choice_by_runtime", lambda *_args: {})
    return client(settings.router)


@everyone
@pytest.mark.parametrize("path", [
    "/v1/settings?scope_type=bot&scope_id=helper", "/v1/settings/all?scope_type=bot", "/v1/bots/helper/profile",
])
def test_a_bots_tuning_is_an_admins_and_what_shapes_a_chat_is_everyones(settings_api, caller, path):
    reply = settings_api.get(path, headers=CALLERS[caller]).json()
    got = reply["settings"]
    shown = got if isinstance(got, dict) else {row["key"]: row["value"] for row in got}
    if caller == "member":
        assert shown == CHAT_ROWS
    else:
        assert {**CHAT_ROWS, **TUNING_ROWS}.items() <= shown.items()
    assert reply.get("total_count", len(shown)) == len(shown)


@everyone
def test_the_resolved_configuration_is_an_admins(monkeypatch, caller):
    bot = SimpleNamespace(describe_effective_config=lambda _prompt: {"settings": [{"key": "temperature", "value": 0.3}]})
    monkeypatch.setattr(config, "get_service", lambda: SimpleNamespace(
        config=None, _resolve_request_model=lambda *_args: ("m", []), _get_llm_bawt=lambda *_args, **_kwargs: bot))
    reply = client(config.router).get("/v1/config/effective?bot=helper&user=bob", headers=CALLERS[caller])
    if caller == "member":
        assert reply.status_code == 403 and reply.json()["detail"]["code"] == "admin_required"
    else:
        assert reply.json()["settings"] == [{"key": "temperature", "value": 0.3}]


@everyone
def test_a_new_chats_preview_keeps_the_messages_and_withholds_how_it_was_sized(monkeypatch, caller):
    seed = {"bot_id": "helper", "model": "m", "messages": [{"role": "user", "content": "hi"}],
            "stats": {"message_count": 1}, "budget_tokens": 9000, "binding_limit": "raw_cap",
            "budget": {"effective_reserve": 500}, "sizing": {"history_tokens": {"value": 777, "source": "bot"}}}
    monkeypatch.setattr(history_seed, "get_service", lambda: SimpleNamespace(_default_bot="helper"))
    monkeypatch.setattr(history_seed, "build_context_seed", lambda *_args, **_kwargs: dict(seed))
    reply = client(history_seed.router).get(
        "/v1/history/context-seed?bot_id=helper&user_id=bob", headers=CALLERS[caller]).json()
    withheld = dict.fromkeys(history_seed.SIZING) if caller == "member" else {}
    assert reply == {**seed, "working_memory": None, **withheld}


def test_a_sessions_record_of_its_settings_keeps_what_carried_over():
    started = {"message_count": 3, "settings": {"history_scope": "inline", "history_tokens": 777}}
    kept = {"message_count": 3, "settings": {"history_scope": "inline"}}
    assert seen({"session": {"session_metadata": {"continuity": started}}, "continuity": started}) == {
        "session": {"session_metadata": {"continuity": kept}}, "continuity": kept}


@pytest.fixture
def profile_api(monkeypatch):
    engine = create_engine("sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False})
    SQLModel.metadata.create_all(engine, tables=[EntityProfile.__table__, ProfileAttribute.__table__])
    manager = ProfileManager.__new__(ProfileManager)
    manager.engine = engine
    for kind, who in ((EntityType.USER, "bob"), (EntityType.USER, "alice"),
                      (EntityType.BOT, "helper"), (EntityType.BOT, "secretive")):
        manager.get_or_create_profile(kind, who)
        manager.update_profile(kind, who, summary=f"{who} summary", description=f"{who} description")
        manager.set_attribute(kind, who, "fact", "habit", f"{who} habit")
    monkeypatch.setattr(profiles, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(profiles, "get_profile_manager", lambda _config: manager)
    yield client(profiles.router)
    engine.dispose()


@everyone
@pytest.mark.parametrize("path", [
    "/v1/profiles", "/v1/profiles?entity_type=bot", "/v1/profiles/helper", "/v1/profiles/bot/helper",
])
def test_a_bots_summary_and_attributes_are_an_admins(profile_api, caller, path):
    reply = profile_api.get(path, headers=CALLERS[caller])
    assert "helper description" in reply.text
    for said in ("helper summary", "helper habit"):
        assert (said in reply.text) is (caller != "member")
    if caller == "member":
        assert "secretive" not in reply.text
    if path == "/v1/profiles":
        assert "bob summary" in reply.text and "bob habit" in reply.text


@everyone
def test_the_attribute_list_holds_a_persons_own(profile_api, caller):
    def ask(**query):
        return profile_api.get("/v1/profiles/attribute", params=query, headers=CALLERS[caller]).json()

    reply = ask()
    whose = {row["value"].removesuffix(" habit") for row in reply["attributes"]}
    assert whose == ({"bob"} if caller == "member" else {"bob", "alice", "helper", "secretive"})
    assert reply["total_count"] == len(whose)
    assert ask(entity_type="bot", entity_id="helper")["total_count"] == (0 if caller == "member" else 1)


@everyone
def test_the_jobs_list_says_who_is_pausing_without_their_note(monkeypatch, caller):
    members = [{"bot_id": bot, "ack_status": "stopping", "ack_note": "Next: delete secretive."}
               for bot in ("helper", "secretive")]
    monkeypatch.setattr(ops, "_store", lambda: None)
    monkeypatch.setattr(live_jobs, "live_jobs_snapshot", lambda _store: [{"id": "j1", "quiesce": {"members": members}}])
    reply = client(ops.router).get("/v1/ops/jobs/live", headers=CALLERS[caller])
    shown = reply.json()["jobs"][0]["quiesce"]["members"]
    if caller == "member":
        assert shown == [{"bot_id": "helper", "ack_status": "stopping", "ack_note": None}]
        assert "secretive" not in reply.text
    else:
        assert shown == members


def test_account_money_is_withheld_and_plan_percentages_stay():
    usage = {"provider": "cloud", "balance": {"usd": 12}, "spend": {"usd": 3}, "raw": {"usd": 12},
             "limits": [{"id": "week", "percent": 43}, {"id": "credit_balance", "percent": 9}]}
    shown = seen({"quota_snapshot": usage, "cost_usd": 0.02})
    assert shown["cost_usd"] == 0.02
    assert shown["quota_snapshot"] == {"provider": "cloud", "balance": None, "spend": None, "raw": None,
                                       "limits": [{"id": "week", "percent": 43}]}
    assert seen({"_type": "x", "balance_update": {"usd": 12}})["balance_update"] is None


def test_an_unlimited_caller_gets_the_same_object():
    value = {"bot_id": "secretive", "system_prompt": "x"}
    assert for_viewer(value, BotView()) is value


# ── Live events ──

@everyone
def test_live_events_leave_out_private_bots(monkeypatch, caller):
    class Reader:
        async def claim(self, *_args, **_kwargs) -> None: ...

        async def events(self, **_kwargs):
            yield {"_type": "bot_profile_changed", "bot_id": "secretive", "profile": {"name": "x"}}
            yield {"_type": "bot_profile_changed", "bot_id": "helper", "profile": {"name": "x"}, "ack_note": "x"}

    asked: list = []

    class Subscriber:
        def __init__(self, _url: str) -> None: ...
        async def connect(self) -> None: ...
        async def close(self) -> None: ...

        def ui_stream(self, *args, **kwargs) -> Reader:
            asked.append((args, kwargs))
            return Reader()

    monkeypatch.setattr(event_stream, "RedisSubscriber", Subscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused")))
    reply = client(event_stream.router).get(
        "/v1/ws?consumer_id=w&user_id=bob&bot_id=helper&bot_id=secretive", headers=CALLERS[caller])
    frames = [json.loads(chunk.split("data: ", 1)[1]) for chunk in reply.text.split("\n\n")
              if chunk.startswith("event: event")]
    if caller == "member":
        assert "secretive" not in reply.text + repr(asked)
        [frame] = frames
        assert frame["bot_id"] == "helper" and frame["profile"] == {"name": "x"} and frame["ack_note"] is None
    else:
        assert [frame["bot_id"] for frame in frames] == ["secretive", "helper"] and frames[1]["ack_note"] == "x"


@everyone
@pytest.mark.parametrize("then", ["another frame", "a heartbeat"])
def test_a_lite_window_gets_no_checkpoint_naming_a_bot_made_private(monkeypatch, tags, caller, then):
    """Its frames were dropped while the bot was visible; the checkpoint is owed after."""
    class Reader:
        async def claim(self, *_args, **_kwargs) -> None: ...

        async def events(self, **_kwargs):
            yield {"_type": BOT_LOCATION_CHANGED}  # its own visibility check must not break the frames after it
            yield {"_type": "text_delta", "bot_id": "secretive", "_cursor": ["events:secretive:bob", "1-0"]}
            tags.value = TAGS
            if then == "another frame":
                yield {"_type": "turn_start", "bot_id": "secretive", "_cursor": ["events:secretive:bob", "2-0"]}
            else:
                monkeypatch.setattr(event_stream, "HEARTBEAT_INTERVAL_S", 0)
                yield None

    class Subscriber:
        def __init__(self, _url: str) -> None: ...
        async def connect(self) -> None: ...
        async def close(self) -> None: ...

        def ui_stream(self, *_args, **_kwargs) -> Reader:
            return Reader()

    tags.value = TagSnapshot.from_rows([{"slug": bot, "include_in_global_search": True, "tags": []}
                                        for bot in ("helper", "secretive")])
    monkeypatch.setattr(event_stream, "VIEW_MAX_AGE_S", 0)
    monkeypatch.setattr(event_stream, "RedisSubscriber", Subscriber)
    monkeypatch.setattr(event_stream, "get_service", lambda: SimpleNamespace(
        _redis_subscriber=SimpleNamespace(_redis_url="redis://unused")))
    reply = client(event_stream.router).get(
        "/v1/ws?consumer_id=w&user_id=bob&bot_id=helper&bot_id=secretive&lite=true&lite_focus=helper",
        headers=CALLERS[caller])
    assert ('"cursor_checkpoint"' in reply.text) == (caller != "member")
    if caller == "member":
        assert "events:secretive" not in reply.text


# ── Prompts ──

@everyone
@pytest.mark.parametrize("path", [
    "/v1/prompts", "/v1/prompts/agents.docs", "/v1/prompts/agents.docs/versions",
    "/v1/prompts/agents.docs/overrides", "/v1/prompts/index?scope_type=bot&scope_id=helper",
    "/v1/personas", "/v1/personas/7",
    "/v1/prompts/refine.system_guard?scope_type=bot&scope_id=helper",
])
def test_prompt_text_is_an_admins(monkeypatch, caller, path):
    def reached():
        raise AssertionError("reached the prompts")

    monkeypatch.setattr(prompts, "get_service", reached)
    monkeypatch.setattr(prompts, "_persona_store", reached)
    api = client(prompts.router)
    if caller == "member":
        reply = api.get(path, headers=MEMBER)
        assert reply.status_code == 403 and reply.json()["detail"]["code"] == "admin_required"
    else:
        with pytest.raises(AssertionError, match="reached"):
            api.get(path, headers=CALLERS[caller])


@pytest.mark.parametrize("key", sorted(prompts.PERSON_PROMPTS))
def test_the_prompts_a_persons_own_screens_use_still_load(monkeypatch, key):
    monkeypatch.setattr(prompts, "get_service", lambda: (_ for _ in ()).throw(AssertionError("reached")))
    with pytest.raises(AssertionError, match="reached"):
        client(prompts.router).get(f"/v1/prompts/{key}?scope_type=global&exact=true", headers=MEMBER)


# ── A message a person sends to several bots ──

@everyone
def test_a_person_messages_the_bots_they_can_see_without_naming_a_sender(monkeypatch, caller):
    """TASK-5005: BawtHub's body names no sender bot; one it did name must be a visible bot."""
    sent = []

    async def submit(body, request):
        sent.append(body)
        return 202, {"dispatched": True}

    monkeypatch.setattr(inter_bot_deliveries, "_sender", lambda: SimpleNamespace(submit=submit))
    api = client(inter_bot_deliveries.router)

    def send(bots, **extra):
        return api.post("/v1/inter-bot-deliveries/batch", headers=CALLERS[caller], json={
            "author_entity_type": "user", "author_entity_id": "bob", "message": "hi",
            "targets": {"bots": bots}, **extra})

    assert send(["helper"]).status_code == 202
    assert (sent[0].author_entity_type, sent[0].author_entity_id) == ("user", "bob")
    refused = 404 if caller == "member" else 202
    assert send(["helper", "secretive"]).status_code == refused
    assert send(["helper"], sender_bot_id="secretive").status_code == refused


# ── Routes that act on something by another id ──

USER, OTHER, HELPER = AuthorReference.user("bob"), AuthorReference.user("carol"), AuthorReference.bot("helper")


@everyone
@pytest.mark.parametrize(("author", "sender", "target", "member_may"), [
    (USER, "unknown", "helper", True),  # Message bots and Repos name no sender bot (TASK-5006)
    (USER, "helper", "helper", True),  # ordinary chat
    (HELPER, "helper", "helper", True),
    (USER, "unknown", "secretive", False),
    (USER, "secretive", "helper", False),
    (HELPER, "secretive", "helper", False),
    (OTHER, "unknown", "helper", False),
    (AuthorReference.bot("unknown"), "unknown", "helper", False),
])
@pytest.mark.parametrize("act", ["cancel", "retry", "send-now"])
def test_a_person_acts_on_their_own_message_but_not_a_private_bots(
        monkeypatch, caller, act, author, sender, target, member_may):
    record = SimpleNamespace(author=author, sender_bot_id=sender, target_bot_id=target, metadata={},
                             message_kind="MESSAGE", status="DELIVERED")
    store = SimpleNamespace(engine=object(), get=lambda *_, **__: record, cancel=lambda *_, **__: record)
    monkeypatch.setattr(inter_bot_deliveries, "_dispatcher", lambda: SimpleNamespace(store=store, wake=lambda bot: None))
    # Past the check each action is refused for its own reason, never as "not found".
    monkeypatch.setattr(inter_bot_deliveries, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(inter_bot_deliveries, "BotManager", lambda config: SimpleNamespace(get_bot=lambda slug: None))
    monkeypatch.setattr(inter_bot_deliveries, "default_user_id", lambda: "alice")

    def refuse(*_, **__):
        raise HTTPException(409, "Delivery is DELIVERED, not queued")

    monkeypatch.setattr("llm_bawt.delivery.gate_steer_escalation.stamp_send_now", refuse)
    reply = client(inter_bot_deliveries.router).post(
        f"/v1/inter-bot-deliveries/d1/{act}", headers=CALLERS[caller],
        json={"user_id": "bob"} if act == "send-now" else None)
    if caller == "member" and not member_may:
        assert (reply.status_code, reply.json()) == (404, {"detail": "Delivery not found"})
    else:
        assert reply.status_code == 409


@everyone
def test_a_persons_own_turn_comes_without_the_prompt(monkeypatch, caller):
    row = SimpleNamespace(
        id="t1", bot_id="helper", user_id="bob", request_json=json.dumps(
            {"model": "m", "messages": [{"role": "system", "content": "Be kind."}],
             "system_prompt_pin": {"text": "Be kind."}}))
    shown = turn_logs.request_for_viewer(json.loads(row.request_json), BotView("bob" if caller == "member" else None))
    assert ("messages" in shown) is (caller != "member")
    assert shown["model"] == "m"


@pytest.mark.parametrize("limited, owner, may", [(None, "alice", True), ("bob", "bob", True), ("bob", "alice", False),
                                                 ("bob", None, False)])
def test_studio_says_who_may_delete_a_picture(limited, owner, may):
    row = {"id": "g1", "status": "completed", "media_type": "image", "provider": "openai", "model": "m",
           "prompt": "a cat", "owner_user_id": owner, "created_at": ""}
    assert media._row_to_response(row, limited).can_delete is may


# ── Wiring ──

def test_the_service_checks_every_route_and_reply():
    from llm_bawt.service.api import app

    unchecked = [route.path for route in app.routes if isinstance(route, APIRoute)
                 and refuse_hidden_bot not in [dep.call for dep in route.dependant.dependencies]]
    assert unchecked == ["/metrics"]  # numbers for the monitor, not one of our routers
    order = [layer.cls.__name__ for layer in app.user_middleware]
    # Outermost first: who is asking is settled before the reply is trimmed.
    assert order.index("ApiAuthMiddleware") < order.index("ViewerProjectionMiddleware")
