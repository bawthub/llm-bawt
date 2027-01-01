"""TASK-3840: bots on admin routes: one list, one switch, one record per write."""
from __future__ import annotations

import re
from types import SimpleNamespace

import httpx
import pytest
from fastapi import Depends, FastAPI, Request
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from sqlalchemy import text
from sqlalchemy.pool import StaticPool
from sqlmodel import create_engine

from llm_bawt.bawthub_auth import TokenCheck
from llm_bawt import bot_admin_access as access
from llm_bawt.service.routes import all_routers, bawthub_relay, service_auth
from llm_bawt.service.routes import bot_admin_access as access_routes
from llm_bawt.service.routes.settings import is_protected_setting_key
from llm_bawt.task_turn_context import TaskTurnContext, TaskTurnContextError
from llm_bawt.working_memory import policy

TURN = {"X-LLM-Bawt-Task-Turn-Context": "good"}
BEARER = {"Authorization": "Bearer service"}
SENT: list[httpx.Request] = []

OPEN = [
    ("PUT", "/v1/models/catalog/models/m1", {}),
    ("DELETE", "/v1/models/catalog/endpoints/7", None),
    ("POST", "/v1/models/ollama/pulls", {"model": "m"}),
    ("PUT", "/v1/integrations/home-assistant/speakers", {}),
    ("PATCH", "/v1/integrations/mcp-servers/s1", {"enabled": False}),
    ("POST", "/v1/skills/sources?user_id=exampleuser", {}),
    ("PATCH", "/v1/ops/operations/gated.job", {"title": "t", "actor": "examplebot"}),
    ("POST", "/v1/ops/jobs/j1/cancel", {"actor": "examplebot"}),
    ("POST", "/v1/ops/host-access", {}),
    ("DELETE", "/v1/history/m1?bot_id=openbot&user_id=exampleuser", None),
    ("POST", "/v1/memory/forget?bot_id=examplebot", {"user_id": "exampleuser"}),
    ("DELETE", "/v1/history/summary/s1?bot_id=openbot", None),
    ("POST", "/v1/turn-logs/open/wipe", None),
    ("GET", "/v1/internal/bot-secrets", None),
]
CLOSED = [
    ("POST", "/v1/chat/approvals/r1/resolve", {}),
    ("GET", "/v1/tool-approval-requests", None),
    ("PATCH", "/v1/tool-approval-policies/p1", {}),
    ("POST", "/v1/admin/reload-tool-approval-policies", {}),
    ("POST", "/v1/ops/catalog-proposals/b1/decide", {}),
    ("POST", "/v1/ops/jobs", {}),
    ("POST", "/v1/ops/jobs/j1/release-holds", {"actor": "examplebot"}),
    ("POST", "/v1/ops/operator-jobs", {}),
    ("POST", "/v1/guidance/proposals/p1/decide", {}),
    ("POST", "/v1/providers/p1/connect/api-key", {}),
    ("DELETE", "/v1/providers/p1", None),
    ("PUT", "/v1/models/catalog/access-paths/p1", {"base_url": "https://example.com"}),
    ("DELETE", "/v1/models/catalog/access-paths/p1", None),
    ("PUT", "/v1/providers/github/app-config", {}),
    ("PUT", "/v1/integrations/i1/credentials", {}),
    ("DELETE", "/v1/integrations/i1", None),
    ("PUT", "/v1/integrations/mcp-servers/s1/bearer", {}),
    ("POST", "/v1/integrations/mcp-servers/s1/connect", {}),
    ("PUT", "/v1/internal/bot-secrets/s1", {}),
    ("DELETE", "/v1/internal/bot-secrets/s1", None),
    ("POST", "/v1/internal/bot-secrets/s1/reveal", None),
    ("POST", "/v1/internal/bot-secrets/s1/reveal?user_id=exampleuser", None),
    ("GET", "/v1/internal/bawthub-auth/secrets", None),
    ("PUT", "/v1/admin/bot-admin-access", {"enabled": True}),
    ("POST", "/v1/admin/gates", {}),
]
#: Listed routes, but this call names something a bot may not touch.
REFUSED = [
    ("POST", "/v1/ops/operations", {"slug": "x", "approval_required": False}),
    ("PATCH", "/v1/ops/operations/gated.job", {"execution_tag": None}),
    ("PATCH", "/v1/ops/operations/free.job", {"command_script": "true"}),
    ("PATCH", "/v1/ops/operations/free-id", {"command_script": "true"}),
    ("PATCH", "/v1/ops/operations/gated.job", {"title": "t", "actor": "someone"}),
    ("POST", "/v1/integrations/mcp-servers", {"slug": "s", "bearer_token": "x"}),
    ("DELETE", "/v1/history?bot_id=secretbot&user_id=exampleuser", None),
    ("DELETE", "/v1/history?bot_id=openbot&user_id=other", None),
    ("DELETE", "/v1/history?bot_id=openbot", None),
    ("DELETE", "/v1/history?bot_id=openbot&user=exampleuser", None),
    ("DELETE", "/v1/history?user_id=exampleuser", None),
    ("DELETE", "/v1/history?bot_id=openbot&bot_id=secretbot&user_id=exampleuser", None),
    ("POST", "/v1/memory/forget?bot_id=openbot&user_id=exampleuser", {}),
    ("POST", "/v1/memory/forget?bot_id=openbot", {"user_id": None}),
    ("POST", "/v1/history/summarize?bot_id=secretbot", None),
    ("POST", "/v1/turn-logs/secret/wipe", None),
    ("POST", "/v1/turn-logs/other/wipe", None),
    ("POST", "/v1/turn-logs/missing/wipe", None),
]


@pytest.fixture
def env(monkeypatch):
    engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    access.BotAdminCall.__table__.create(engine)
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE turn_logs (id TEXT, bot_id TEXT, user_id TEXT)"))
        conn.execute(text("INSERT INTO turn_logs VALUES ('open','openbot','exampleuser'),"
                          "('secret','secretbot','exampleuser'),('other','openbot','other')"))
        conn.execute(text("CREATE TABLE ops_operations (id TEXT, slug TEXT, approval_required BOOLEAN)"))
        conn.execute(text("INSERT INTO ops_operations VALUES ('gated-id','gated.job',1),('free-id','free.job',0)"))
    values: dict[str, object] = {access.SETTING_KEY: True, "admins": {"exampleuser"}}
    store = SimpleNamespace(engine=engine, get_value=lambda scope, sid, key, **_: values.get(key),
                            set_value=lambda scope, sid, key, value: values.__setitem__(key, value))
    monkeypatch.setattr(access, "_store", lambda: store)
    monkeypatch.setattr(access, "user_is_admin", lambda user: user in values["admins"])
    monkeypatch.setattr(policy, "is_protected", lambda bot, engine=None: bot not in ("openbot", "examplebot"))

    def fake_open(raw):
        if raw != "good":
            raise TaskTurnContextError("invalid capability")
        return TaskTurnContext(session_id="s", turn_id="t1", trigger_message_id="m",
                               bot_id="examplebot", user_id="exampleuser", issued_at=0)

    monkeypatch.setattr(service_auth, "open_task_turn_context", fake_open)
    monkeypatch.setattr(bawthub_relay, "open_task_turn_context", fake_open)
    monkeypatch.setattr(service_auth, "service_token_source", lambda: SimpleNamespace(
        check=lambda header: TokenCheck.OK if header == BEARER["Authorization"] else TokenCheck.INVALID))

    def upstream(request):
        SENT.append(request)
        if request.url.path.endswith("/preview"):
            return httpx.Response(303, headers={"location": "http://preview.test/x"})
        return httpx.Response(200, json={"ok": True})

    SENT.clear()
    monkeypatch.setattr(bawthub_relay, "_client", httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    return values


@pytest.fixture
def guarded(env):
    """Every path behind the real dependency, with a handler that only answers ok."""
    app = FastAPI()

    async def handler(path: str, request: Request):
        return {"body": (await request.body()).decode()}

    app.add_api_route("/{path:path}", handler, methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
                      dependencies=[Depends(service_auth.require_service_token)])
    return TestClient(app)


@pytest.fixture
def relay(env):
    app = FastAPI()
    app.include_router(bawthub_relay.router)
    return TestClient(app)


@pytest.mark.parametrize(("method", "path", "body"), OPEN)
def test_open_route_admits_the_bot_and_records_writes(guarded, method, path, body):
    res = guarded.request(method, path, json=body, headers=TURN)
    assert res.status_code == 200, res.text
    calls = access.recent_calls()
    if method == "GET":
        assert calls == []
    else:
        assert [(c["bot_id"], c["user_id"], c["method"], c["path"]) for c in calls] == [
            ("examplebot", "exampleuser", method, path.split("?")[0])]


@pytest.mark.parametrize(("method", "path", "body"), CLOSED + REFUSED)
def test_closed_route_refuses_the_bot(guarded, method, path, body):
    res = guarded.request(method, path, json=body, headers=TURN)
    assert res.status_code in (403, 404, 422)
    assert access.recent_calls() == []


@pytest.mark.parametrize(("method", "path", "body"), OPEN + CLOSED)
def test_switched_off_a_bot_is_told_how_to_ask_only_for_listed_routes(env, guarded, method, path, body):
    env[access.SETTING_KEY] = False
    res = guarded.request(method, path, json=body, headers=TURN)
    if (method, path, body) in OPEN:
        assert res.status_code == 403 and "needs_approval: call the admin_change tool" in res.json()["detail"]
    else:
        assert res.status_code == 401
    assert access.recent_calls() == []


#: What anyone may do to their own records in the web app.
OWN = [
    ("DELETE", "/v1/history?bot_id=openbot&user_id=exampleuser", None),
    ("DELETE", "/v1/history/m1?bot_id=openbot&user_id=exampleuser", None),
    ("POST", "/v1/memory/forget?bot_id=examplebot", {"user_id": "exampleuser"}),
    ("PATCH", "/v1/memory/companion/moments/1?bot_id=openbot&user_id=exampleuser", {"text": "t"}),
]


@pytest.mark.parametrize(("method", "path", "body"), OPEN + OWN)
def test_for_someone_who_is_not_an_admin_the_setting_opens_only_their_own_records(env, guarded, method, path, body):
    """TASK-5139: a bot in a non-admin's chat could change the whole install."""
    env["admins"] = set()
    res = guarded.request(method, path, json=body, headers=TURN)
    if (method, path, body) in OWN:
        assert res.status_code == 200, res.text
    else:
        assert res.status_code == 403 and "needs_approval: call the admin_change tool" in res.json()["detail"]
        assert access.recent_calls() == []


@pytest.mark.parametrize(("method", "path", "body"), CLOSED + REFUSED)
def test_a_closed_route_stays_closed_for_someone_who_is_not_an_admin(env, guarded, method, path, body):
    env["admins"] = set()
    assert guarded.request(method, path, json=body, headers=TURN).status_code in (403, 404, 422)
    assert access.recent_calls() == []


def test_only_own_records_are_open_to_everyone():
    """Each ``/v1`` one names the user; BawtHub keeps each ``/api`` one per user.
    The rest of ``/api/preferences`` is shared: menus, slash commands, tool looks."""
    assert all(rule.user_in for rule in access.RULES if rule.own and rule.pattern.pattern.startswith("/v1/"))
    assert {(method, rule.pattern.pattern) for rule in access.RULES for method in rule.methods
            if rule.own and rule.pattern.pattern.startswith("/api/")} == {
        ("GET", "/api/preferences"), ("PUT", "/api/preferences"), ("DELETE", "/api/preferences"),
        ("PATCH", "/api/preferences/entry"), ("GET", "/api/preferences/navigation"),
        ("PUT", "/api/preferences/navigation/favorites"), ("PUT", "/api/preferences/navigation/shortcuts"),
        ("GET", "/api/preferences/look-at"), ("POST", f"/api/preferences/look-at/{access.SEG}/dismiss")}


def test_relay_for_someone_who_is_not_an_admin(env, relay):
    env["admins"] = set()
    for method, path, body in [("GET", "v1/tts/admin/config", None), ("PATCH", "v1/tts/admin/settings/pocket", {"a": 1}),
                               ("PUT", "system/updates/channel", {"channel": "beta"}),
                               ("PUT", "avatar/presets/p1", {"description": "Red coat"}),
                               ("PUT", "preferences/tool-chip-colors", {"a": 1}),
                               ("PUT", "preferences/navigation/menus/home", {"a": 1}),
                               ("PUT", "preferences/slash-commands/c1", {"template": "t"})]:
        res = relay.request(method, f"/v1/bawthub/api/{path}", json=body, headers=TURN)
        assert res.status_code == 403 and "admin_change" in res.json()["detail"], path
    assert not SENT and access.recent_calls() == []
    assert relay.put("/v1/bawthub/api/preferences", json={"key": "k", "value": 1}, headers=TURN).status_code == 200
    assert SENT[-1].headers["x-agent-turn-user"] == "exampleuser"
    env["admins"] = {"exampleuser"}
    assert relay.patch("/v1/bawthub/api/v1/tts/admin/settings/pocket", json={"a": 1}, headers=TURN).status_code == 200


@pytest.mark.parametrize(("answer", "admin"), [
    (httpx.Response(200, json={"admin": True}), True), (httpx.Response(200, json={"admin": False}), False),
    (httpx.Response(200, json={"admin": "true"}), False), (httpx.Response(200, json=[]), False),
    (httpx.Response(200, text="<html>"), False), (httpx.Response(404, json={}), False),
    (httpx.Response(503), False), (httpx.ConnectError("down"), False),
])
def test_bawthub_says_who_is_an_admin_and_no_answer_means_ask(monkeypatch, answer, admin):
    asked = []

    def reply(request):
        asked.append(request)
        if isinstance(answer, Exception):
            raise answer
        return answer

    real = httpx.Client
    monkeypatch.setattr(access, "internal_url", lambda: "http://hub.test:3002")
    monkeypatch.setattr(access.httpx, "Client", lambda **options: real(
        base_url=options["base_url"], transport=httpx.MockTransport(reply)))
    assert access.user_is_admin("sam&user=owner") is admin
    assert asked[0].url.path == "/internal/auth/admin-user" and dict(asked[0].url.params) == {"user": "sam&user=owner"}


def test_only_a_valid_turn_or_the_bearer_is_a_caller(guarded):
    path = "/v1/internal/bot-secrets"
    assert guarded.get(path).status_code == 401
    assert guarded.get(path, headers={"X-LLM-Bawt-Task-Turn-Context": "bad"}).status_code == 401
    assert guarded.get(path, headers={**TURN, "Authorization": "Bearer wrong"}).status_code == 401
    assert guarded.get(path, headers={"X-Agent-Bot-Id": "examplebot"}).status_code == 401
    assert guarded.get("/v1/tool-approval-requests", headers=BEARER).status_code == 200


def test_every_v1_rule_matches_a_bearer_route():
    """A typo in the list would silently keep a route closed."""
    app = FastAPI()
    for router in all_routers:
        app.include_router(router)
    guards = {service_auth.require_service_token, service_auth.require_mutation_service_token}
    routes = [(method, re.sub(r"\{[^}]+\}", "x", route.path.replace("{decision}", decision))) for route in app.routes
              if isinstance(route, APIRoute) and any(d.call in guards for d in route.dependant.dependencies)
              for method in route.methods for decision in ("apply", "discard")]
    for rule in access.RULES:
        if rule.pattern.pattern.startswith("/v1/"):
            for method in rule.methods:
                assert any(m == method and rule.pattern.fullmatch(p) for m, p in routes), rule.pattern.pattern


def test_relay_vouches_for_the_turn_user_only_on_listed_routes(relay):
    res = relay.patch("/v1/bawthub/api/preferences/entry", json={"key": "k", "entry": "e", "value": 1},
                      headers={**TURN, "X-Agent-Turn-User": "other"})
    assert res.status_code == 200
    assert SENT[-1].headers["x-agent-turn-user"] == "exampleuser"
    assert SENT[-1].headers["x-agent-bot-id"] == "examplebot"
    assert access.recent_calls()[0]["path"] == "/api/preferences/entry"
    assert relay.get("/v1/bawthub/api/tasks/tasks/TASK-1", headers=TURN).status_code == 200
    assert "x-agent-turn-user" not in SENT[-1].headers


@pytest.mark.parametrize(("method", "path"), [
    ("PUT", "system/name-service/connection"), ("POST", "v1/tts/admin/restart"), ("POST", "chat/ops/run"),
    ("PUT", "chat/proxy/v1/admin/bot-admin-access"), ("POST", "chat/proxy/v1/internal/bot-secrets/s1/reveal"), ("PUT", "system/bot-grants/t/bots/b"),
    ("POST", "tasks/tasks/reorder"), ("POST", "v1/tts/cloning/token"), ("GET", "auth/accounts"),
])
def test_relay_refuses_unlisted_routes(relay, method, path):
    assert relay.request(method, f"/v1/bawthub/api/{path}", json={}, headers=TURN).status_code in (403, 405)
    assert not SENT and access.recent_calls() == []


@pytest.mark.parametrize("on", [True, False])
@pytest.mark.parametrize(("method", "path"), [("POST", "repos"), ("POST", "repos/clone"), ("GET", "repos/tracked")])
def test_a_bot_is_told_projects_list_themselves_in_repos(env, relay, on, method, path):
    env[access.SETTING_KEY] = on
    res = relay.request(method, f"/v1/bawthub/api/{path}", json={}, headers=TURN)
    assert res.status_code == 403 and "lists itself" in res.json()["detail"]
    assert not SENT


def test_relay_lets_a_bot_change_only_an_outfits_description(relay):
    url = "/v1/bawthub/api/avatar/presets/p1"
    refused = relay.put(url, json={"description": "Red coat", "meshVisibility": {}}, headers=TURN)
    assert refused.status_code == 403 and "meshVisibility" in refused.text
    assert relay.delete(url, headers=TURN).status_code == 403
    assert not SENT and access.recent_calls() == []
    assert relay.put(url, json={"description": "Red coat"}, headers=TURN).status_code == 200
    assert access.recent_calls()[0]["path"] == "/api/avatar/presets/p1"


def test_relay_switched_off_and_wrong_user(env, relay):
    url = "/v1/bawthub/api/preferences"
    assert relay.get(f"{url}?user=other", headers=TURN).status_code == 403
    env[access.SETTING_KEY] = False
    for method in ("GET", "PUT"):
        res = relay.request(method, url, headers=TURN)
        assert res.status_code == 403 and "admin_change" in res.json()["detail"]
    upload = relay.post("/v1/bawthub/api/v1/tts/admin/pocket/voices", headers=TURN)
    assert upload.status_code == 403 and "admin_change" not in upload.json()["detail"]
    assert "admin_change" not in relay.put("/v1/bawthub/api/auth/accounts", headers=TURN).text
    assert not SENT


def test_relay_reports_a_redirect_instead_of_sending_the_turn_there(relay):
    res = relay.get("/v1/bawthub/api/campus/houses/h1/preview", headers=TURN, follow_redirects=False)
    assert (res.status_code, res.json()) == (200, {"location": "http://preview.test/x"})


def test_the_switch_is_for_people(env):
    app = FastAPI()
    app.include_router(access_routes.router)
    http = TestClient(app)
    url = "/v1/admin/bot-admin-access"
    env.clear()
    assert http.get(url, headers=BEARER).json() == {"enabled": False, "recent": []}
    assert http.put(url, json={"enabled": True}, headers=TURN).status_code == 401
    assert http.put(url, json={"enabled": True}, headers=BEARER).json()["enabled"] is True
    assert http.put(url, json={"enabled": False}, headers=TURN).status_code == 403
    assert is_protected_setting_key(access.SETTING_KEY)
