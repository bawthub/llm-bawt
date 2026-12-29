"""TASK-4143: reading, changing and choosing ready tools over the API, on a private PostgreSQL."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt import runtime_settings
from llm_bawt.bot_tags.store import BotTagStore
from llm_bawt.integrations.bawthub_mcp.client import BawtHubMcpToolError, McpToolDefinition
from llm_bawt.integrations.mcp_servers.service import ResolvedServer
from llm_bawt.ready_tools.titles import TOOL_TITLES
from llm_bawt.ready_tools import MAX_READY, OWN_KEY, SHARED_KEY, combine
from llm_bawt.runtime_settings import RuntimeSettingsStore
from llm_bawt.service import ready_tools_admin
from llm_bawt.service.routes import ready_tools as routes
from tests.bot_tag_fixtures import insert_bot, tag
from tests.test_bot_tags_pg import rig  # noqa: F401

pytestmark = pytest.mark.integration

OFFERED = ("bots_grant_set", "companion_remember", "context_recall", "home_look_at", "ops_approvals_list",
           "tasks_board", "web_search")
CHAT_DEFAULT = list(combine(None, chat=True).tools)
CLAUDE_DEFAULT = list(combine(None).tools)


@pytest.fixture
def env(rig, monkeypatch):  # noqa: F811
    profiles = rig.store()
    settings = object.__new__(RuntimeSettingsStore)
    settings.config, settings.engine = None, rig.engine
    monkeypatch.setattr(runtime_settings, "RuntimeSettingsStore", lambda _config: settings)
    tags = BotTagStore(rig.engine)
    tags.create_role("coder", "Coder")
    tags.create_role("lead", "Lead", capabilities=["coordinate"])
    claude = {"harness": "claude-code", "agent_backend": "claude-code", "bot_type": "agent"}
    with rig.engine.begin() as conn:
        conn.execute(text("CREATE TABLE tool_call_records (bot_id text, tool_name text, arguments_json text,"
                          " created_at timestamptz DEFAULT now())"))
        insert_bot(conn, "chatty", harness="chat", uses_tools=True, include_in_global_search=True)
        insert_bot(conn, "mute", harness="chat", uses_tools=False, include_in_global_search=True)
        for slug, model in (("nova", "cloud"), ("ada", "cloud"), ("homebody", "home")):
            insert_bot(conn, slug, default_model=model, include_in_global_search=True,
                       **claude | ({"harness": "claude-proxy"} if model == "home" else {}))
        insert_bot(conn, "dex", harness="codex", agent_backend="codex", bot_type="agent",
                   include_in_global_search=True)
        tag(conn, "nova", "coder")
        tag(conn, "homebody", "coder")
        tag(conn, "ada", "lead")
    config = SimpleNamespace(resolve_model=lambda ref, harness=None, default=None: (
        {"access_path_provider": "local"} if (ref, harness) == ("home", "claude-proxy") else default))
    state = SimpleNamespace(settings=settings, tags=tags, engine=rig.engine, published=[], hub_down=False,
                            docs_down=False, docs_signed_out=False)
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=config))
    monkeypatch.setattr(routes, "get_bot_profile_store", lambda _c: profiles)
    monkeypatch.setattr(routes.profile_routes, "_invalidate_bot_instance_cache", lambda *_a: None)
    monkeypatch.setattr(routes.profile_routes, "_invalidate_all_instance_cache", lambda *_a: None)

    async def publish(_service, bot):
        state.published.append(bot)
    monkeypatch.setattr(routes.profile_routes, "_publish_bot_profile_changed", publish)

    server = SimpleNamespace(slug="docs", name="Docs")
    live = ResolvedServer("docs", "Docs", "https://docs.example.com/mcp", "streamable_http", {})
    monkeypatch.setattr(ready_tools_admin, "McpServers", lambda _c: SimpleNamespace(
        granted=lambda bot: [server] if bot in ("chatty", "nova") else [],
        store=SimpleNamespace(servers_for=lambda _bot, on: [server] if "coder" in on else []),
        resolve_for_bot=lambda _bot, _tags: [] if state.docs_signed_out else [live],
        resolve_one=lambda _bot, _slug: None if state.docs_signed_out else live))

    def docs_catalog(_self, _server):
        if state.docs_down:
            raise ConnectionError("refused: secret-detail")
        return [McpToolDefinition("docs__search_docs", "[Docs] Search the docs. Slowly.")]
    monkeypatch.setattr(ready_tools_admin.RemoteMcpTools, "catalog", docs_catalog)

    def hub_tools(_self, _target):
        if state.hub_down:
            raise BawtHubMcpToolError("refused: secret-detail")
        return [McpToolDefinition(n, f"{n} for models.") for n in OFFERED]
    monkeypatch.setattr(ready_tools_admin.ReadyToolsAdmin, "_bawthub_tools", hub_tools)
    app = FastAPI()
    app.include_router(routes.router)
    state.http = TestClient(app)

    def on(bot):
        body = state.http.get(f"/v1/bots/{bot}/ready-tools").json()
        return {t["name"]: t["sources"] for t in body["tools"] if t["on"]}
    state.on = on
    state.patch = lambda bot, **body: state.http.patch(f"/v1/bots/{bot}/ready-tools", json=body)
    return state


def test_an_unedited_bot_shows_its_default(env):
    body = env.http.get("/v1/bots/chatty/ready-tools").json()
    assert (body["kind"], body["supported"], body["changed"], body["max"]) == ("chat", True, False, MAX_READY)
    assert env.on("chatty") == {name: ["default"] for name in CHAT_DEFAULT}
    assert list(env.on("nova")) == CLAUDE_DEFAULT
    assert env.on("homebody") == {"web_search": ["default"]}  # a local model
    assert env.http.get("/v1/bots/nobody/ready-tools").status_code == 404


def test_a_bots_picks_and_switches_and_reset(env):
    # A bot may give the name the way Claude Code shows it.
    added = env.patch("chatty", add=["mcp__bawthub__tasks_board", "docs__search_docs"])
    assert added.status_code == 200 and added.json()["changed"]
    assert env.on("chatty")["tasks_board"] == env.on("chatty")["docs__search_docs"] == ["bot"]
    # Named for a person without asking any server; a connected server's summary comes with its live list.
    named = {t["name"]: (t["title"], t["summary"]) for t in added.json()["tools"]}
    assert named["tasks_board"] == TOOL_TITLES["tasks_board"]
    assert named["docs__search_docs"] == ("Search docs", None)
    env.patch("chatty", switch_off=["context_recall"], remove=["tasks_board"])
    assert set(env.on("chatty")) == {*CHAT_DEFAULT, "docs__search_docs"} - {"context_recall"}
    # Adding a tool the bot already inherits switches it on and stores no pick.
    env.patch("chatty", add=["context_recall"], remove=["docs__search_docs"])
    assert env.settings.get_value("bot", "chatty", OWN_KEY) is None
    env.patch("chatty", switch_off=["context_recall"])
    assert not env.http.delete("/v1/bots/chatty/ready-tools").json()["changed"]
    assert list(env.on("chatty")) == CHAT_DEFAULT
    assert set(env.published) == {"chatty"}


def test_a_tags_list_reaches_every_bot_with_it_and_keeps_their_picks(env):
    env.patch("nova", add=["web_search"])
    env.published.clear()
    lists = env.http.put("/v1/ready-tools/tags/coder", json={"tools": ["media_queue", "docs__search_docs"]}).json()
    assert lists["tags"] == {"coder": ["docs__search_docs", "media_queue"]}
    assert env.on("nova")["media_queue"] == ["tag:coder"] and env.on("nova")["web_search"] == ["bot"]
    assert set(CLAUDE_DEFAULT) <= set(env.on("nova"))
    assert env.published == ["nova"]  # not the local-model bot, which tag lists don't reach
    with env.engine.begin() as conn:
        tag(conn, "chatty", "coder")
    assert env.on("chatty")["media_queue"] == ["tag:coder"]  # chat bots too
    env.tags.rename_role("coder", "builder")
    assert env.on("nova")["media_queue"] == ["tag:builder"]
    assert env.http.patch("/v1/ready-tools/tags/builder", json={"remove": ["media_queue", "docs__search_docs"]}
                          ).json()["tags"] == {}


def test_deleting_a_tag_drops_its_list(env):
    env.tags.create_role("spare", "Spare")
    env.http.put("/v1/ready-tools/tags/spare", json={"tools": ["media_queue"]})
    env.tags.delete_role("spare")
    env.tags.create_role("spare", "Spare")
    assert env.http.get("/v1/ready-tools").json()["tags"] == {}


def test_a_default_reaches_its_kind_of_bot_only_and_can_be_restored(env):
    body = env.http.patch("/v1/ready-tools/defaults/chat", json={"add": ["web_search"]}).json()
    assert body["defaults"]["chat"] == {"tools": sorted([*CHAT_DEFAULT, "web_search"]), "changed": True}
    assert body["defaults"]["claude"] == {"tools": CLAUDE_DEFAULT, "changed": False}
    assert "web_search" in env.on("chatty") and "web_search" not in env.on("nova")
    assert env.http.put("/v1/ready-tools/defaults/chat", json={"tools": []}).status_code == 200
    assert env.on("chatty") == {}
    env.http.delete("/v1/ready-tools/defaults/chat")
    assert list(env.on("chatty")) == CHAT_DEFAULT
    assert env.settings.get_value("global", "*", SHARED_KEY) is None


def test_a_write_that_puts_a_bot_over_the_limit_names_it_and_changes_nothing(env):
    spare = sorted(set(TOOL_TITLES) - set(CLAUDE_DEFAULT))
    room = MAX_READY - len(CLAUDE_DEFAULT)
    env.patch("nova", add=spare[:room])
    refused = env.http.put("/v1/ready-tools/tags/coder", json={"tools": [spare[room]]})
    assert refused.status_code == 422 and "give nova 31 ready tools" in refused.json()["detail"]
    assert env.http.get("/v1/ready-tools").json()["tags"] == {}
    assert env.patch("nova", add=[spare[room]]).status_code == 422
    # A bot that went over some other way can still be trimmed.
    env.settings.set_value("global", "*", SHARED_KEY, {"coder": spare[room:room + 3]})
    assert len(env.http.get("/v1/bots/nova/ready-tools").json()["left_out"]) == 3
    assert env.patch("nova", remove=[spare[0]]).status_code == 200


@pytest.mark.parametrize("path,name,why", [
    ("bots/chatty/ready-tools", "no_such_tool", "This bot has no tool called 'no_such_tool'"),
    ("bots/ada/ready-tools", "docs__search_docs", "This bot has no tool"),
    ("bots/nova/ready-tools", "mcp__playwright__browser_click", "just one of its tools"),
    ("bots/dex/ready-tools", "tasks_board", "Codex decides"),
    ("bots/mute/ready-tools", "tasks_board", "turned off"),
    ("ready-tools/tags/lead", "docs__search_docs", "Bots with this tag have no tool"),
    ("ready-tools/defaults/claude", "docs__search_docs", "These bots have no tool"),
])
def test_a_tool_that_cant_be_ready_is_refused_with_the_reason(env, path, name, why):
    response = env.http.patch(f"/v1/{path}", json={"add": [name]})
    assert response.status_code == 422 and why in response.json()["detail"]


def test_unknown_lists_are_not_found(env):
    for path in ("tags/none", "tags/chat", "defaults/codex"):
        assert env.http.patch(f"/v1/ready-tools/{path}", json={"add": ["tasks_board"]}).status_code == 404


def _names(server):
    return {t["name"] for t in server["tools"]}


def test_the_choices_leave_out_what_the_bot_cant_use(env):
    # Memory is on until someone turns it off (TASK-4089).
    assert "companion_remember" not in env.http.get("/v1/bots/chatty/tools").json()["off"]
    env.settings.set_value("bot", "chatty", "companion_memory", False)
    body = env.http.get("/v1/bots/chatty/tools").json()
    hub, docs = body["servers"]
    assert _names(hub) == {"context_recall", "tasks_board"}
    assert body["off"]["companion_remember"] and body["off"]["working_memory_list"]
    assert body["off"]["web_search"] == "Web search is off for this bot."
    with env.engine.begin() as conn:
        conn.execute(text("UPDATE bot_profiles SET uses_search = true WHERE slug = 'chatty'"))
    searching = env.http.get("/v1/bots/chatty/tools").json()
    assert "web_search" in _names(searching["servers"][0]) and "web_search" not in searching["off"]
    board = next(t for t in hub["tools"] if t["name"] == "tasks_board")
    assert board["title"] == "Open the task board" and board["tokens"] > 0
    assert docs["tools"][0]["title"] == "Search docs" and docs["tools"][0]["summary"] == "Search the docs."
    assert "can't save memories" in docs["warning"] and hub["warning"] is None
    # A coordinator may use the Look at list; the tag's own picker offers it too.
    assert "home_look_at" in _names(env.http.get("/v1/bots/ada/tools").json()["servers"][0])
    assert "home_look_at" in _names(env.http.get("/v1/ready-tools/tags/lead/tools").json()["servers"][0])
    default = env.http.get("/v1/ready-tools/defaults/claude/tools").json()
    assert [s["id"] for s in default["servers"]] == ["bawthub"] and default["off"] == {}
    assert not _names(default["servers"][0]) & {"home_look_at", "ops_approvals_list", "bots_grant_set"}


def test_lookups_count_exact_names_for_the_bots_a_list_reaches(env):
    calls = [("nova", "ToolSearch", "select:mcp__bawthub__web_search,mcp__bawthub__tasks_board"),
             ("nova", "ToolSearch", "select:web_search"), ("nova", "ToolSearch", "web search"),
             ("ada", "ToolSearch", "select:web_search"), ("chatty", "tool_search", "select:web_search")]
    with env.engine.begin() as conn:
        for bot, tool, query in calls:
            conn.execute(text("INSERT INTO tool_call_records (bot_id, tool_name, arguments_json) VALUES (:b, :t, :a)"),
                         {"b": bot, "t": tool, "a": json.dumps({"query": query})})
        tag(conn, "ada", "lead", "private")

    def lookups(path):
        return next(t["lookups"] for t in env.http.get(path).json()["servers"][0]["tools"]
                    if t["name"] == "web_search")
    assert lookups("/v1/bots/nova/tools") == lookups("/v1/ready-tools/tags/coder/tools") == 2
    # What a private bot looks up never shows in a shared list.
    assert lookups("/v1/ready-tools/defaults/claude/tools") == 2


def test_a_server_that_doesnt_answer_is_reported_and_the_rest_still_listed(env):
    env.docs_down = True
    hub, docs = env.http.get("/v1/bots/nova/tools").json()["servers"]
    assert hub["status"] == "ok" and hub["tools"]
    assert docs["status"] == "unavailable" and docs["reason"] and "secret-detail" not in docs["reason"]
    env.docs_down, env.docs_signed_out, env.hub_down = False, True, True
    for path in ("bots/nova/tools", "ready-tools/tags/coder/tools"):
        hub, docs = env.http.get(f"/v1/{path}").json()["servers"]
        assert "sign in" in docs["reason"]
        assert hub["status"] == "unavailable" and "secret-detail" not in hub["reason"]


def test_a_bot_that_cant_have_a_list_says_why(env):
    for bot, why in (("dex", "Codex"), ("mute", "turned off")):
        for body in (env.http.get(f"/v1/bots/{bot}/{path}").json() for path in ("ready-tools", "tools")):
            assert body["supported"] is False and why in body["reason"]
