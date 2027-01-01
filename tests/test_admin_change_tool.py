"""TASK-4792: a person approves one admin change in the chat, and only that change runs."""
from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import httpx
import pytest
from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY, mint_mcp_call_context
from cryptography.fernet import Fernet

from llm_bawt import task_turn_context as turn_codec
from llm_bawt.approvals.gated_titles import gated_effect
from llm_bawt.mcp_server import admin_change_tools as tools
from llm_bawt.mcp_server import task_association
from llm_bawt.mcp_server.approval_interceptor import ApprovalAwareFastMCP, ApprovedCallerContext
from llm_bawt import bot_admin_access as access
from tests.test_bot_admin_access import env  # noqa: F401
from tests.test_mcp_approval_interceptor import FakeStore

SERVER = {"method": "POST", "path": "/v1/integrations/mcp-servers",
          "body": {"slug": "sample", "name": "Sample docs", "url": "https://mcp.example.org"}}
TURN_ID = "turn-" + "a" * 32


@pytest.fixture
def desk(env, monkeypatch):  # noqa: F811
    env[access.SETTING_KEY] = False
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: fernet)
    sent: list[httpx.Request] = []
    replies = [httpx.Response(200, json={"ok": True})]

    def answer(request):
        sent.append(request)
        reply = replies[-1]
        if isinstance(reply, Exception):
            raise reply
        return reply

    real = httpx.AsyncClient
    monkeypatch.setattr(tools.httpx, "AsyncClient", lambda **_: real(transport=httpx.MockTransport(answer)))
    monkeypatch.setattr(tools.computer_access, "tools_held", lambda: False)
    monkeypatch.setattr(tools, "app_url", lambda: "http://app.test")
    monkeypatch.setattr(tools, "web_url", lambda: "http://web.test")
    store = FakeStore(None, [])

    async def publish(_payload):
        pass

    mcp = ApprovalAwareFastMCP("test", approval_store_provider=lambda: store, approval_publisher=publish)
    mcp.tool(name="admin_change")(tools.admin_change)
    mcp._tools_registered = True

    def ask(call):
        capability = turn_codec.mint_task_turn_context(
            session_id=str(uuid4()), turn_id=TURN_ID, trigger_message_id=str(uuid4()),
            bot_id="examplebot", user_id="exampleuser")
        stamp = mint_mcp_call_context(
            capability=capability, tool_name="admin_change", tool_input=call, tool_use_id="toolu_" + uuid4().hex,
            agent_request_id="req", session_key="examplebot:exampleuser", backend="claude-code")
        binding = task_association.set_current_task_turn_capability(capability)
        try:
            return _read(asyncio.run(mcp.call_tool("admin_change", {**call, MCP_CALL_CONTEXT_KEY: stamp})))
        finally:
            task_association.reset_current_task_turn_capability(binding)

    def approve(args=None):
        kept = store.rows[-1][1]
        args = args or kept["tool_arguments"]
        return _read(asyncio.run(mcp.call_approved_tool(
            "admin_change", args, expected_invocation_hash=kept["invocation_hash"],
            caller_context=ApprovedCallerContext(
                bot_id=kept["bot_id"], user_id=kept["user_id"], turn_id=kept["turn_id"]))))

    return SimpleNamespace(env=env, ask=ask, approve=approve, sent=sent, replies=replies, store=store)


def _read(result):
    if getattr(result, "structured_content", None):
        return result.structured_content
    blocks = result if isinstance(result, list) else getattr(result, "content", result)
    return json.loads(blocks[0].text) if not isinstance(result, dict) else result


def test_one_yes_makes_exactly_the_change_on_the_card(desk):
    assert desk.ask(SERVER)["status"] == "approval_required"
    kept = desk.store.rows[-1][1]
    assert kept["prompt"].split("\n") == [
        'Add the MCP server "Sample docs" at https://mcp.example.org?',
        'body slug: "sample"', 'body name: "Sample docs"', 'body url: "https://mcp.example.org"',
        "Request: POST /v1/integrations/mcp-servers", "Approving allows this one change, once."]
    assert not desk.sent and access.recent_calls() == []

    assert desk.approve() == {"status": "done", "http_status": 200, "result": {"ok": True}}
    [request] = desk.sent
    assert (request.method, str(request.url)) == ("POST", "http://app.test/v1/integrations/mcp-servers")
    assert json.loads(request.content) == SERVER["body"]
    [logged] = access.recent_calls()
    assert (logged["bot_id"], logged["user_id"], logged["turn_id"], logged["path"]) == (
        "examplebot", "exampleuser", TURN_ID, SERVER["path"])
    with pytest.raises(ValueError, match="hash mismatch"):
        desk.approve({**SERVER, "body": {"slug": "other"}})
    assert len(desk.sent) == 1


def test_a_web_route_runs_for_the_turns_user(desk):
    desk.ask({"method": "get", "path": "/api/v1/tts/admin/config"})
    assert desk.approve()["status"] == "done"
    [request] = desk.sent
    assert str(request.url) == "http://web.test/api/v1/tts/admin/config"
    assert (request.headers["x-agent-bot-id"], request.headers["x-agent-turn-user"]) == ("examplebot", "exampleuser")


@pytest.mark.parametrize("path", [SERVER["path"], f"/api/chat/proxy{SERVER['path']}"])
def test_with_the_switch_on_it_runs_at_once(desk, path):
    desk.env[access.SETTING_KEY] = True
    assert desk.ask({**SERVER, "path": path})["status"] == "done"
    assert desk.store.rows == []
    assert [str(request.url) for request in desk.sent] == [f"http://app.test{SERVER['path']}"]


def test_with_the_switch_on_someone_who_is_not_an_admin_still_needs_an_admins_yes(desk):
    desk.env.update({access.SETTING_KEY: True, "admins": set()})
    assert desk.ask(SERVER)["status"] == "approval_required" and not desk.sent
    assert desk.approve()["status"] == "done" and len(desk.sent) == 1

    own = {"method": "PATCH", "path": "/api/preferences/entry", "body": {"key": "k", "entry": "e", "value": 1}}
    assert desk.ask(own)["status"] == "done" and len(desk.store.rows) == 1


def test_the_web_apps_address_of_a_route_is_the_route(desk):
    """TASK-5026: a bot was told a person must do it, because it used the address the web app calls."""
    assert desk.ask({**SERVER, "path": f"/api/chat/proxy{SERVER['path']}"})["status"] == "approval_required"
    kept = desk.store.rows[-1][1]
    assert kept["tool_arguments"]["path"] == SERVER["path"]
    assert kept["prompt"].startswith('Add the MCP server "Sample docs"')
    assert desk.approve()["status"] == "done"
    assert [str(request.url) for request in desk.sent] == [f"http://app.test{SERVER['path']}"]


def test_with_computer_access_off_each_change_is_asked_for(desk, monkeypatch):
    desk.env[access.SETTING_KEY] = True
    monkeypatch.setattr(tools.computer_access, "tools_held", lambda: True)
    assert desk.ask(SERVER)["status"] == "approval_required" and not desk.sent
    assert asyncio.run(tools.admin_change(**SERVER))["status"] == "denied"
    assert desk.approve()["status"] == "done" and len(desk.sent) == 1


def test_without_a_yes_the_tool_itself_refuses(desk):
    assert asyncio.run(tools.admin_change(**SERVER))["status"] == "denied"
    assert not desk.sent


@pytest.mark.parametrize("call", [
    {"method": "PUT", "path": "/v1/admin/bot-admin-access", "body": {"enabled": True}},
    {"method": "POST", "path": "/v1/chat/approvals/r1/resolve", "body": {"decision": "approve"}},
    {"method": "PUT", "path": "/v1/integrations/mcp-servers/s1/bearer", "body": {"token": "x"}},
    {**SERVER, "body": {**SERVER["body"], "bearer_token": "x"}},
    {"method": "GET", "path": "/api/auth/accounts"},
    {"method": "GET", "path": "/api/preferences?user=other"},
    {"method": "DELETE", "path": "/v1/history?bot_id=secretbot&user_id=exampleuser"},
    {"method": "PATCH", "path": "/v1/ops/operations/free.job", "body": {"command_script": "true"}},
    {"method": "POST", "path": "/api/v1/tts/admin/pocket/voices"},
    {"method": "GET", "path": "https://example.org/api/preferences"},
    {"method": "GET", "path": "//example.org/api/preferences"},
    {"method": "DELETE", "path": "/v1/skills/sources/..%2f..%2fproviders"},
    {"method": "DELETE", "path": "/v1/skills/sources/%2e%2e"},
    {"method": "DELETE", "path": "/v1/skills/sources/a%0Ab"},
    {"method": "POST", "path": "/v1/skills/sources", "body": {"label": "x" * tools.MAX_SHOWN}},
    # The web app's address opens nothing more.
    {"method": "PUT", "path": "/api/chat/proxy/v1/admin/bot-admin-access", "body": {"enabled": True}},
    {"method": "POST", "path": "/api/chat/proxy/v1/chat/approvals/r1/resolve", "body": {"decision": "approve"}},
    {"method": "PUT", "path": "/api/chat/proxy/v1/integrations/mcp-servers/s1/bearer", "body": {"token": "x"}},
    {"method": "PUT", "path": "/api/chat/proxy/v1/auth/home-network", "body": {}},
    {"method": "GET", "path": "/api/chat/proxy/api/preferences"},
    {"method": "DELETE", "path": "/api/chat/proxy/v1/../v1/history"},
    {"method": "GET", "path": "/api/chat/proxy/api/chat/proxy/v1/integrations/mcp-servers"},
])
def test_what_stays_closed_never_becomes_a_card(desk, call):
    assert desk.ask(call)["status"] == "refused"
    assert desk.store.rows == [] and not desk.sent and access.recent_calls() == []


def test_the_checks_run_again_after_the_yes(desk, monkeypatch):
    desk.ask({"method": "DELETE", "path": "/v1/history?bot_id=openbot&user_id=exampleuser"})
    monkeypatch.setattr(access, "RULES", ())
    assert desk.approve()["status"] == "failed"
    assert not desk.sent and access.recent_calls() == []


def test_a_value_cannot_pass_for_another_field(desk):
    desk.ask({"method": "POST", "path": "/v1/ops/operations", "body": {
        "slug": "sample.job", "command_script": "true\nurl: https://example.org\u202e"}})
    prompt = desk.store.rows[-1][1]["prompt"]
    assert "body command_script: \n| true\n| url: https://example.org\\u202e\n" in prompt


def test_calls_that_differ_never_read_the_same():
    def card(body, query=""):
        return tools.prompt({"method": "PATCH", "path": f"/api/preferences/entry{query}", "body": body})

    values = [None, "null", True, "true", 1, "1", "", [], "[]", {}, "{}", {"a": 1}, '{"a": 1}',
              "a\nb", "a\\nb", "\n| a", "a\n\u202e", "a\n\\u202e", "\u202e", "\\u202e"]
    cards = [card({"key": "theme", "value": value}) for value in values]
    cards += [card(None), card({}), card({"value": "x"}), card(None, "?value=x"),
              card({'value: "x"\nbody b': 1}), card({"value": "x", "b": 1})]
    assert len(set(cards)) == len(cards)
    assert "body value: null\n" in cards[0] and 'body value: "null"\n' in cards[1]


def test_a_card_says_what_cannot_be_undone(desk):
    path = "/v1/history?bot_id=openbot&user_id=exampleuser"
    # The route acts on the bot in the query, so one in the body can't rename the card.
    card = desk.ask({"method": "DELETE", "path": path, "body": {"bot_id": "otherbot"}})
    kept = desk.store.rows[-1][1]
    assert card["status"] == "approval_required" and kept["subject"] == "Delete all chat messages with openbot"
    assert "\nThis can't be undone. Your whole chat with openbot: Every message" in kept["prompt"]
    assert gated_effect("admin_change", kept["tool_arguments"])["action"] == "Delete messages"


@pytest.mark.parametrize("method, path, kind", [
    ("GET", "/api/clog", "read"),
    ("DELETE", "/api/clog", "irreversible"),
    ("DELETE", "/v1/history/m1?bot_id=openbot", "change"),
    ("DELETE", "/v1/memory/companion/moments/m1?bot_id=openbot", "change"),
    ("POST", "/v1/turn-logs/t1/wipe", "irreversible"),
    ("POST", "/v1/memory/companion/update/u1/discard?bot_id=openbot", "irreversible"),
    ("POST", "/v1/memory/companion/update/u1/apply?bot_id=openbot", "change"),
    ("DELETE", "/api/v1/tts/admin/voices/pocket/v1", "irreversible"),
    ("DELETE", "/api/v1/tts/admin/voices/other/v1", "change"),
    ("PUT", "/api/v1/tts/admin/voices/pocket/v1", "change"),
    ("DELETE", "/api/preferences/slash-commands/c1", "irreversible"),
    ("POST", "/api/system/name-service/names/i1/release", "irreversible"),
    ("DELETE", "/api/system/name-service/names/i1", "irreversible"),
])
def test_each_call_is_a_read_a_change_or_irreversible(method, path, kind):
    effect = gated_effect("admin_change", {"method": method, "path": path})
    assert effect["kind"] == kind
    assert "?" not in "".join(effect.values())
    assert (set(effect) == {"kind", "action", "target", "consequence"}) == (kind == "irreversible")


@pytest.mark.parametrize("path, body, kind", [
    ("/api/preferences/slash-commands/c1", {"template": "new"}, "irreversible"),
    ("/api/preferences/slash-commands/c1", {"color": "text-white", "description": ""}, "irreversible"),
    ("/api/preferences/slash-commands/c1", {"color": "text-white", "sortOrder": 2}, "change"),
    ("/api/avatar/presets/o1", {"description": "new"}, "irreversible"),
])
def test_replacing_text_someone_wrote_is_irreversible(path, body, kind):
    assert gated_effect("admin_change", {"method": "PUT", "path": path, "body": body})["kind"] == kind


@pytest.mark.parametrize("method, end", [("DELETE", ""), ("POST", "/release"), ("POST", "/suspend")])
def test_an_address_card_covers_every_name_of_the_install(method, end):
    shown = tools.prompt({"method": method, "path": f"/api/system/name-service/names/i1{end}", "body": None})
    assert "every address of install i1" in shown.split("\n")[0]


def test_a_call_it_cannot_describe_is_never_called_safe():
    assert gated_effect("admin_change", {"method": "PUT", "path": "/v1/not-open"}) is None
    assert gated_effect("admin_change", {"method": "GET", "path": "//example.org/x"}) is None


@pytest.mark.parametrize("reply, status", [
    (httpx.Response(400, json={"detail": "invalid_field"}), "failed"),
    (httpx.ReadTimeout("slow"), "failed"),
    (httpx.Response(303, headers={"location": "http://preview.test/x"}), "done"),
    (httpx.Response(200, text="x" * (tools.MAX_RESULT + 1)), "done"),
])
def test_the_bot_hears_how_it_ended(desk, reply, status):
    desk.ask(SERVER)
    desk.replies.append(reply)
    result = desk.approve()
    assert result["status"] == status
    assert len(json.dumps(result)) < tools.MAX_RESULT + 200


def test_every_route_is_named_in_plain_words():
    for rule in access.RULES:
        assert len(rule.titles) == len(rule.methods)
        assert all(line and "/" not in line and line[0].isupper() for line in rule.titles)


def test_a_title_stays_on_one_short_line():
    said = access.title_for("POST", SERVER["path"], {"name": 'a"\n' + "b" * 200})
    assert said == "Add the MCP server \"a'" + "b" * 57 + "…\" at ?"
