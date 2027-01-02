"""Regular bots: BawtHub MCP tools with deferred discovery (TASK-2599, TASK-2807)."""
from __future__ import annotations

import re

import asyncio
import json
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import mcp.types as mcp_types
from agent_bridge.mcp_call_context import MCP_CALL_CONTEXT_KEY
import pytest

from llm_bawt.integrations.bawthub_mcp import client as mcp_client
from llm_bawt.integrations.bawthub_mcp.client import (
    BawtHubMcpClient, parse_allowlist,
)
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER
from llm_bawt.tools.executor import ToolExecutor
from llm_bawt.tools.parser import ToolCall, strip_tool_result_tags, tool_result_is_error
from tests.setting_doubles import settings_reader

_EMPTY = {"type": "object", "properties": {}}
# Real SDK objects, so the client reads the field the installed SDK exposes.
CATALOG = [
    mcp_types.Tool(name="memory_search", description="Search stored memories",
                   input_schema={"type": "object", "properties": {
                       "query": {"type": "string", "description": "What to find"},
                       "bot_id": {"type": "string"}},
                       "required": ["query"]}),
    mcp_types.Tool(name="messages_find", description="Find past messages", input_schema=_EMPTY),
    mcp_types.Tool(name="ops_run", description="Run a service operation", input_schema=_EMPTY),
]
RECALL = mcp_client.McpToolDefinition(
    name="context_recall", description="Recall past conversations",
    input_schema={"type": "object", "properties": {"query": {"type": "string"}, "bot_id": {"type": "string"}}})


@pytest.fixture
def client(monkeypatch):
    calls, stamps, stops = [], [], []
    # The real stamp is covered against the real interceptor below.
    monkeypatch.setattr(BawtHubMcpClient, "_call_context",
                        staticmethod(lambda capability, name, arguments, tool_use_id: {"stamp": name}))

    def bounded(coro, _timeout, stop=None):
        stops.append(stop)
        return asyncio.run(coro)

    def fake(kind, value):
        async def run(self, headers, *args):
            if kind == "call":
                name, arguments = args
                stamps.append(arguments.get(MCP_CALL_CONTEXT_KEY))
                args = (name, {k: v for k, v in arguments.items() if k != MCP_CALL_CONTEXT_KEY})
            calls.append((kind, value, headers, args))
            return value
        return run

    monkeypatch.setattr(mcp_client, "run_bounded", bounded)
    monkeypatch.setattr(BawtHubMcpClient, "_list_async", fake("list", CATALOG))
    result = SimpleNamespace(content=[SimpleNamespace(type="text", text='{"ok": true}')], isError=False)
    monkeypatch.setattr(BawtHubMcpClient, "_call_async", fake("call", result))
    out = BawtHubMcpClient("http://mcp.example:8001", parse_allowlist("memory_search, messages_find"))
    out.calls, out.result, out.stamps, out.stops = calls, result, stamps, stops
    return out


def _executor(client, capability="turn-token"):
    return ToolExecutor(user_id="fixture-owner", bot_id="fixture-bot",
                        bawthub_mcp=client, turn_capability=capability)


def test_allowlist_filters_the_server_catalog_and_search_ranks_by_name(client):
    assert [t.name for t in client.search_tools("turn-token", "")] == ["memory_search", "messages_find"]
    assert [t.name for t in client.search_tools("turn-token", "messages")] == ["messages_find"]
    assert client.search_tools("turn-token", "service operation") == []  # ops_run not allowed
    headers = client.calls[0][2]
    # Only the signed turn: the :8001 gate refuses a turn plus a key.
    assert headers == {TASK_TURN_CONTEXT_HEADER: "turn-token"}
    assert client._url == "http://mcp.example:8001/mcp"


def test_multi_word_search_ranks_partial_matches_instead_of_returning_nothing(client):
    # No tool has every word; a model's keyword list must still find tools.
    query = "memory store search facts recall history profile"
    assert [t.name for t in client.search_tools("turn-token", query)] == ["memory_search"]
    assert [t.name for t in client.search_tools("turn-token", "find past memories", limit=5)] == [
        "messages_find", "memory_search"]
    assert client.search_tools("turn-token", "service operation") == []


def test_mixed_intent_query_reaches_every_tool_family_in_the_shipped_catalog():
    # The real server's descriptions for the memory/history/profile family:
    # "memory" and "history" match most of them; ranking must still surface
    # profile, recall and history (messages) discovery in the default five.
    import llm_bawt.mcp_server.server  # noqa: F401  registers tools
    from llm_bawt.integrations.bawthub_mcp.client import McpToolDefinition, rank_tools
    from llm_bawt.mcp_server.registry import mcp

    family = {
        "companion_memory_search", "companion_remember", "messages_find",
        "messages_context", "messages_get_by_id", "messages_search_all",
        "context_recall", "profile",
    }
    catalog = [McpToolDefinition(t.name, t.description or "")
               for t in asyncio.run(mcp.list_tools()) if t.name in family]
    assert {t.name for t in catalog} == family
    found = [t.name for t in rank_tools(catalog, "memory store search facts recall history profile", 5)]
    assert {"context_recall", "profile"} <= set(found)
    assert any(name.startswith("messages_") for name in found)
    assert any(name.startswith("companion_") for name in found)
    # A single-intent query still keeps to its family.
    assert [t.name for t in rank_tools(catalog, "find past messages", 5)][0] == "messages_find"


def test_no_turn_identity_fails_closed_without_a_request(client):
    result = _executor(client, capability=None).execute(
        ToolCall(name="tool_search", arguments={"query": "memory"}, raw_text=""))
    assert tool_result_is_error(result) and "signed turn identity" in result
    assert client.calls == []


def test_warm_cache_still_requires_turn_identity(client):
    client.search_tools("turn-token", "")  # warms the catalog
    result = _executor(client, capability=None).execute(
        ToolCall(name="tool_search", arguments={"query": "memory"}, raw_text=""))
    assert tool_result_is_error(result) and "signed turn identity" in result


def test_an_absent_allowlist_offers_the_full_catalog():
    from llm_bawt.core.initialization import OrchestratorInitializationMixin

    assert parse_allowlist(None) is None
    assert parse_allowlist("") == frozenset() and parse_allowlist([]) == frozenset()

    def init(allowlist):
        settings = {"bawthub_mcp_tool_allowlist": allowlist}
        bot = SimpleNamespace(bot=SimpleNamespace(uses_tools=True), model_definition={},
                              bot_id="fixture-bot", _tools_switched_off=frozenset,
                              _resolve_setting=settings_reader(settings))
        OrchestratorInitializationMixin._init_bawthub_mcp(
            bot, SimpleNamespace(MCP_SERVER_URL="http://mcp.example:8001"))
        return bot.bawthub_mcp.allowlist

    # No opt-in switch: every regular tool-using bot gets BawtHub MCP, and
    # without the setting that is everything the server offers (TASK-2807).
    assert init(None) is None
    assert init("") == frozenset()
    assert init("messages_find") == {"messages_find"}


@pytest.fixture
def full_client(client):
    """The same fake server, with no allowlist: the bot sees its whole catalog."""
    client._allowlist = None
    return client


def test_no_allowlist_offers_every_tool_including_the_approval_gated_one(full_client):
    full_client._catalog = []
    assert [t.name for t in full_client.catalog("turn-token")] == [
        "memory_search", "messages_find", "ops_run"]
    assert full_client.allows("ops_run")


def test_approval_gated_call_reaches_the_server_and_returns_its_hold(full_client):
    # TASK-3486: the server holds the call and publishes the approval card;
    # the chat turn gets approval_required back instead of a local refusal.
    held = '{"status": "approval_required", "approval_request_id": "req-1", "tool": "ops_run"}'
    full_client.result.content = [SimpleNamespace(type="text", text=held)]
    full_client._catalog = []
    result = _executor(full_client).execute(ToolCall(
        name="ops_run", arguments={"operation": "x.restart"}, raw_text="", tool_use_id="toolu_9"))
    assert not tool_result_is_error(result)
    assert "approval_required" in result and "req-1" in result
    assert full_client.calls[-1][0] == "call" and full_client.calls[-1][3][0] == "ops_run"


def test_no_allowlist_cold_cache_dispatches_a_known_name_after_discovery(full_client):
    # A name learned in an earlier turn is callable once the catalog loads.
    result = _executor(full_client).execute(ToolCall(
        name="messages_find", arguments={"query": "x"}, raw_text="", tool_use_id="toolu_1"))
    assert not tool_result_is_error(result)
    assert [c[0] for c in full_client.calls] == ["list", "call"]


def test_no_allowlist_unknown_name_stays_unknown(full_client):
    result = _executor(full_client).execute(ToolCall(name="nope_tool", arguments={}, raw_text=""))
    assert tool_result_is_error(result) and "Unknown tool" in result


def test_local_tool_keeps_its_name_over_an_mcp_twin(full_client, monkeypatch):
    twin = mcp_types.Tool(name="web_fetch", description="Read a web page", input_schema=_EMPTY)
    full_client._catalog = []
    monkeypatch.setattr(BawtHubMcpClient, "_list_async",
                        lambda self, headers: _async_value([*CATALOG, twin]))
    executor = _executor(full_client)
    found = executor.execute(ToolCall(name="tool_search", arguments={"query": "web page"}, raw_text=""))
    assert "web_fetch" not in strip_tool_result_tags(found)
    assert not executor._mcp_offers("web_fetch")


async def _async_value(value):
    return value


def test_tool_search_loads_schemas_and_renders_tool_references(client):
    executor = _executor(client)
    result = executor.execute(ToolCall(name="tool_search", arguments={"query": "memories"}, raw_text=""))
    assert not tool_result_is_error(result)
    assert json.loads(strip_tool_result_tags(result)) == [
        {"type": "tool_reference", "tool_name": "memory_search"}]
    (definition,) = executor.mcp_tool_definitions()
    assert definition.name == "memory_search"
    assert [(p.name, p.required) for p in definition.parameters] == [("query", True), ("bot_id", False)]


def test_discovered_tool_defaults_omitted_bot_id_to_the_caller(client):
    executor = _executor(client)
    executor.execute(ToolCall(name="tool_search", arguments={"query": "select:memory_search,messages_find"},
                              raw_text=""))
    executor.execute(ToolCall(name="memory_search", arguments={"query": "dogs"}, raw_text=""))
    assert client.calls[-1][3] == ("memory_search", {"query": "dogs", "bot_id": "fixture-bot"})
    executor.execute(ToolCall(name="memory_search", arguments={"query": "dogs", "bot_id": "other"},
                              raw_text=""))
    assert client.calls[-1][3] == ("memory_search", {"query": "dogs", "bot_id": "other"})
    executor.execute(ToolCall(name="messages_find", arguments={}, raw_text=""))
    assert client.calls[-1][3] == ("messages_find", {})


@pytest.mark.parametrize("taken,sent", [(False, "fixture-bot"), (True, "Walter")])
def test_a_bots_own_display_name_as_bot_id_means_itself(client, monkeypatch, taken, sent):
    bots = {"fixture-bot": SimpleNamespace(name="Walter"), **({"walter": SimpleNamespace(name="Walt")} if taken else {})}
    monkeypatch.setattr("llm_bawt.bots.get_bot", bots.get)
    executor = _executor(client)
    executor.execute(ToolCall(name="tool_search", arguments={"query": "select:memory_search"}, raw_text=""))
    executor.execute(ToolCall(name="memory_search", arguments={"query": "dogs", "bot_id": "Walter"}, raw_text=""))
    assert client.calls[-1][3] == ("memory_search", {"query": "dogs", "bot_id": sent})


def test_select_loads_exact_names_and_reports_no_match(client):
    executor = _executor(client)
    executor.execute(ToolCall(name="tool_search",
                              arguments={"query": "select:messages_find,ops_run"}, raw_text=""))
    assert list(executor.mcp_loaded) == ["messages_find"]
    empty = executor.execute(ToolCall(name="tool_search", arguments={"query": "weather"}, raw_text=""))
    assert strip_tool_result_tags(empty) == "No matching tools found."


def test_allowed_tool_calls_under_turn_identity_and_denied_tool_never_calls(client):
    executor = _executor(client)
    ok = executor.execute(ToolCall(name="memory_search", arguments={"query": "dogs", "n": None}, raw_text=""))
    assert strip_tool_result_tags(ok) == '{"ok": true}'
    kind, _, headers, args = client.calls[-1]
    assert kind == "call" and args == ("memory_search", {"query": "dogs"})
    assert headers[TASK_TURN_CONTEXT_HEADER] == "turn-token"
    before = len(client.calls)
    denied = executor.execute(ToolCall(name="ops_run", arguments={}, raw_text=""))
    assert tool_result_is_error(denied) and len(client.calls) == before



def _sdk_result(text=None, structured=None, is_error=False):
    content = [mcp_types.TextContent(type="text", text=text)] if text is not None else []
    return mcp_types.CallToolResult(content=content, structured_content=structured, is_error=is_error)


@pytest.mark.parametrize("result, expected", [
    (_sdk_result(text="found 2", structured={"results": [1, 2]}), "found 2"),
    (_sdk_result(structured={"results": []}), '{"results": []}'),
    (_sdk_result(structured={}), "{}"),
    (_sdk_result(text="   ", structured=[]), "[]"),
    (_sdk_result(), "memory_search returned no content"),
])
def test_result_prefers_text_then_structured_json_never_sdk_repr(client, monkeypatch, result, expected):
    async def call(self, headers, name, arguments):
        return result
    monkeypatch.setattr(BawtHubMcpClient, "_call_async", call)
    out = client.call_tool("turn-token", "memory_search", {"query": "x"}, tool_use_id="call-1")
    assert out == expected and "meta=" not in out


def test_structured_only_result_end_to_end_and_policy_refusal(client, monkeypatch):
    async def call(self, headers, name, arguments):
        return state["result"]
    state = {"result": _sdk_result(structured={"results": []})}
    monkeypatch.setattr(BawtHubMcpClient, "_call_async", call)
    executor = _executor(client)
    ok = executor.execute(ToolCall(name="memory_search", arguments={"query": "x"}, raw_text=""))
    assert strip_tool_result_tags(ok) == '{"results": []}' and not tool_result_is_error(ok)
    state["result"] = _sdk_result(structured={"is_error": True, "error": "access_denied"})
    refused = executor.execute(ToolCall(name="memory_search", arguments={"query": "x"}, raw_text=""))
    assert tool_result_is_error(refused) and "access_denied" in refused

def test_deleted_local_wrappers_are_unknown_tools(client):
    executor = _executor(client)
    for name, args in (("memory", {"action": "search", "query": "x"}),
                       ("search_memories", {"query": "x"}),
                       ("history", {"action": "recent"}),
                       ("self", {"action": "get"}),
                       ("get_user_profile", {})):
        result = executor.execute(ToolCall(name=name, arguments=args, raw_text=""))
        assert tool_result_is_error(result) and "Unknown tool" in result, name
    assert client.calls == []


def test_profile_defaults_to_this_bot_or_this_turns_user(client):
    executor = _executor(client)
    client._allowlist = client._allowlist | {"profile"}
    executor.execute(ToolCall(name="profile", arguments={"action": "get", "entity_type": "bot"},
                              raw_text=""))
    assert client.calls[-1][3] == ("profile", {"action": "get", "entity_type": "bot",
                                               "entity_id": "fixture-bot"})
    executor.execute(ToolCall(name="profile", arguments={"action": "get"}, raw_text=""))
    assert client.calls[-1][3] == ("profile", {"action": "get", "entity_id": "fixture-owner"})


def test_react_tool_search_returns_loaded_usage_inline(client):
    executor = ToolExecutor(user_id="fixture-owner", bot_id="fixture-bot", bawthub_mcp=client,
                            turn_capability="turn-token", inline_loaded_schemas=True)
    result = strip_tool_result_tags(executor.execute(
        ToolCall(name="tool_search", arguments={"query": "select:memory_search"}, raw_text="")))
    assert "memory_search" in result and "What to find" in result


def test_exact_mcp_name_dispatches_before_legacy_aliases(client, monkeypatch):
    from llm_bawt.tools import executor as executor_module

    monkeypatch.setitem(executor_module.normalize_legacy_tool_call.__globals__["LEGACY_TOOL_MAP"],
                        "messages_find", ("history", {"action": "search"}))
    _executor(client).execute(ToolCall(name="messages_find", arguments={"query": "x"}, raw_text=""))
    assert client.calls[-1][3] == ("messages_find", {"query": "x"})


def test_server_error_and_unavailable_server_are_error_results(client, monkeypatch):
    executor = _executor(client)
    client.result.isError = True
    client.result.content[0].text = "approval required"
    held = executor.execute(ToolCall(name="memory_search", arguments={"query": "x"}, raw_text=""))
    assert tool_result_is_error(held) and "approval required" in held
    monkeypatch.setattr(mcp_client, "run_bounded", Mock(side_effect=OSError("refused")))
    down = executor.execute(ToolCall(name="memory_search", arguments={"query": "x"}, raw_text=""))
    assert tool_result_is_error(down) and "refused" in down


def test_mcp_tool_search_replaces_local_memory_history_and_profile_tools(client):
    from llm_bawt.core.base import BaseLLMBawt

    bot = SimpleNamespace(web_fetch_client=None,
                          model_lifecycle=None, ha_native_client=None,
                          memory=object(), bawthub_mcp=client, _web_search_on=lambda: False)
    names = {t.name for t in BaseLLMBawt._get_tool_definitions(bot)}
    assert "tool_search" in names and not names & {"memory", "history", "profile", "self"}
    assert "time" in names  # Local tools without an MCP equivalent stay.


def test_tool_search_lists_the_bots_tool_names_once_the_catalog_is_warm(client):
    # TASK-2839: a chat bot never saw a tool name, so it couldn't tell that
    # bots_send_message existed; tool_search now names every offered tool.
    from llm_bawt.core.base import BaseLLMBawt, warm_mcp_catalog

    bot = SimpleNamespace(web_fetch_client=None,
                          model_lifecycle=None, ha_native_client=None,
                          memory=object(), bawthub_mcp=client, _web_search_on=lambda: False)

    def description():
        return next(t.description for t in BaseLLMBawt._get_tool_definitions(bot)
                    if t.name == "tool_search")

    cold = description()
    assert "memory_search" not in cold  # nothing discovered yet, no server call
    assert client.calls == []
    warm_mcp_catalog(bot, None)  # no turn identity: no discovery
    assert client.calls == []
    warm_mcp_catalog(bot, "turn-token")
    warm = description()
    assert warm.startswith(cold)
    assert warm.endswith("Available tools (load with select:): memory_search, messages_find.")
    assert "ops_run" not in warm  # outside this bot's allowlist
    assert description() == warm  # byte-stable while the catalog holds
    warm_mcp_catalog(bot, "turn-token")
    assert [c[0] for c in client.calls] == ["list"]  # cached: one discovery


def test_chat_core_memory_tools_are_real_definitions_from_turn_one(client):
    # TASK-3194: a chat bot sees context_recall itself, not only its name
    # inside tool_search, calls it directly, and the turn log gets names only.
    from llm_bawt.core.base import BaseLLMBawt, warm_mcp_catalog
    from llm_bawt.tools.definitions import get_tools_prompt
    from llm_bawt.prompts.text import usable_text

    client._allowlist = frozenset({"memory_search", "messages_find", "context_recall"})
    client.catalog("turn-token")
    client._catalog.append(RECALL)
    bot = SimpleNamespace(web_fetch_client=None,
                          model_lifecycle=None, ha_native_client=None,
                          memory=object(), bawthub_mcp=client, _web_search_on=lambda: False)
    warm_mcp_catalog(bot, "turn-token")
    tools = BaseLLMBawt._get_tool_definitions(bot)
    recall = next(t for t in tools if t.name == "context_recall")
    assert "query" in recall.input_schema["properties"]
    search = next(t for t in tools if t.name == "tool_search")
    assert search.description.endswith("(load with select:): memory_search, messages_find.")
    assert bot.advertised_tools == {"tools": [t.name for t in tools],
                                    "tool_search_lists": ["memory_search", "messages_find"]}
    assert [t.name for t in BaseLLMBawt._get_tool_definitions(bot)] == bot.advertised_tools["tools"]
    # The note names only the searches this turn has (TASK-3762).
    assert (usable_text("tools.memory_search_note", None, {"tools": "context_recall"})
            in get_tools_prompt(tools=tools, tool_format="react"))

    # Callable without a tool_search, and bot_id defaults to the caller.
    _executor(client).execute(ToolCall(name="context_recall", arguments={"query": "november"},
                                       raw_text="", tool_use_id="toolu_1"))
    assert client.calls[-1][3] == ("context_recall", {"query": "november", "bot_id": "fixture-bot"})


@pytest.mark.parametrize("setting, gated", [
    ("_companion_memory_on", ("companion_memory_search", "companion_remember")),
    ("_chat_working_memory_on",
     ("working_memory_create", "working_memory_list", "working_memory_update")),
])
def test_memory_tools_are_offered_only_with_their_setting_on(setting, gated, monkeypatch):
    # TASK-3762: they refuse every call from a bot without it.
    from llm_bawt.core.base import BaseLLMBawt, warm_mcp_catalog
    from llm_bawt.tools.definitions import SETTING_GATED_TOOLS

    names = (*gated, "context_recall")
    monkeypatch.setattr(BawtHubMcpClient, "_list_async", lambda self, headers: _async_value(
        [mcp_types.Tool(name=n, description=n, input_schema=_EMPTY) for n in names]))
    on = [False]
    bot = SimpleNamespace(web_fetch_client=None,
                          model_lifecycle=None, ha_native_client=None, bot_id="fixture-bot", user_id="",
                          model_definition={}, _resolve_setting=settings_reader(),
                          bot=SimpleNamespace(uses_tools=True), tool_format="native",
                          _prompt_bot_type="chat",
                          **{**{name: lambda: True for name in SETTING_GATED_TOOLS}, setting: lambda: on[0]})
    bot._get_tool_definitions = lambda: BaseLLMBawt._get_tool_definitions(bot)
    bot._tools_switched_off = lambda: BaseLLMBawt._tools_switched_off(bot)
    BaseLLMBawt._init_bawthub_mcp(bot, SimpleNamespace(MCP_SERVER_URL="http://mcp.example:8001"))
    warm_mcp_catalog(bot, "turn-token")

    def offered():
        return [n for n in names if BaseLLMBawt._offers_tool(bot, n)]

    def loaded():
        """What a search, then a later turn's restore of its result, makes callable."""
        executor, later = _executor(bot.bawthub_mcp), _executor(bot.bawthub_mcp)
        executor.execute(ToolCall(name="tool_search", raw_text="",
                                  arguments={"query": "select:" + ",".join(names)}))
        refs = json.dumps([{"type": "tool_reference", "tool_name": n} for n in names])
        later.restore_loaded_tools([SimpleNamespace(role="tool", content=refs)])
        assert list(later.mcp_loaded) == list(executor.mcp_loaded)
        return executor

    assert offered() == list(loaded().mcp_loaded) == ["context_recall"]
    on[0] = True
    assert offered() == list(loaded().mcp_loaded) == list(names)
    # A search that finds tools the bot always has must not define them twice.
    assert loaded().mcp_tool_definitions(bot._get_tool_definitions()) == []
    bot.tool_format = "none"
    assert offered() == []


def test_a_bot_that_may_search_has_web_search_from_turn_one(client):
    from llm_bawt.core.base import BaseLLMBawt, warm_mcp_catalog

    client._allowlist = None
    client.catalog("turn-token")
    client._catalog.append(mcp_types.Tool(name="web_search", description="Search the web.", input_schema=_EMPTY))
    bot = SimpleNamespace(web_fetch_client=None, model_lifecycle=None, ha_native_client=None,
                          memory=None, bawthub_mcp=client, _web_search_on=lambda: on[0])
    warm_mcp_catalog(bot, "turn-token")
    for on in ([True], [False]):
        assert ("web_search" in {t.name for t in BaseLLMBawt._get_tool_definitions(bot)}) is on[0]


def test_warm_catalog_failure_leaves_tool_search_without_names(client, monkeypatch):
    from llm_bawt.core.base import BaseLLMBawt, warm_mcp_catalog

    monkeypatch.setattr(mcp_client, "run_bounded", Mock(side_effect=OSError("refused")))
    bot = SimpleNamespace(web_fetch_client=None,
                          model_lifecycle=None, ha_native_client=None,
                          memory=object(), bawthub_mcp=client, _web_search_on=lambda: False)
    warm_mcp_catalog(bot, "turn-token")
    tool = next(t for t in BaseLLMBawt._get_tool_definitions(bot) if t.name == "tool_search")
    assert "Available tools" not in tool.description


def test_identity_only_turn_owns_no_conversation(monkeypatch):
    from uuid import uuid4

    from cryptography.fernet import Fernet

    from llm_bawt import task_turn_context as codec
    from llm_bawt.mcp_server import bot_access_identity, task_association

    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(codec, "_get_fernet", lambda: fernet)
    fields = dict(session_id=str(uuid4()), turn_id="turn-" + "c" * 32,
                  trigger_message_id=str(uuid4()), bot_id="fixture-bot", user_id="fixture-owner")
    ordinary = codec.mint_task_turn_context(**fields)
    identity = codec.mint_task_turn_context(**fields, identity_only=True)
    # Ordinary tokens keep their exact payload shape.
    assert "identity_only" not in json.loads(fernet.decrypt(ordinary.encode()))
    assert codec.open_task_turn_context(identity).identity_only is True
    with pytest.raises(codec.TaskTurnContextError):
        codec.require_conversation_authority(codec.open_task_turn_context(identity))

    caller = bot_access_identity.TrustedCaller("fixture-bot", "fixture-owner", "turn")
    for token, owner in ((ordinary, ("fixture-bot", "fixture-owner")), (identity, None)):
        binding = task_association.set_current_task_turn_capability(token)
        try:
            assert bot_access_identity.trusted_session_owner(fields["session_id"], caller) == owner
            # Its message is real, so a chat bot's push can open it (TASK-4104).
            assert bot_access_identity.current_turn_trigger_message_id(
                "fixture-bot", "fixture-owner") == fields["trigger_message_id"]
            if owner is None:
                with pytest.raises(codec.TaskTurnContextError):
                    asyncio.run(task_association.associate_current_task("TASK-1"))
        finally:
            task_association.reset_current_task_turn_capability(binding)



def test_every_tool_path_prompt_offers_discovery(client):
    """ReAct, streamed and non-streamed turns share one prompt and executor setup."""
    from llm_bawt.core.base import BaseLLMBawt
    from llm_bawt.core.prompt_sections import PromptSectionsMixin

    bot = SimpleNamespace(web_fetch_client=None,
                          model_lifecycle=None, ha_native_client=None,
                          memory=object(), bawthub_mcp=client, _web_search_on=lambda: False,
                          bot=SimpleNamespace(uses_tools=True))
    bot._get_tool_definitions = lambda: BaseLLMBawt._get_tool_definitions(bot)
    for tool_format in ("native", "react"):
        bot.tool_format = tool_format
        builder = Mock()
        PromptSectionsMixin._sec_tools(bot, builder, "hello")
        assert "tool_search" in builder.add_section.call_args.args[1], tool_format


# --- Real approval interceptor: per-call stamp from the server-owned turn ---

def _interceptor_rig(monkeypatch):
    """The client calling the real ApprovalAwareFastMCP in-process."""
    from cryptography.fernet import Fernet

    from llm_bawt import task_turn_context as turn_codec
    from llm_bawt.mcp_server import task_association
    from llm_bawt.mcp_server.approval_interceptor import ApprovalAwareFastMCP

    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: fernet)
    capability = turn_codec.mint_task_turn_context(
        session_id="00000000-0000-4000-8000-000000000001", turn_id="turn-" + "a" * 32,
        trigger_message_id="00000000-0000-4000-8000-000000000002", bot_id="fixture-bot", user_id="fixture-owner",
        identity_only=True)
    server = ApprovalAwareFastMCP("test", approval_store_provider=lambda: None)
    executed = []

    @server.tool(name="memory_search")
    async def memory_search(query: str, bot_id: str | None = None):
        owner = task_association.current_task_turn_context()
        executed.append((query, bot_id, owner.bot_id, owner.user_id))
        return {"hits": [query]}

    sent = []

    async def call(self, headers, name, arguments):
        sent.append(dict(arguments))
        binding = task_association.set_current_task_turn_capability(headers[TASK_TURN_CONTEXT_HEADER])
        try:
            return await server.call_tool(name, arguments)
        finally:
            task_association.reset_current_task_turn_capability(binding)

    monkeypatch.setattr(mcp_client, "run_bounded", lambda coro, _timeout, stop=None: asyncio.run(coro))
    monkeypatch.setattr(BawtHubMcpClient, "_call_async", call)
    client = BawtHubMcpClient("http://mcp.example:8001", parse_allowlist("memory_search ops_run"))
    return client, capability, executed, sent


def test_stamped_read_runs_with_the_signed_owner_and_clean_args(monkeypatch):
    client, capability, executed, sent = _interceptor_rig(monkeypatch)
    executor = ToolExecutor(user_id="fixture-owner", bot_id="fixture-bot",
                            bawthub_mcp=client, turn_capability=capability)
    call = ToolCall(name="memory_search", arguments={"query": "dogs"}, raw_text="", tool_use_id="call_1")
    result = executor.execute(call)
    assert not tool_result_is_error(result), result
    assert executed == [("dogs", None, "fixture-bot", "fixture-owner")]
    # The stamp rides only on the wire, bound to the finalized args.
    stamp = sent[0][MCP_CALL_CONTEXT_KEY]
    assert stamp["tool_use_id"] == "call_1" and stamp["backend"] == mcp_client.CALL_CONTEXT_BACKEND
    assert call.arguments == {"query": "dogs"} and MCP_CALL_CONTEXT_KEY not in result
    assert capability not in json.dumps(sent) and capability not in result


@pytest.mark.parametrize("stamp, status", [
    (None, "approval_context_missing"),
    ({"version": 1, "tool_use_id": "x"}, "approval_context_invalid"),
    ("mismatch", "approval_context_invalid"),
])
def test_missing_malformed_or_mismatched_stamp_is_refused(monkeypatch, stamp, status):
    from agent_bridge.mcp_call_context import mint_mcp_call_context

    client, capability, executed, _ = _interceptor_rig(monkeypatch)
    if stamp == "mismatch":
        stamp = mint_mcp_call_context(
            capability=capability, tool_name="memory_search", tool_input={"query": "cats"},
            tool_use_id="call_1", agent_request_id="turn-" + "a" * 32,
            session_key="s", backend=mcp_client.CALL_CONTEXT_BACKEND)
    monkeypatch.setattr(BawtHubMcpClient, "_call_context",
                        staticmethod(lambda *_args: stamp))
    args = {"query": "dogs"}
    if stamp is None:
        monkeypatch.setattr(mcp_client, "MCP_CALL_CONTEXT_KEY", "_unused_key")
    with pytest.raises(mcp_client.BawtHubMcpToolError) as error:
        client.call_tool(capability, "memory_search", args, tool_use_id="call_1")
    assert status in str(error.value) or "not executed" in str(error.value)
    assert executed == []


def test_without_provider_call_id_nothing_is_sent(monkeypatch):
    client, capability, executed, sent = _interceptor_rig(monkeypatch)
    with pytest.raises(mcp_client.BawtHubMcpToolError):
        client.call_tool(capability, "memory_search", {"query": "x"}, tool_use_id="")
    assert sent == [] and executed == []


def test_gated_tool_is_discoverable_when_allowlisted(monkeypatch):
    # TASK-3486: the server asks for approval; the client no longer hides it.
    client, capability, _, _ = _interceptor_rig(monkeypatch)
    monkeypatch.setattr(BawtHubMcpClient, "_list_async",
                        lambda self, headers: _return(CATALOG))
    assert [t.name for t in client.search_tools(capability, "", limit=10)] == ["memory_search", "ops_run"]


async def _return(value):
    return value


# --- Every loop signs real MCP calls (TASK-2614 review) ---

def _react_replies(*replies):
    queue = iter(replies)
    return lambda *_a, **_k: next(queue)


def test_react_tool_loop_signs_mcp_calls_with_a_turn_bound_id(monkeypatch):
    from llm_bawt.models.message import Message
    from llm_bawt.tools.loop import ToolLoop

    client_mcp, capability, executed, sent = _interceptor_rig(monkeypatch)
    loop = ToolLoop(user_id="fixture-owner", bot_id="fixture-bot", tool_format="react",
                    bawthub_mcp=client_mcp, turn_capability=capability)
    llm = SimpleNamespace(supports_native_tools=lambda: False, query=_react_replies(
        'Action: memory_search\nAction Input: {"query": "dogs"}',
        "Final Answer: done"))
    assert "done" in loop.run([Message(role="user", content="hi")], llm)
    assert executed == [("dogs", None, "fixture-bot", "fixture-owner")]
    assert re.fullmatch(r"react_[0-9a-f]{12}_1_0", sent[0][MCP_CALL_CONTEXT_KEY]["tool_use_id"])


def test_native_tool_loop_forwards_the_provider_call_id(monkeypatch):
    from llm_bawt.models.message import Message
    from llm_bawt.tools.loop import ToolLoop

    client_mcp, capability, executed, sent = _interceptor_rig(monkeypatch)
    loop = ToolLoop(user_id="fixture-owner", bot_id="fixture-bot", tool_format="native",
                    bawthub_mcp=client_mcp, turn_capability=capability)
    rounds = iter([
        ("", [{"id": "call_provider_7", "function": {
            "name": "memory_search", "arguments": '{"query": "cats"}'}}]),
        ("done", None),
    ])
    llm = SimpleNamespace(supports_native_tools=lambda: True,
                          query_with_tools=lambda *_a, **_k: next(rounds))
    assert loop.run([Message(role="user", content="hi")], llm) == "done"
    assert executed == [("cats", None, "fixture-bot", "fixture-owner")]
    assert sent[0][MCP_CALL_CONTEXT_KEY]["tool_use_id"] == "call_provider_7"


def test_streamed_react_signs_mcp_calls(monkeypatch):
    from llm_bawt.models.message import Message
    from llm_bawt.tools.streaming import stream_with_tools

    client_mcp, capability, executed, sent = _interceptor_rig(monkeypatch)
    replies = iter(['Action: memory_search\nAction Input: {"query": "fish"}', "All done."])
    out = list(stream_with_tools(
        [Message(role="user", content="hi")], lambda _m, _s=None: iter([next(replies)]),
        user_id="fixture-owner", bot_id="fixture-bot", tool_format="react",
        bawthub_mcp=client_mcp, turn_capability=capability))
    assert executed == [("fish", None, "fixture-bot", "fixture-owner")]
    assert re.fullmatch(r"react_[0-9a-f]{12}_1", sent[0][MCP_CALL_CONTEXT_KEY]["tool_use_id"])
    assert "All done." in "".join(chunk for chunk in out if isinstance(chunk, str))


def test_mcp_only_bot_runs_the_tool_loop_streamed_or_not():
    # requires_memory=false and no HA: BawtHub MCP is the only tool backend,
    # and both the stream worker and non-streaming use this eligibility.
    from llm_bawt.core.base import uses_tool_loop

    def bot(**overrides):
        fields = dict(bot=SimpleNamespace(uses_tools=True), tool_format="native", memory=None,
                      ha_native_client=None, bawthub_mcp=object(), remote_mcp=None)
        return SimpleNamespace(**{**fields, **overrides})

    assert uses_tool_loop(bot(), is_agent_backend=False)
    assert not uses_tool_loop(bot(), is_agent_backend=True)
    assert not uses_tool_loop(bot(tool_format="none"), is_agent_backend=False)
    assert not uses_tool_loop(bot(bot=SimpleNamespace(uses_tools=False)), is_agent_backend=False)
    assert not uses_tool_loop(bot(bawthub_mcp=None), is_agent_backend=False)


@pytest.mark.parametrize("has_mcp", [True, False])
def test_a_streamed_reply_uses_tools_when_mcp_is_the_only_backend(monkeypatch, has_mcp):
    from llm_bawt.models.message import Message
    from llm_bawt.service.reply_stream.chat_reply_stream import chat_reply_stream

    client_mcp, capability, executed, _sent = _interceptor_rig(monkeypatch)
    action = 'Action: memory_search\nAction Input: {"query": "fish"}'
    replies = iter([action, "All done."])
    bot = SimpleNamespace(
        bot=SimpleNamespace(uses_tools=True), tool_format="react", memory=None, ha_native_client=None,
        bawthub_mcp=client_mcp if has_mcp else None, remote_mcp=None, model_lifecycle=None, config=None,
        user_id="fixture-owner", bot_id="fixture-bot", _ha_mode=False, adapter=None,
        _get_generation_kwargs=dict,
        client=SimpleNamespace(supports_native_tools=lambda: False,
                               stream_raw=lambda _messages, stop=None: iter([next(replies)])))
    ctx = SimpleNamespace(
        llm_bawt=bot, cancel_event=threading.Event(), turn_log_id="turn-1", trigger_message_id="m-1",
        mcp_turn_capability=capability,
        progress=SimpleNamespace(tool_calls=[], note_empty_reply=lambda: None))

    text = "".join(c for c in chat_reply_stream(ctx, [Message(role="user", content="hi")]) if isinstance(c, str))
    if has_mcp:
        assert executed == [("fish", None, "fixture-bot", "fixture-owner")]
        assert "All done." in text
    else:  # Nothing to run a tool with: the model's words come through as they are.
        assert executed == []
        assert text == action


def test_native_schema_keeps_structured_mcp_arguments():
    # The real server schemas: optional objects/arrays are anyOf with null,
    # which the lossy ToolParameter path advertised as strings.
    import jsonschema

    import llm_bawt.mcp_server.server  # noqa: F401  registers tools
    from llm_bawt.integrations.bawthub_mcp.client import McpToolDefinition
    from llm_bawt.mcp_server.registry import mcp
    from llm_bawt.tools.formats.native_openai import NativeOpenAIFormatHandler

    served = {t.name: t for t in asyncio.run(mcp.list_tools())
              if t.name in ("bots_send_message", "tasks_update")}
    executor = ToolExecutor(user_id="fixture-owner", bot_id="fixture-bot")
    for name, tool in served.items():
        executor.mcp_loaded[name] = McpToolDefinition(name, tool.description or "", tool.input_schema)
    schemas = {s["function"]["name"]: s["function"]["parameters"]
               for s in NativeOpenAIFormatHandler().get_tools_schema(executor.mcp_tool_definitions())}

    send, update = schemas["bots_send_message"], schemas["tasks_update"]
    jsonschema.validate({"message": "hi", "targets": {"bots": ["a"]}}, send)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"message": "hi", "targets": '{"bots": ["a"]}'}, send)
    links = [{"label": "Chat", "path": "/chat", "steps": ["Open it"]}]
    jsonschema.validate({"task_id": "TASK-1", "check_links": links}, update)
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate({"task_id": "TASK-1", "check_links": "[]"}, update)


def test_inline_tool_help_names_structured_argument_types():
    # ReAct/text bots read tool_search's inline help, not the native schema.
    import llm_bawt.mcp_server.server  # noqa: F401  registers tools
    from llm_bawt.mcp_server.registry import mcp
    from llm_bawt.tools.definitions import ha_tools_to_tool_definitions

    served = [SimpleNamespace(name=t.name, description=t.description, input_schema=t.input_schema)
              for t in asyncio.run(mcp.list_tools()) if t.name in ("bots_send_message", "tasks_update")]
    types = {(tool.name, p.name): p.type for tool in ha_tools_to_tool_definitions(served)
             for p in tool.parameters}
    assert types[("bots_send_message", "targets")] == "object"
    assert types[("tasks_update", "check_links")] == "array[object]"
    assert types[("bots_send_message", "message")] == "string"


def test_plain_words_find_bots_send_message_in_the_shipped_catalog():
    # TASK-2839: a chat bot searched "bawthub messages history tasks profile"
    # and "message bot" and never saw the send tool.
    import llm_bawt.mcp_server.server  # noqa: F401  registers tools
    from llm_bawt.integrations.bawthub_mcp.client import McpToolDefinition, rank_tools
    from llm_bawt.mcp_server.registry import mcp

    catalog = [McpToolDefinition(t.name, t.description or "")
               for t in asyncio.run(mcp.list_tools())]
    for query in ("bawthub messages history tasks profile", "message bot", "can you message the reviewer?", "message bots?",
                  "send a message to another bot", "message other bots"):
        found = [t.name for t in rank_tools(catalog, query, 10)]
        assert "bots_send_message" in found, (query, found)


def test_stop_abandons_a_running_read_but_a_write_runs_to_completion(client):
    """Stop (TASK-3483 gap 13): reads get the turn's Stop, writes never do."""
    import threading
    stop = threading.Event()
    executor = ToolExecutor(user_id="fixture-owner", bot_id="fixture-bot", bawthub_mcp=client,
                            turn_capability="turn-token", cancel_event=stop)
    executor.is_read_only = lambda name: name == "memory_search"
    executor.execute(ToolCall(name="memory_search", arguments={"query": "x"}, raw_text=""))
    executor.execute(ToolCall(name="messages_find", arguments={}, raw_text=""))
    assert client.stops[-2:] == [stop, None]


def test_run_bounded_stop_cancels_the_call_promptly():
    import threading
    from llm_bawt.integrations.ha_mcp.client import CallStopped, run_bounded
    cancelled = threading.Event()

    async def slow():
        try:
            await asyncio.sleep(30)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    stop = threading.Event()
    threading.Timer(0.2, stop.set).start()
    # CallStopped (not the 30 s timeout) proves the stop event ended the call.
    with pytest.raises(CallStopped):
        run_bounded(slow(), 30, stop=stop)
    assert cancelled.wait(10)


def test_stopped_call_reports_a_tool_error(client, monkeypatch):
    from llm_bawt.integrations.ha_mcp.client import CallStopped

    def stopped(coro, _timeout, stop=None):
        coro.close()
        raise CallStopped()
    monkeypatch.setattr(mcp_client, "run_bounded", stopped)
    out = _executor(client).execute(ToolCall(name="memory_search", arguments={"query": "x"}, raw_text=""))
    assert tool_result_is_error(out) and "stopped" in out.lower()


def _calling(client, monkeypatch, error):
    def failed(coro, _timeout, stop=None):
        coro.close()
        raise error
    monkeypatch.setattr(mcp_client, "run_bounded", failed)


def test_a_timed_out_call_says_which_tool_how_long_and_what_to_do(client, monkeypatch):
    from llm_bawt.integrations.ha_mcp.client import CallTimedOut
    client.catalog("turn-token")
    client._allowlist = None
    client._catalog[0].read_only = True
    _calling(client, monkeypatch, CallTimedOut(20))
    with pytest.raises(mcp_client.BawtHubMcpToolError) as picture:
        client.call_tool("turn-token", "generate_image", {"prompt": "x"}, tool_use_id="t")
    assert "generate_image took longer than 240 seconds" in str(picture.value)
    assert "before running it again" in str(picture.value)
    with pytest.raises(mcp_client.BawtHubMcpToolError) as read:
        client.call_tool("turn-token", client._catalog[0].name, {}, tool_use_id="t")
    assert "longer than 20 seconds" in str(read.value) and "safe to try again" in str(read.value)


def test_an_error_without_a_message_is_never_blank(client, monkeypatch):
    _calling(client, monkeypatch, ConnectionResetError())
    with pytest.raises(mcp_client.BawtHubMcpToolError, match="Error calling memory_search: ConnectionResetError"):
        client.call_tool("turn-token", "memory_search", {}, tool_use_id="t")


@pytest.mark.parametrize("with_stop", [False, True])
def test_run_bounded_timeout_has_a_message(with_stop):
    import threading
    from llm_bawt.integrations.ha_mcp.client import run_bounded
    with pytest.raises(TimeoutError, match="no answer within 0.05 seconds"):
        run_bounded(asyncio.sleep(30), 0.05, stop=threading.Event() if with_stop else None)


def test_slow_tools_get_longer_than_their_own_limit():
    from llm_bawt import computer_control
    from llm_bawt.integrations import email_account, youtube
    from llm_bawt.media.clients import grok_media, openai_images
    from llm_bawt.recall.contracts import MAX_SECONDS

    def limit(name, **arguments):
        return mcp_client.call_timeout(name, arguments, 20.0)

    assert limit("generate_image") > max(openai_images.DEFAULT_TIMEOUT, grok_media.DEFAULT_TIMEOUT)
    assert limit("computer_use") > computer_control.CLAIM_SECONDS + computer_control.RESULT_SECONDS
    assert limit("context_recall") > MAX_SECONDS
    assert limit("youtube_upload") > youtube.UPLOAD_TIMEOUT_S
    assert limit("email_send") > email_account.TIMEOUT_S
    assert limit("tasks_board") == 20.0


def test_a_send_that_waits_for_its_reply_gets_the_time_it_asked_for():
    def limit(**arguments):
        return mcp_client.call_timeout("bots_send_message", arguments, 20.0)

    assert limit() == 20.0
    assert limit(timeout_seconds=600) == 20.0
    assert limit(wait_for_reply=True) == 330.0
    assert limit(wait_for_reply=True, timeout_seconds=600) == 630.0
    assert limit(wait_for_reply=True, timeout_seconds="soon") == 330.0
    assert limit(wait_for_reply=True, timeout_seconds=1) == 31.0
