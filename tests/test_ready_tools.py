"""TASK-4143: one setting decides which tools a bot has ready."""
from __future__ import annotations

from types import SimpleNamespace

import mcp.types as mcp_types
import pytest

from llm_bawt.integrations.bawthub_mcp.client import McpToolDefinition
from llm_bawt.integrations.mcp_servers import tools as remote_tools
from llm_bawt.integrations.mcp_servers.service import ResolvedServer
from llm_bawt.integrations.mcp_servers.tools import RemoteMcpTools
from llm_bawt.mcp_server import catalog
from llm_bawt.ready_tools import MAX_READY, OWN_KEY, SHARED_KEY, check_write, combine, preload
from llm_bawt.ready_tools.titles import TOOL_TITLES
from llm_bawt.setting_definitions import SETTING_DEFINITIONS

SHIPPED = SETTING_DEFINITIONS[SHARED_KEY].default
CHAT_DEFAULT = ("avatar_animation", "call_action", "call_settings", "call_switch", "companion_memory_search", "companion_remember", "context_recall",
                "web_browse", "working_memory_create", "working_memory_list", "working_memory_update")


def test_every_registered_tool_has_a_plain_name():
    assert set(TOOL_TITLES) == set(_registry().bot_access.kinds)
    assert all(title and summary for title, summary in TOOL_TITLES.values())


def test_a_bot_nobody_edited_gets_the_shipped_default_for_its_kind():
    for shared in (None, {}, {"coder": ["x"]}):  # a value saved before chat bots used this has no "chat"
        assert combine(shared, chat=True).tools == CHAT_DEFAULT
        assert combine(shared).tools == tuple(sorted(SHIPPED["default"]))
    assert combine({"chat": []}, chat=True).tools == ()


@pytest.mark.parametrize("chat", [True, False])
def test_tag_lists_and_picks_add_to_the_default(chat):
    shared = {"default": ["base"], "chat": ["base"], "coder": ["b", "base"], "reviewer": ["a"], "other": ["z"]}
    ready = combine(shared, {"add": ["mine", "a"], "off": ["b", "gone"]}, {"coder", "reviewer"}, chat=chat)
    assert ready.tools == ("a", "base", "mine")
    assert ready.sources == {"a": ("bot", "tag:reviewer"), "b": ("tag:coder",), "base": ("tag:coder", "default"),
                             "mine": ("bot",)}
    assert ready.off == {"b"}  # a switch-off for a tool nothing lists any more says nothing
    assert combine(shared, None, None, chat=chat).tools == ("base",)  # tags couldn't be read


def test_a_local_model_gets_only_its_own_list_and_the_bots_picks():
    shared = {"default": ["base"], "coder": ["b"]}
    assert combine(shared, {"add": ["mine"]}, {"coder"}, local_model=True).tools == ("mine", "web_search")
    assert combine({**shared, "local_model": ["small"]}, None, {"coder"}, local_model=True).tools == ("small",)


def test_a_tag_with_a_reserved_name_never_picks_up_another_kinds_list():
    assert combine({"default": ["base"], "chat": ["x"]}, None, {"chat"}).tools == ("base",)


def test_over_the_limit_picks_stay_first_then_tags_then_the_default():
    shared = {"default": [f"d{i:02d}" for i in range(20)], "coder": [f"c{i:02d}" for i in range(15)]}
    ready = combine(shared, {"add": ["z1", "z2"]}, {"coder"})
    assert len(ready.tools) == MAX_READY and ready.wanted == 37
    assert {"z1", "z2", *shared["coder"]} <= set(ready.tools)
    assert ready.left_out == tuple(f"d{i}" for i in range(13, 20))


def test_unusable_stored_values_never_fail_a_turn():
    assert combine("x", ["x"], {"coder"}, chat=True).tools == CHAT_DEFAULT
    assert combine({"default": ["a", 7, "", "a"]}, {"add": "x", "off": [None]}).tools == ("a",)


def test_only_well_formed_values_can_be_saved():
    assert check_write(SHARED_KEY, SHIPPED) is None and check_write(OWN_KEY, {"add": ["a"], "off": []}) is None
    for value in (["a"], {"default": "a"}, {"default": [1]}, {"default": [" a"]}, {"default": [""]}):
        assert check_write(SHARED_KEY, value)
    assert check_write(OWN_KEY, {"extra": ["a"]})


@pytest.mark.anyio
async def test_a_claude_bots_own_list_reaches_the_catalog(monkeypatch):
    import llm_bawt.runtime_setting_resolution as rsr

    monkeypatch.setattr(rsr, "resolve_global_runtime_setting", lambda _c, _k: {"default": ["tasks_board"], "coder": ["media_queue"]})
    monkeypatch.setattr(rsr, "resolve_bot_runtime_setting",
                        lambda _c, bot, _k: {"add": ["web_search"]} if bot == "fixture-bot" else None)
    monkeypatch.setattr("llm_bawt.bot_tags.facade.BotTags.snapshot", lambda _self: SimpleNamespace(
        available=True, tags={"fixture-bot": frozenset({"coder"})}))
    preload._last_resolved.clear()
    assert await preload.resolve_always_loaded("fixture-bot") == {"tasks_board", "web_search", "media_queue"}
    monkeypatch.setattr(catalog, "_caller_bot", lambda: "fixture-bot")
    ready = {t.name for t in await catalog.CatalogFastMCP.list_tools(_registry())
             if (t.meta or {}).get(preload.ALWAYS_LOAD_META)}
    assert ready == {"tasks_board", "web_search", "media_queue"}
    preload._last_resolved.clear()


def _registry():
    from llm_bawt.mcp_server.server import mcp

    return mcp


def test_a_servers_own_preload_mark_is_not_kept():
    forced = mcp_types.Tool(name="x", input_schema={"type": "object"},
                            _meta={preload.ALWAYS_LOAD_META: True, "other": 1})
    assert preload.mark_ready(forced, False).meta == {"other": 1}
    assert preload.mark_ready(forced, True).meta == {"other": 1, preload.ALWAYS_LOAD_META: True}


class _Mcp:
    def __init__(self, *names):
        self.names = names

    def cached_catalog(self):
        return [McpToolDefinition(n, f"{n} description") for n in self.names]


def _chat_bot(picks, *names, remote=None, tags=()):
    settings = {SHARED_KEY: {"coder": ["web_search"]}, OWN_KEY: picks}
    return SimpleNamespace(
        bot=SimpleNamespace(tags=list(tags)),
        _web_search_on=lambda: False, web_fetch_client=None, model_lifecycle=None,
        ha_native_client=None, bawthub_mcp=_Mcp(*names), remote_mcp=remote,
        _resolve_setting=settings.get)


def test_a_chat_bots_list_decides_its_real_definitions():
    from llm_bawt.core.base import BaseLLMBawt

    offered = ("web_search", "context_recall", "tasks_board", "ui_navigate")

    def names(picks, *tags):
        bot = _chat_bot(picks, *offered, tags=tags)
        tools = [t.name for t in BaseLLMBawt._get_tool_definitions(bot)]
        return tools, bot.advertised_tools["tool_search_lists"]

    # Nobody edited it: the same tools as before, in the same order.
    assert names(None) == (["time", "context_recall", "tool_search"], ["tasks_board", "ui_navigate", "web_search"])
    # Its picks and its tag's list, sorted, without a name nothing offers.
    assert names({"add": ["ui_navigate", "gone"], "off": ["context_recall"]}, "coder") == (
        ["time", "ui_navigate", "web_search", "tool_search"], ["context_recall", "tasks_board"])


@pytest.fixture
def remote(monkeypatch):
    state = SimpleNamespace(down=False, calls=0, exposed=[], granted=True)

    async def fake_list(_server):
        state.calls += 1
        if state.down:
            raise ConnectionError("refused")
        return [mcp_types.Tool(name=n, description=n, input_schema={"type": "object"}) for n in ("b", "a", "c")]

    import asyncio

    monkeypatch.setattr(remote_tools, "run_bounded", lambda coro, _t: asyncio.run(coro))
    monkeypatch.setattr(remote_tools, "_list", fake_list)
    import llm_bawt.task_turn_context as context
    monkeypatch.setattr(context, "open_task_turn_context", lambda capability: capability)
    server = ResolvedServer("docs", "Docs", "https://docs.example.com/mcp", "streamable_http", {})
    servers = SimpleNamespace(resolve_one=lambda _bot, _slug: server if state.granted else None)
    state.tools = RemoteMcpTools(lambda: servers, "fixture-bot")
    return state


def _warm(remote, names):
    remote.tools.warm_ready(names, "turn", remote.exposed.append)
    return [t.name for t in remote.tools.ready(names)]


def test_a_connected_servers_tool_can_be_ready_for_a_chat_bot(remote):
    from llm_bawt.core.base import BaseLLMBawt

    names = ["docs__b", "docs__a", "docs__missing", "tasks_board"]
    assert _warm(remote, names) == ["docs__a", "docs__b"]
    assert remote.exposed == ["turn"]  # its definitions are untrusted
    bot = _chat_bot({"add": names}, "tasks_board", remote=remote.tools)
    assert [t.name for t in BaseLLMBawt._get_tool_definitions(bot)] == [
        "time", "tasks_board", "docs__a", "docs__b", "tool_search"]
    remote.granted = False  # a revoked grant applies on the next turn
    assert _warm(remote, names) == []


def test_ready_remote_tools_are_withheld_when_exposure_cant_be_recorded(remote):
    def refuse(_turn):
        raise RuntimeError("store down")
    remote.tools.warm_ready(["docs__a"], "turn", refuse)
    assert remote.tools.ready(["docs__a"]) == []


def test_a_server_that_is_down_keeps_the_last_list_and_is_not_asked_every_turn(remote, monkeypatch):
    assert _warm(remote, ["docs__a"]) == ["docs__a"]
    monkeypatch.setattr(remote_tools, "CATALOG_TTL_SECONDS", 0.0)
    remote.down = True
    assert _warm(remote, ["docs__a"]) == _warm(remote, ["docs__a"]) == ["docs__a"]
    assert remote.calls == 2


def test_a_bot_with_no_connected_tools_listed_never_asks_a_server(remote):
    assert _warm(remote, ["tasks_board"]) == [] and remote.calls == 0 and remote.exposed == []
