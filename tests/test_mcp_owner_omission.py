"""MCP history mutations bind to the caller even when user_id is omitted (TASK-2279)."""
import pytest
from llm_bawt.mcp_server import server as tools
from llm_bawt.mcp_server.catalog import CatalogFastMCP
from llm_bawt.mcp_server.tool_access import Access
from tests.test_bot_access_mcp import Resolver, identity, signer, turn  # noqa: F401 (signer is a fixture)
from tests.content_admission_fixtures import _content_store  # noqa: F401
from tests.storage_stub import storage_stub

pytestmark = pytest.mark.usefixtures("signer")

@pytest.mark.asyncio
@pytest.mark.parametrize("name,handler,extra", [
    ("messages_ignore_by_id", tools.ignore_message_by_id, {"message_id": "other-users-message"}),
    ("messages_restore_ignored", tools.restore_ignored_messages, {}),
    ("messages_preview_ignored", tools.preview_ignored_messages, {}),
])
@pytest.mark.parametrize("bot", ["public_fixture", "private_fixture"])
async def test_owner_omission(monkeypatch, name, handler, extra, bot, content_store):
    calls = []
    async def record(**kwargs):
        calls.append(kwargs)
        return 1
    storage = storage_stub(ignore_message_by_id=record, restore_ignored_messages=record,
                              preview_ignored_messages=record)
    monkeypatch.setattr(tools, "get_storage", lambda: storage)
    catalog = CatalogFastMCP("owner-omission-probe", bot_policy_resolver=Resolver(),
                            content_store_provider=lambda: content_store)
    catalog.add_tool(handler, name=name, access=Access.BOT)
    with identity(turn(user="user_a")):
        await catalog._tool_manager.call_tool(name, {"bot_id": bot, **extra}, None)
    assert len(calls) == 1
    assert calls[0]["user_id"] == "user_a", "user-bound call reached unscoped storage"


@pytest.mark.asyncio
@pytest.mark.parametrize("name,handler,extra", [
    ("messages_ignore_by_id", tools.ignore_message_by_id, {"message_id": "m"}),
    ("messages_restore_ignored", tools.restore_ignored_messages, {}),
])
async def test_other_user_is_refused(monkeypatch, name, handler, extra):
    calls = []
    async def record(**kwargs):
        calls.append(kwargs)
        return 1
    storage = storage_stub(ignore_message_by_id=record, restore_ignored_messages=record)
    monkeypatch.setattr(tools, "get_storage", lambda: storage)
    catalog = CatalogFastMCP("owner-omission-probe", bot_policy_resolver=Resolver())
    catalog.add_tool(handler, name=name, access=Access.BOT)
    with identity(turn(user="user_a")), pytest.raises(Exception):
        await catalog._tool_manager.call_tool(name, {"bot_id": "public_fixture", "user_id": "user_b", **extra}, None)
    assert calls == []
