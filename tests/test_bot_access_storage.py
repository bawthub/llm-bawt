"""Embedded client binds its principal for aggregate search."""
from types import SimpleNamespace
from unittest.mock import AsyncMock

from llm_bawt.bot_access import BotPolicyResolver, TrustedCaller
from llm_bawt.bot_access.context import bind_bot_access, current_bot_access
from llm_bawt.mcp_server.client import MemoryClient

ROWS = [{"slug": "public_fixture", "include_in_global_search": True},
        {"slug": "private_fixture", "include_in_global_search": False}]


def access():
    return BotPolicyResolver._compile(ROWS, TrustedCaller("private_fixture", "user_a", "service"))


def test_embedded_client_binds_principal_inside_async_adapter(monkeypatch):
    from llm_bawt.mcp_server import client_crossbot
    policy = SimpleNamespace(resolve=AsyncMock(return_value=access()))
    monkeypatch.setattr(client_crossbot, "BotPolicyResolver", lambda _engine: policy)
    client = MemoryClient(SimpleNamespace(), bot_id="private_fixture", user_id="user_a")
    seen = []

    async def search(**kwargs):
        seen.append(current_bot_access().caller)
        return []

    client._storage = SimpleNamespace(_require_engine=lambda: object(), search_all_messages=search)
    client._initialized = True
    assert client.search_all_messages("query") == []
    assert seen == [client._service_principal.caller()]
    assert current_bot_access() is None
