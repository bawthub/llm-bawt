"""TASK-1778: history belongs to one user, for bots' tools and the app's own client.

Real handlers with trusted synthetic callers, never live history.
"""
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from agent_bridge.mcp_call_context import canonical_invocation_hash
from llm_bawt.mcp_server import server as tools
from llm_bawt.memory import storage as storage_module
from llm_bawt.mcp_server.approval_interceptor import ApprovedCallerContext
from llm_bawt.mcp_server.catalog import CatalogFastMCP
from llm_bawt.memory.client import MemoryClient, _run_async
from llm_bawt.mcp_server.tool_access import Access
from tests.test_bot_access_mcp import Resolver, identity, signer, turn  # noqa: F401
from tests.storage_stub import storage_stub

pytestmark = pytest.mark.usefixtures("signer")


@pytest.fixture
def history_catalog(monkeypatch):
    read = AsyncMock(return_value=[{"id": "synthetic", "role": "assistant", "content": "fixture"}])
    monkeypatch.setattr(tools, "get_storage", lambda: storage_stub(
        get_messages=read, with_dreams=AsyncMock(side_effect=lambda rows, *_, **__: rows)))
    server = CatalogFastMCP("history-owners", bot_policy_resolver=Resolver())
    server.add_tool(tools.get_messages, name="messages_get", access=Access.BOT)
    server.mark_tools_registered()
    return server, read


async def invoke(server, kind, args, user="user_a"):
    if kind == "approved":
        return await server.call_approved_tool("messages_get", args,
            expected_invocation_hash=canonical_invocation_hash("messages_get", args),
            caller_context=ApprovedCallerContext(bot_id="private_fixture", user_id=user))
    with identity(turn(user=user)) if kind == "turn" else nullcontext():
        return await server._tool_manager.call_tool("messages_get", args, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("bot", ["public_fixture", "private_fixture"])
@pytest.mark.parametrize("kind", ["turn", "approved"])
@pytest.mark.parametrize("user", ["user_a", "user_b"])
async def test_reads_default_to_the_trusted_user(history_catalog, bot, kind, user):
    server, read = history_catalog
    await invoke(server, kind, {"bot_id": bot}, user)
    read.assert_awaited_once()
    assert (read.call_args.kwargs["bot_id"], read.call_args.kwargs["user_id"]) == (bot, user)


@pytest.mark.asyncio
@pytest.mark.parametrize("bot", ["public_fixture", "private_fixture"])
@pytest.mark.parametrize("kind", ["turn", "approved"])
@pytest.mark.parametrize("spoof", ["user_b", ""])
async def test_supplied_user_cannot_replace_trusted_owner(history_catalog, bot, kind, spoof):
    server, read = history_catalog
    with pytest.raises(Exception, match="access_denied"):
        await invoke(server, kind, {"bot_id": bot, "user_id": spoof})
    read.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("user", [None, "user_a"])
async def test_public_target_still_requires_identity(history_catalog, user):
    server, read = history_catalog
    with pytest.raises(Exception, match="caller_unavailable"):
        await invoke(server, "anonymous", {"bot_id": "public_fixture", "user_id": user})
    read.assert_not_awaited()


@pytest.mark.asyncio
async def test_untrusted_direct_handler_cannot_bypass_registered_context(history_catalog):
    _, read = history_catalog
    with pytest.raises(Exception, match="caller_unavailable"):
        await tools.get_messages(bot_id="public_fixture", user_id="user_a")
    read.assert_not_awaited()


# ---------- The app's own client ----------


@pytest.fixture
def client_storage(monkeypatch):
    backend = Mock()
    fake = SimpleNamespace(
        get_messages=AsyncMock(return_value=[]), clear_messages=AsyncMock(return_value=1),
        clear_all_messages=AsyncMock(return_value=2), get_backend=Mock(return_value=backend), backend=backend)
    monkeypatch.setattr(storage_module, "get_storage", lambda: fake)
    return fake


@pytest.mark.parametrize("user", ["user_a", "user_b"])
def test_a_bound_client_acts_only_for_its_user(client_storage, user):
    client = MemoryClient(SimpleNamespace(), bot_id="public_fixture", user_id=user)
    client.get_messages()
    assert client.clear_messages() == 1
    assert client_storage.get_messages.call_args.kwargs["user_id"] == user
    client_storage.clear_messages.assert_awaited_once_with(bot_id="public_fixture", user_id=user)
    for method in (client.get_messages, client.clear_messages, client.restore_ignored_messages,
                   lambda **kw: client.ignore_message_by_id("m", **kw),
                   lambda **kw: client.truncate_message_to_heard("m", 1, **kw)):
        with pytest.raises(ValueError, match="client owner"):
            method(user_id="other_user")
    client_storage.clear_all_messages.assert_not_awaited()
    client_storage.get_backend.assert_not_called()


def test_only_a_userless_operator_client_clears_the_whole_bot(client_storage):
    assert MemoryClient(SimpleNamespace(), bot_id="public_fixture").clear_messages() == 2
    client_storage.clear_all_messages.assert_awaited_once_with(bot_id="public_fixture")
    client_storage.clear_messages.assert_not_awaited()


def test_selecting_by_count_or_time_requires_a_user_bound_client(client_storage):
    """TASK-2279: a user-less client must not select a bot's newest messages."""
    client = MemoryClient(SimpleNamespace(), bot_id="public_fixture")
    for call in (lambda: client.forget_recent_messages(3), lambda: client.preview_recent_messages(3),
                 lambda: client.forget_messages_since_minutes(5),
                 lambda: client.preview_messages_since_minutes(5)):
        with pytest.raises(ValueError, match="user-bound"):
            call()
    client_storage.get_backend.assert_not_called()


def test_only_writes_provision_the_bots_tables(client_storage):
    client = MemoryClient(SimpleNamespace(), bot_id="public_fixture", user_id="user_a")
    client.preview_recent_messages(3)
    client_storage.get_backend.assert_called_with("public_fixture", provision_schema=False)
    client_storage.backend.preview_recent_messages.assert_called_once_with(count=3, user_id="user_a")
    client.forget_recent_messages(2, session_id="t1")
    client_storage.get_backend.assert_called_with("public_fixture", provision_schema=True)
    client_storage.backend.forget_owned_messages.assert_called_once_with(
        count=2, user_id="user_a", session_id="t1")


def test_run_async_still_runs_inside_a_running_loop():
    async def value():
        return 7

    async def outer():
        return _run_async(value())

    assert _run_async(value()) == 7
    assert _run_async(outer()) == 7


def test_history_manager_passes_its_owner_to_a_shared_backend(tmp_path):
    from llm_bawt.models.message import Message
    from llm_bawt.memory.history import HistoryManager

    backend = Mock()
    manager = HistoryManager(SimpleNamespace(console=Mock()),
        SimpleNamespace(HISTORY_FILE=str(tmp_path / "history")), db_backend=backend,
        bot_id="public_fixture", user_id="user_a")
    manager.messages = [Message(role="assistant", content="partial", timestamp=1)]
    manager.remove_last_message_if_partial("assistant")
    backend.remove_last_message_if_partial.assert_called_once_with("assistant", user_id="user_a")
    manager.clear_history()
    backend.clear.assert_called_once_with(user_id="user_a")
