"""Exercise the registered callable, approved dispatch, and signed identity adapters."""
from __future__ import annotations

import asyncio
import uuid
from contextlib import contextmanager

import pytest
from cryptography.fernet import Fernet
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from agent_bridge.mcp_call_context import canonical_invocation_hash
from llm_bawt import task_turn_context as turn_codec
from llm_bawt.bot_access import BotAccessError, BotPolicyResolver, TrustedCaller
from llm_bawt.bot_access.context import current_bot_access
from llm_bawt.mcp_server.approval_interceptor import ApprovedCallerContext
from llm_bawt.mcp_server.bot_access_identity import BotAccessMiddleware, trusted_caller
from llm_bawt.mcp_server.bot_access_manifest import BOT_TARGET_TOOLS, CLASSIFIED_TOOLS
from llm_bawt.mcp_server.catalog import CatalogFastMCP
from llm_bawt.mcp_server.task_association import (
    set_current_task_turn_capability, reset_current_task_turn_capability,
)

ROWS = [{"slug": "public_fixture", "include_in_global_search": True},
        {"slug": "private_fixture", "include_in_global_search": False}]


class Resolver:
    def __init__(self):
        self.calls = 0
        self.rows = [dict(row) for row in ROWS]

    async def resolve(self, caller=None):
        self.calls += 1
        return BotPolicyResolver._compile(self.rows, caller)


@pytest.fixture(autouse=True)
def content_ledger(monkeypatch):
    from llm_bawt.content_provenance import ContentProvenanceStore
    from llm_bawt.service import dependencies

    engine = create_engine(
        "sqlite://", poolclass=StaticPool, connect_args={"check_same_thread": False},
    )
    store = ContentProvenanceStore(engine)
    monkeypatch.setattr(dependencies, "get_content_provenance_store", lambda config: store)
    yield store
    engine.dispose()


@pytest.fixture
def signer(monkeypatch):
    signer = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: signer)
    return signer


def turn(bot="private_fixture", user="user_a"):
    return turn_codec.mint_task_turn_context(
        session_id=str(uuid.uuid4()), turn_id="turn-" + uuid.uuid4().hex,
        trigger_message_id=str(uuid.uuid4()), bot_id=bot, user_id=user,
    )


@contextmanager
def identity(token):
    binding = set_current_task_turn_capability(token)
    try:
        yield
    finally:
        reset_current_task_turn_capability(binding)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", sorted(BOT_TARGET_TOOLS))
async def test_every_bot_target_registered_handler_denies_before_execution(name, signer):
    server = CatalogFastMCP("test", bot_policy_resolver=Resolver())
    calls = []

    async def handler(bot_id: str = "private_fixture") -> str:
        calls.append(bot_id)
        return bot_id

    server.add_tool(handler, name=name)
    with pytest.raises(Exception, match="access_denied"):
        await server._tool_manager.call_tool(name, {}, None)
    assert calls == []
    with identity(turn()):
        await server._tool_manager.call_tool(name, {}, None)
    assert calls == ["private_fixture"]
    assert current_bot_access() is None


@pytest.mark.asyncio
async def test_approved_execution_checks_current_policy_and_context_conflicts(signer):
    resolver = Resolver()
    server = CatalogFastMCP("test", bot_policy_resolver=resolver)
    calls = []

    async def handler(bot_id: str) -> str:
        calls.append(bot_id)
        return bot_id

    server.add_tool(handler, name="messages_get")
    server.mark_tools_registered()
    arguments = {"bot_id": "public_fixture"}
    approved = ApprovedCallerContext(bot_id="private_fixture", user_id="user_a")
    await server.call_approved_tool("messages_get", arguments,
        expected_invocation_hash=canonical_invocation_hash("messages_get", arguments), caller_context=approved)
    resolver.rows[0]["include_in_global_search"] = False
    with pytest.raises(Exception, match="access_denied"):
        await server.call_approved_tool("messages_get", arguments,
            expected_invocation_hash=canonical_invocation_hash("messages_get", arguments), caller_context=approved)
    arguments = {"bot_id": "private_fixture"}
    for credential in ["garbage", turn("public_fixture"), turn(user="user_b")]:
        with identity(credential), pytest.raises(Exception, match="caller_unavailable"):
            await server.call_approved_tool("messages_get", arguments,
                expected_invocation_hash=canonical_invocation_hash("messages_get", arguments), caller_context=approved)
    assert calls == ["public_fixture"]
    assert trusted_caller() is None


@pytest.mark.asyncio
async def test_preflight_denial_precedes_approval_store(signer):
    def store():
        pytest.fail("denied request reached approval store")
    server = CatalogFastMCP("test", bot_policy_resolver=Resolver(), approval_store_provider=store)

    async def handler(bot_id: str):
        pytest.fail("denied request reached handler")

    server.add_tool(handler, name="messages_ignore_recent")
    with pytest.raises(BotAccessError, match="access_denied"):
        await server.call_tool("messages_ignore_recent", {"bot_id": "private_fixture"})


@pytest.mark.asyncio
@pytest.mark.parametrize("values", [[b""], [b"\xff"], [b"first", b"second"]])
async def test_supplied_invalid_transport_identity_never_becomes_anonymous(values):
    async def app(scope, receive, send):
        with pytest.raises(BotAccessError, match="caller_unavailable"):
            trusted_caller()
    scope = {"type": "http", "headers": [(turn_codec.TASK_TURN_CONTEXT_HEADER.lower().encode(), v) for v in values]}
    await BotAccessMiddleware(app)(scope, None, None)
    assert trusted_caller() is None


@pytest.mark.asyncio
async def test_concurrent_principals_and_failure_cleanup(signer):
    server = CatalogFastMCP("test", bot_policy_resolver=Resolver())
    seen = []
    arrived = 0
    barrier = asyncio.Event()

    async def handler(bot_id: str) -> str:
        nonlocal arrived
        arrived += 1
        if arrived == 2:
            barrier.set()
        await barrier.wait()
        seen.append((bot_id, current_bot_access().caller.bot_id))
        if bot_id == "private_fixture":
            raise ValueError("handler failure")
        return bot_id

    server.add_tool(handler, name="messages_get")

    async def invoke(bot):
        with identity(turn(bot)):
            try:
                await server._tool_manager.call_tool("messages_get", {"bot_id": bot}, None)
            except Exception as error:
                assert "handler failure" in str(error)
            assert current_bot_access() is None
    await asyncio.gather(invoke("private_fixture"), invoke("public_fixture"))
    assert sorted(seen) == [("private_fixture", "private_fixture"), ("public_fixture", "public_fixture")]


@pytest.mark.asyncio
async def test_registered_catalog_requires_explicit_classification():
    from llm_bawt.mcp_server.registry import ensure_tools_registered, mcp
    ensure_tools_registered()
    registered = {tool.name for tool in await mcp.list_tools()}
    assert registered <= CLASSIFIED_TOOLS


@pytest.mark.asyncio
async def test_all_session_tools_require_explicit_bot_namespace():
    from llm_bawt.mcp_server.registry import ensure_tools_registered, mcp

    ensure_tools_registered()
    tools = {tool.name: tool for tool in await mcp.list_tools()}
    for name in ("sessions_get", "sessions_close", "sessions_list", "sessions_get_active", "sessions_rotate"):
        assert "bot_id" in tools[name].input_schema["required"], name
        assert "required bot_id" in tools[name].description, name


@pytest.mark.parametrize("kind", ["turn", "approved"])
def test_a_caller_without_a_user_is_refused(kind):
    with pytest.raises(BotAccessError, match="caller_unavailable"):
        TrustedCaller("private_fixture", None, kind).validate()


@pytest.mark.asyncio
@pytest.mark.parametrize("name,arguments", [
    ("profile", {"entity_type": "bot", "entity_id": "private_fixture", "action": "get"}),
    ("sessions_list", {"bot_id": "private_fixture"}),
])
async def test_actual_special_tool_denial_precedes_handler(monkeypatch, name, arguments):
    from llm_bawt.mcp_server.registry import ensure_tools_registered, mcp
    ensure_tools_registered()
    monkeypatch.setattr(mcp.bot_access, "_resolver", Resolver())
    with pytest.raises(Exception, match="access_denied"):
        await mcp._tool_manager.call_tool(name, arguments, None)


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["sessions_get", "sessions_close"])
async def test_session_indirection_denied_before_registered_handler(monkeypatch, signer, name):
    catalog = CatalogFastMCP("session-proof", bot_policy_resolver=Resolver())
    calls = []

    async def handler(bot_id: str, session_id: str):
        calls.append(session_id)

    catalog.add_tool(handler, name=name)
    monkeypatch.setattr(catalog.bot_access, "_session_owner", lambda id: ("private_fixture", "user_a"))
    with pytest.raises(Exception, match="access_denied"):
        await catalog._tool_manager.call_tool(name, {"bot_id": "public_fixture", "session_id": "hidden"}, None)
    with identity(turn(user="user_b")), pytest.raises(Exception, match="access_denied"):
        await catalog._tool_manager.call_tool(name, {"bot_id": "private_fixture", "session_id": "hidden"}, None)
    assert not calls


@pytest.mark.asyncio
async def test_protected_session_defaults_pin_user_and_reject_pointer_override(monkeypatch, signer):
    catalog = CatalogFastMCP("session-user", bot_policy_resolver=Resolver())
    seen = []

    async def handler(bot_id: str, user_id: str | None = None, accept_pointer: bool = False):
        seen.append((bot_id, user_id))

    catalog.add_tool(handler, name="sessions_rotate")
    with identity(turn()):
        await catalog._tool_manager.call_tool("sessions_rotate", {"bot_id": "private_fixture"}, None)
        with pytest.raises(Exception, match="access_denied"):
            await catalog._tool_manager.call_tool("sessions_rotate", {"bot_id": "private_fixture", "user_id": "user_b"}, None)
    assert seen == [("private_fixture", "user_a")]


@pytest.mark.asyncio
async def test_identity_only_turn_profile_is_bound_to_signed_user(signer):
    """TASK-2614: a regular chat turn reads/writes only its own user's profile."""
    catalog = CatalogFastMCP("profile-user", bot_policy_resolver=Resolver())
    seen = []

    async def handler(action: str, entity_type: str = "user", entity_id: str | None = None):
        seen.append((entity_type, entity_id))
        return "ok"

    catalog.add_tool(handler, name="profile")
    chat = turn_codec.mint_task_turn_context(
        session_id=str(uuid.uuid4()), turn_id="turn-" + uuid.uuid4().hex,
        trigger_message_id=str(uuid.uuid4()), bot_id="public_fixture", user_id="user_a",
        identity_only=True,
    )
    call = catalog._tool_manager.call_tool
    with identity(chat):
        await call("profile", {"action": "get"}, None)
        await call("profile", {"action": "get", "entity_id": "user_a"}, None)
        with pytest.raises(Exception, match="access_denied"):
            await call("profile", {"action": "set", "entity_id": "user_b"}, None)
    assert seen == [("user", "user_a"), ("user", "user_a")]
    # A conversation-owning (agent) turn keeps its existing behavior.
    with identity(turn(bot="public_fixture", user="user_a")):
        await call("profile", {"action": "get", "entity_id": "user_b"}, None)
    assert seen[-1] == ("user", "user_b")


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["schedule_wakeup", "working_memory_list", "companion_memory_search",
                                  "bots_send_message", "tasks_board", "messages_get"])
async def test_a_denied_bot_can_use_no_tool_and_others_still_can(name, signer):
    resolver = Resolver()
    resolver.rows += [{"slug": "public-fixture", "include_in_global_search": True}]  # shares a storage name
    resolver.rows[0]["slug"] = "publicfixture"
    server = CatalogFastMCP("test", bot_policy_resolver=resolver)
    calls = []

    async def handler(bot_id: str = "private_fixture") -> str:
        calls.append(bot_id)
        return "ok"

    server.add_tool(handler, name=name)
    for bot in ("public-fixture", "publicfixture"):
        with identity(turn(bot)):
            with pytest.raises(BotAccessError, match="^caller_unavailable$"):
                await server.bot_access.preflight(name, {})
            with pytest.raises(Exception, match="caller_unavailable"):
                await server.call_tool(name, {})
    assert calls == []
    with identity(turn("private_fixture")):
        await server.bot_access.preflight(name, {})
        await server._tool_manager.call_tool(name, {}, None)
    assert calls == ["private_fixture"]
