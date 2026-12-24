"""Inter-bot sends are attributed to the signed caller, never "unknown" (TASK-1241)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import HTTPException

import llm_bawt.mcp_server.inter_bot_tools as tools
from llm_bawt.mcp_server import approval_interceptor, task_association
from llm_bawt.mcp_server.inter_bot_sender import (
    SenderIdentityError,
    resolve_message_sender,
    resolve_sender_bot_id,
    signed_actor,
    with_identity_note,
)
from llm_bawt.delivery import send
from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_tags import BehaviorTag, TagSnapshot
from llm_bawt.service.routes import inter_bot_deliveries as route
from llm_bawt.task_turn_context import TaskTurnContextError


def _signed(monkeypatch: pytest.MonkeyPatch, bot_id: str | None) -> None:
    def context():
        if bot_id is None:
            raise TaskTurnContextError("no capability")
        return SimpleNamespace(bot_id=bot_id, turn_id="turn-" + "c" * 32,
                               trigger_message_id="m")

    monkeypatch.setattr(task_association, "current_task_turn_context", context)


def _rejected_capability(monkeypatch: pytest.MonkeyPatch) -> None:
    """A capability header arrived but does not open."""
    _signed(monkeypatch, None)
    monkeypatch.setattr(task_association, "current_task_turn_capability", lambda: "not-a-token")


_CATALOG = sorted(str(tag) for tag in BehaviorTag)


class _Policy:
    """Stands in for ``BotPolicyResolver``; counts reads."""

    def __init__(self, tags: dict[str, list[str]] | None = None, *, error: bool = False):
        self.tags, self.error, self.reads = tags or {}, error, 0

    def __call__(self):
        return self

    async def resolve(self):
        self.reads += 1
        if self.error:
            raise BotAccessError("policy_unavailable")
        return SimpleNamespace(tags=TagSnapshot.from_rows([
            {"slug": slug, "include_in_global_search": True, "tags": sorted(tags), "catalog": _CATALOG}
            for slug, tags in sorted(self.tags.items())
        ]))


_OUTSIDE = {"outside": ["external", "inactive"], "al": [], "snark": []}


def _message_sender(claimed, policy) -> str:
    return asyncio.run(resolve_message_sender(claimed, policy))


# ---- resolver --------------------------------------------------------------

@pytest.mark.parametrize("claimed", [None, "", "  ", "unknown", "AL", " al "])
def test_signed_caller_fills_or_confirms_sender(monkeypatch, claimed) -> None:
    _signed(monkeypatch, "al")
    assert resolve_sender_bot_id(claimed) == "al"


def test_signed_caller_wins_over_another_sender(monkeypatch) -> None:
    _signed(monkeypatch, "al")
    assert resolve_sender_bot_id("gavel") == "al"


@pytest.mark.parametrize("claimed", [None, "", "unknown", " Unknown "])
def test_unsigned_caller_must_name_itself(monkeypatch, claimed) -> None:
    _signed(monkeypatch, None)
    with pytest.raises(SenderIdentityError, match="sender_bot_id is required"):
        resolve_sender_bot_id(claimed)


def test_unsigned_caller_with_explicit_sender_is_accepted(monkeypatch) -> None:
    _signed(monkeypatch, None)
    assert resolve_sender_bot_id(" Codex ") == "codex"


def test_approved_replay_uses_original_caller(monkeypatch) -> None:
    _signed(monkeypatch, None)
    approved = approval_interceptor.ApprovedCallerContext(bot_id="byte")
    token = approval_interceptor._approved_caller_context.set(approved)
    try:
        assert resolve_sender_bot_id(None) == "byte"
        assert resolve_sender_bot_id("snark") == "byte"
    finally:
        approval_interceptor._approved_caller_context.reset(token)


# ---- outside-agent default (TASK-1362) --------------------------------------

@pytest.mark.parametrize("claimed", [None, "", "unknown"])
def test_no_header_and_no_sender_defaults_to_the_outside_agent_bot(monkeypatch, claimed) -> None:
    _signed(monkeypatch, None)
    assert _message_sender(claimed, _Policy(_OUTSIDE)) == "outside"


def test_no_outside_agent_bot_is_a_setup_error(monkeypatch) -> None:
    _signed(monkeypatch, None)
    with pytest.raises(SenderIdentityError, match="no outside-agent bot is set up"):
        _message_sender(None, _Policy({"al": [], "snark": ["inactive"]}))


def test_an_external_bot_that_is_still_active_is_not_a_default(monkeypatch) -> None:
    _signed(monkeypatch, None)
    with pytest.raises(SenderIdentityError, match="no outside-agent bot is set up"):
        _message_sender(None, _Policy({"outside": ["external"], "al": []}))


def test_several_outside_agent_bots_must_be_named(monkeypatch) -> None:
    _signed(monkeypatch, None)
    policy = _Policy({"outside-b": ["external", "inactive"], "outside-a": ["external", "inactive"]})
    with pytest.raises(SenderIdentityError, match=r"\(outside-a, outside-b\); pass sender_bot_id"):
        _message_sender(None, policy)
    assert _message_sender("outside-b", policy) == "outside-b"


def test_unreadable_policy_fails_closed_to_naming_yourself(monkeypatch) -> None:
    _signed(monkeypatch, None)
    with pytest.raises(SenderIdentityError, match="sender_bot_id is required"):
        _message_sender(None, _Policy(error=True))


def test_rejected_capability_never_falls_back_to_the_outside_agent(monkeypatch) -> None:
    _rejected_capability(monkeypatch)
    policy = _Policy(_OUTSIDE)
    with pytest.raises(SenderIdentityError, match="sender_bot_id is required"):
        _message_sender(None, policy)
    assert policy.reads == 0


def test_a_blank_header_counts_as_presented(monkeypatch) -> None:
    """A blank header binds no capability; it still never reaches the default."""
    _signed(monkeypatch, None)
    token = task_association._capability_header_present.set(True)
    try:
        policy = _Policy(_OUTSIDE)
        with pytest.raises(SenderIdentityError, match="sender_bot_id is required"):
            _message_sender(None, policy)
        assert policy.reads == 0
    finally:
        task_association._capability_header_present.reset(token)


def test_the_outside_agent_default_is_logged(monkeypatch, caplog) -> None:
    _signed(monkeypatch, None)
    with caplog.at_level("INFO", logger="llm_bawt.mcp_server.inter_bot_sender"):
        assert _message_sender(None, _Policy(_OUTSIDE)) == "outside"
    assert any("bots_send_message" in r.getMessage() and "'outside'" in r.getMessage()
               for r in caplog.records)


def test_rejected_capability_still_accepts_an_explicit_sender(monkeypatch) -> None:
    _rejected_capability(monkeypatch)
    policy = _Policy(_OUTSIDE)
    assert _message_sender(" Codex ", policy) == "codex"
    assert resolve_sender_bot_id("codex") == "codex"
    assert policy.reads == 0


@pytest.mark.parametrize("claimed", [None, "al"])
def test_a_signed_or_named_caller_never_reads_the_policy(monkeypatch, claimed) -> None:
    _signed(monkeypatch, "al" if claimed is None else None)
    policy = _Policy(_OUTSIDE)
    assert _message_sender(claimed, policy) == "al"
    assert policy.reads == 0


def test_signed_caller_naming_the_outside_agent_is_still_itself(monkeypatch) -> None:
    _signed(monkeypatch, "al")
    assert _message_sender("outside", _Policy(_OUTSIDE)) == "al"


def test_sync_resolver_has_no_outside_agent_default(monkeypatch) -> None:
    _signed(monkeypatch, None)
    with pytest.raises(SenderIdentityError, match="sender_bot_id is required"):
        resolve_sender_bot_id(None)


# ---- tools -----------------------------------------------------------------

async def _no_refusal(_target_bot_id: str) -> None:
    """Every fixture target is active; tag refusals are covered in test_bot_tag_discovery."""
    return None


def _capture_enqueue(monkeypatch) -> list[dict[str, Any]]:
    calls: list[dict[str, Any]] = []

    async def enqueue(**kwargs):
        calls.append(kwargs)
        return {"delivery_id": "delivery-1", "status": "QUEUED"}

    monkeypatch.setattr(tools, "_enqueue_durable", enqueue)
    monkeypatch.setattr(tools, "_target_refusal", _no_refusal)
    return calls


def test_send_without_sender_is_stamped_with_signed_bot(monkeypatch) -> None:
    _signed(monkeypatch, "al")
    calls = _capture_enqueue(monkeypatch)
    result = asyncio.run(tools.send_message_to_bot(target_bot_id="snark", message="hi"))
    assert result["dispatched"] is True
    assert calls[0]["sender_bot_id"] == "al"


def test_send_naming_another_sender_goes_out_as_the_caller_with_a_note(monkeypatch) -> None:
    """TASK-4114: the wrong id is corrected, not refused."""
    _signed(monkeypatch, "al")
    calls = _capture_enqueue(monkeypatch)
    send_tool = with_identity_note(tools.send_message_to_bot)
    result = asyncio.run(send_tool(target_bot_id="snark", message="hi", sender_bot_id="gavel"))
    assert result["dispatched"] is True and calls[0]["sender_bot_id"] == "al"
    assert result["identity_note"] == "sender_bot_id is always you (al); recorded under you, not gavel."
    assert "identity_note" not in asyncio.run(send_tool(target_bot_id="snark", message="hi"))


def test_registered_tools_keep_their_schema_and_return_the_note(monkeypatch) -> None:
    """The note is added where tools are registered, so every tool with a caller id has it."""
    from llm_bawt.mcp_server.catalog import CatalogFastMCP
    from llm_bawt.mcp_server.tool_access import Access

    async def steps_update(step_id: str, bot_id: str = "") -> dict:
        return {"ok": True, "actor": signed_actor(bot_id)}

    server = CatalogFastMCP("fixture")
    server.add_tool(steps_update, access=Access.NOT_HISTORY)
    [tool] = asyncio.run(server.list_tools())
    assert set(tool.input_schema["properties"]) == {"step_id", "bot_id"}
    _signed(monkeypatch, "al")
    registered = server._tool_manager.get_tool("steps_update").fn
    assert asyncio.run(registered(step_id="s", bot_id="gavel")) == {
        "ok": True, "actor": "al",
        "identity_note": "bot_id is always you (al); recorded under you, not gavel."}
    assert asyncio.run(registered(step_id="s", bot_id="al")) == {"ok": True, "actor": "al"}


def test_unattributed_send_without_context_is_refused(monkeypatch) -> None:
    _signed(monkeypatch, None)
    calls = _capture_enqueue(monkeypatch)
    monkeypatch.setattr(tools, "_policy_resolver", _Policy({"al": [], "snark": []}))
    result = asyncio.run(tools.send_message_to_bot(target_bot_id="snark", message="hi"))
    assert result["dispatched"] is False and "no outside-agent bot is set up" in result["error"]
    assert calls == []


def test_unattributed_send_is_stamped_with_the_outside_agent_bot(monkeypatch) -> None:
    _signed(monkeypatch, None)
    calls = _capture_enqueue(monkeypatch)
    monkeypatch.setattr(tools, "_policy_resolver", _Policy(_OUTSIDE))
    result = asyncio.run(tools.send_message_to_bot(target_bot_id="snark", message="hi"))
    assert result["dispatched"] is True
    assert calls[0]["sender_bot_id"] == "outside"


def test_send_with_a_rejected_capability_has_no_side_effect(monkeypatch) -> None:
    _rejected_capability(monkeypatch)
    calls = _capture_enqueue(monkeypatch)
    policy = _Policy(_OUTSIDE)
    monkeypatch.setattr(tools, "_policy_resolver", policy)
    result = asyncio.run(tools.send_message_to_bot(target_bot_id="snark", message="hi"))
    assert result["dispatched"] is False and "sender_bot_id is required" in result["error"]
    assert calls == [] and policy.reads == 0


def test_compact_without_sender_uses_signed_bot(monkeypatch) -> None:
    _signed(monkeypatch, "snark")
    monkeypatch.setattr(tools, "agent_context_health", AsyncMock(return_value={
        "capabilities": {"compact": True},
    }))
    enqueue = AsyncMock(return_value={"delivery_id": "delivery-1"})
    monkeypatch.setattr(tools, "_enqueue_durable", enqueue)
    asyncio.run(tools.agent_context_compact("snark", "compact-1"))
    assert enqueue.call_args.kwargs["sender_bot_id"] == "snark"


def test_compact_without_any_identity_is_refused(monkeypatch) -> None:
    """The outside-agent default is bots_send_message only (TASK-1362)."""
    _signed(monkeypatch, None)
    monkeypatch.setattr(tools, "_policy_resolver", _Policy(_OUTSIDE))
    monkeypatch.setattr(tools, "agent_context_health", AsyncMock(return_value={
        "capabilities": {"compact": True},
    }))
    enqueue = AsyncMock()
    monkeypatch.setattr(tools, "_enqueue_durable", enqueue)
    result = asyncio.run(tools.agent_context_compact("snark", "compact-1"))
    assert result["success"] is False
    enqueue.assert_not_called()


# ---- route -----------------------------------------------------------------

@pytest.fixture
def delivery_route(monkeypatch):
    record = SimpleNamespace(id="fixture-delivery")
    store = Mock(engine=True)
    store.enqueue.return_value = (record, False)
    store.get.return_value = record
    store.payload.return_value = {}
    dispatcher = SimpleNamespace(store=store, _emit=AsyncMock(), wake=Mock())
    service = SimpleNamespace(config=SimpleNamespace(DEFAULT_USER="operator"),
                              _inter_bot_dispatcher=dispatcher)
    bot = SimpleNamespace(agent_backend="claude-code", harness="claude-code")
    known = {"al", "snark", "outside"}
    monkeypatch.setattr(route, "get_service", lambda: service)
    monkeypatch.setattr(send, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda slug: bot if slug.strip().lower() in known else None,
    ))
    monkeypatch.setattr(send, "submission_result", lambda *a, **kw: (202, {"success": True}))
    return store


def _create(**kwargs):
    body = route.DeliveryCreate(target_bot_id="snark", message="hello",
                                session_policy="continue", **kwargs)
    return asyncio.run(route.create_delivery(body))


@pytest.mark.parametrize("fields", [
    {},
    {"sender_bot_id": "unknown"},
    {"sender_bot_id": "ghost"},
    {"sender_bot_id": "al", "author_entity_type": "bot", "author_entity_id": "unknown"},
])
def test_route_rejects_bot_author_that_is_not_a_real_bot(delivery_route, fields) -> None:
    with pytest.raises(HTTPException, match="real sender bot") as error:
        _create(**fields)
    assert error.value.status_code == 422
    delivery_route.enqueue.assert_not_called()


def test_route_accepts_real_bot_sender(delivery_route) -> None:
    _create(sender_bot_id="al")
    assert delivery_route.enqueue.call_args.kwargs["sender_bot_id"] == "al"


def test_route_accepts_the_outside_agent_bot_as_sender(delivery_route) -> None:
    """The route needs a real bot; an inactive one still is (TASK-1362)."""
    _create(sender_bot_id="outside")
    assert delivery_route.enqueue.call_args.kwargs["sender_bot_id"] == "outside"


def test_route_keeps_user_authored_workspace_delivery(delivery_route) -> None:
    """BawtHub's repos workspace posts author=operator with sender unknown."""
    _create(sender_bot_id="unknown", author_entity_type="user", author_entity_id="operator")
    kwargs = delivery_route.enqueue.call_args.kwargs
    assert kwargs["sender_bot_id"] == "unknown"
    assert kwargs["author"].entity_type == "user"


@pytest.mark.parametrize("service_sender", ["dns-watchdog", "example-automation"])
def test_service_notice_uses_existing_system_user_and_preserves_sender(delivery_route, service_sender) -> None:
    _create(sender_bot_id=service_sender, author_entity_type="user", author_entity_id="system",
            metadata={"source": service_sender})
    kwargs = delivery_route.enqueue.call_args.kwargs
    assert kwargs["sender_bot_id"] == service_sender
    assert kwargs["author"].entity_type == "user"
    assert kwargs["author"].entity_id == "system"
    assert kwargs["payload"]["user"] == "system"
    assert kwargs["metadata"]["source"] == service_sender


def test_system_notice_lands_in_the_owners_chat_authored_as_system(delivery_route) -> None:
    """TASK-2927: an automated notice shows as System, not as the owner."""
    _create(sender_bot_id="system", author_entity_type="bot", author_entity_id="system",
            user_message_id="00000000-0000-4000-8000-000000002927", prefer_steer=False)
    kwargs = delivery_route.enqueue.call_args.kwargs
    assert kwargs["sender_bot_id"] == "system"
    assert (kwargs["author"].entity_type, kwargs["author"].entity_id) == ("bot", "system")
    assert kwargs["payload"]["user"] == "operator"


@pytest.mark.parametrize("fields", [
    {"sender_bot_id": "al"},
    {"sender_bot_id": "system", "reply_mode": "waited", "prefer_steer": False},
])
def test_system_author_is_only_for_plain_service_notices(delivery_route, fields) -> None:
    with pytest.raises(HTTPException, match="plain service notices") as error:
        _create(author_entity_type="bot", author_entity_id="system", **fields)
    assert error.value.status_code == 422
    delivery_route.enqueue.assert_not_called()


def test_signed_bot_request_cannot_claim_system_author(delivery_route) -> None:
    from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER

    body = route.DeliveryCreate(target_bot_id="snark", message="notice", session_policy="continue",
                                sender_bot_id="system", author_entity_type="bot", author_entity_id="system")
    request = SimpleNamespace(headers={TASK_TURN_CONTEXT_HEADER: "capability"})
    with pytest.raises(HTTPException) as error:
        asyncio.run(route.create_delivery(body, request))
    assert error.value.status_code == 403
    delivery_route.enqueue.assert_not_called()


def test_system_notice_reaches_the_named_owner_and_echoes_it(delivery_route) -> None:
    """TASK-2927 review: the configured owner, not DEFAULT_USER, and the receipt says so."""
    delivery_route.payload.return_value = {"user": "second-user"}
    body = route.DeliveryCreate(target_bot_id="snark", message="notice", session_policy="continue",
                                sender_bot_id="system", author_entity_type="bot", author_entity_id="system",
                                owner_user_id="second-user", prefer_steer=False)
    asyncio.run(route.create_delivery(body))
    assert delivery_route.enqueue.call_args.kwargs["payload"]["user"] == "second-user"


def test_remote_mail_lands_in_the_named_owners_chat(delivery_route) -> None:
    """TASK-2946: an install without DEFAULT_USER routes mail to the connection's owner."""
    delivery_route.payload.return_value = {"user": "second-user"}
    body = route.DeliveryCreate(target_bot_id="snark", message="hi", sender_bot_id="beta@hub",
                                remote_sender="beta@hub", owner_user_id="second-user", prefer_steer=False,
                                user_message_id="00000000-0000-4000-8000-000000002946")
    asyncio.run(route.create_delivery(body))
    assert delivery_route.enqueue.call_args.kwargs["payload"]["user"] == "second-user"


def test_remote_mail_with_an_owner_reaches_a_chat_bot(delivery_route, monkeypatch) -> None:
    """TASK-2946: the owner picks the chat; it doesn't make mail a service dispatch."""
    chat_bot = SimpleNamespace(agent_backend=None, harness="chat", bot_type="chat")
    monkeypatch.setattr(send, "BotManager", lambda config: SimpleNamespace(
        get_bot=lambda slug: chat_bot if slug.strip().lower() == "pal" else None,
    ))
    # An explicit policy skips the context-health read, which needs a database.
    body = route.DeliveryCreate(target_bot_id="pal", message="hi", sender_bot_id="beta@hub",
                                remote_sender="beta@hub", owner_user_id="second-user", prefer_steer=False,
                                session_policy="continue")
    asyncio.run(route.create_delivery(body))
    assert delivery_route.enqueue.call_args.kwargs["payload"]["user"] == "second-user"


def test_owner_user_id_is_refused_for_a_user_author(delivery_route) -> None:
    with pytest.raises(HTTPException, match="only for bot-authored or System") as error:
        _create(sender_bot_id="snark", author_entity_type="user", author_entity_id="first-user",
                owner_user_id="second-user")
    assert error.value.status_code == 422


def test_bot_assigned_handoff_lands_in_the_named_owners_chat(delivery_route) -> None:
    """TASK-3136: one bot hands another a card; it reads as that bot, in the owner's chat."""
    delivery_route.payload.return_value = {"user": "second-user"}
    body = route.DeliveryCreate(
        target_bot_id="snark", message="card", session_policy="continue", sender_bot_id="al",
        author_entity_type="bot", author_entity_id="al", owner_user_id="second-user",
        prefer_steer=False, user_message_id="00000000-0000-4000-8000-000000003136",
    )
    asyncio.run(route.create_delivery(body))
    payload = delivery_route.enqueue.call_args.kwargs["payload"]
    assert payload["user"] == "second-user"


@pytest.mark.parametrize("recipient", [
    {"target_bot_id": "al"},
    {"target_bot_id": " AL "},
    {"targets": ["al"]},
    {"targets": {"bots": ["al"]}},
])
def test_send_to_yourself_is_refused_without_side_effect(monkeypatch, recipient) -> None:
    """TASK-3132: a self-send queues nothing and points at the card instead."""
    _signed(monkeypatch, "al")
    calls = _capture_enqueue(monkeypatch)
    result = asyncio.run(tools.send_message_to_bot(message="hi", **recipient))
    assert result["dispatched"] is False
    assert "can't message yourself" in result["error"]
    assert calls == []


@pytest.mark.parametrize(("fields", "explicit"), [
    ({"session_policy": "continue"}, True),
    # A pinned trigger UUID skips the admission health check, not the stamp.
    ({"user_message_id": "00000000-0000-4000-8000-000000003303", "prefer_steer": False}, False),
    ({"user_message_id": "00000000-0000-4000-8000-000000003304", "prefer_steer": False,
      "metadata": {"_session_policy_explicit": True}}, False),
])
def test_explicit_continue_survives_admission_and_keeps_the_session(
        delivery_route, fields, explicit) -> None:
    """TASK-3303: only a sender's own policy stops an automatic fresh session."""
    from llm_bawt.service.session_lifecycle.auto_new import auto_new_source_allowed

    body = route.DeliveryCreate(target_bot_id="snark", message="hello", sender_bot_id="al", **fields)
    asyncio.run(route.create_delivery(body))
    metadata = delivery_route.enqueue.call_args.kwargs["metadata"]
    assert metadata["_session_policy_explicit"] is explicit
    record = SimpleNamespace(metadata={**metadata, "_request_identity_producer": "bot"})
    service = SimpleNamespace(_inter_bot_dispatcher=SimpleNamespace(
        store=SimpleNamespace(get=lambda _id: record)))
    request = SimpleNamespace(inter_bot_delivery_id="fixture-delivery", inter_bot_session_policy=None)
    assert auto_new_source_allowed(service, request) is (not explicit)
