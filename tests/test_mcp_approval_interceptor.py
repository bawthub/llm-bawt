from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet

from agent_bridge.approval import (
    ApprovalPolicy,
    MatcherType,
    PolicyAction,
    PolicyBundle,
)
from agent_bridge.mcp_call_context import (
    MCP_CALL_CONTEXT_KEY,
    mint_mcp_call_context,
    mint_mcp_request_context,
)
from llm_bawt import task_turn_context as turn_codec
from llm_bawt.mcp_server import task_association
from llm_bawt.mcp_server.approval_interceptor import ApprovalAwareFastMCP


def _turn_values():
    return {
        "session_id": str(uuid4()),
        "turn_id": "turn-" + "a" * 32,
        "trigger_message_id": str(uuid4()),
        "bot_id": "snark",
        "user_id": "operator",
    }


class FakeStore:
    def __init__(self, policy, order):
        self.policy = policy
        self.order = order
        self.rows = []
        self.requests = self.mcp = self

    def compile_bundle(self):
        policies = [self.policy] if self.policy else []
        return PolicyBundle(version=1, etag="test", policies=policies)

    def record_decision(self, **kwargs):
        self.decision = kwargs

    def get_request(self, request_id):
        return next((row for row, _ in self.rows if row.id == request_id), None)

    def record_mcp_request(self, **kwargs):
        with_created = kwargs.pop("with_created", False)
        self.order.append("persist")
        for existing, _persisted in self.rows:
            if existing.id == kwargs["request_id"]:
                return (existing, False) if with_created else existing
        row = SimpleNamespace(
            id=kwargs["request_id"],
            tool_use_id=kwargs.get("tool_use_id"),
            turn_id=kwargs["turn_id"],
            trigger_message_id=kwargs.get("trigger_message_id"),
            bot_id=kwargs["bot_id"],
            user_id=kwargs["user_id"],
            tool_name=kwargs["tool_name"],
            subject=kwargs["subject"],
            prompt=kwargs["prompt"],
            severity=kwargs["severity"],
            policy_id=kwargs["policy_id"],
            session_key=kwargs.get("session_key"),
            backend=kwargs["backend"],
            continuation_capable=kwargs["continuation_capable"],
            invocation_hash=kwargs["invocation_hash"],
            caller_context_json=kwargs["caller_context_json"],
            tool_arguments_json=json.dumps(kwargs["tool_arguments"]),
            operations_snapshot_json=json.dumps(kwargs["operations_snapshot"]),
        )
        self.rows.append((row, kwargs))
        return (row, True) if with_created else row


def _policy(action: PolicyAction):
    return ApprovalPolicy(
        id="p1",
        tool_name="ops_run",
        matcher_type=MatcherType.ALWAYS,
        action=action,
    )


def _server(store, order, executed, *, approval_required=True):
    from llm_bawt.ops.service import OpsService

    async def publish(_payload):
        order.append("publish")

    ops = object.__new__(OpsService)
    ops.admission_only = False
    ops.approval_store = store
    operation = SimpleNamespace(enabled=True, soft_deleted_at=None,
                                approval_required=approval_required,
                                slug="fixture.restart", title="Restart fixture")
    ops.store = SimpleNamespace(get_operation_by_slug=lambda slug: operation)
    ops.prepare_invocation = lambda operation, args: {
        "operation": {"slug": operation, "version": 1, "risk_level": "medium"},
        "spec": {"action": "restart", "container_name": "fixture"},
        "resolved_args": args, "execution": {"timeout_seconds": 60},
    }
    mcp = ApprovalAwareFastMCP(
        "test",
        approval_store_provider=lambda: store,
        approval_publisher=publish,
        operations_requester=ops.request_invocation,
    )
    mcp._test_ops = ops

    @mcp.tool(name="ops_run")
    async def ops_run(operation: str, args: dict | None = None):
        executed.append((operation, args or {}))
        return {"ran": operation}

    return mcp


def _stamped_args(capability, backend="claude-code"):
    clean = {"operation": "llm-bawt.restart-app", "args": {}}
    stamp = mint_mcp_call_context(
        capability=capability,
        tool_name="ops_run",
        tool_input=clean,
        tool_use_id="toolu_123",
        agent_request_id="req_123",
        session_key="snark:operator",
        backend=backend,
    )
    return {**clean, MCP_CALL_CONTEXT_KEY: stamp}


@pytest.fixture
def capability(monkeypatch):
    from llm_bawt.ops import invocation_attestation

    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(turn_codec, "_get_fernet", lambda: fernet)
    monkeypatch.setattr(invocation_attestation, "control_token", lambda: "synthetic-control-token")
    return turn_codec.mint_task_turn_context(**_turn_values())


def _call(mcp, capability, args):
    binding = task_association.set_current_task_turn_capability(capability)
    try:
        return asyncio.run(mcp.call_tool("ops_run", args))
    finally:
        task_association.reset_current_task_turn_capability(binding)


def _call_codex(mcp, capability, args, *, request_id="rpc-42", envelope=None):
    envelope = envelope or mint_mcp_request_context(
        capability=capability,
        agent_request_id="req_codex",
        session_key="codex:operator",
        backend="codex",
    )
    capability_binding = task_association.set_current_task_turn_capability(capability)
    request_binding = task_association.set_current_mcp_request_context(envelope)
    try:
        return asyncio.run(mcp.call_tool(
            "ops_run", args, SimpleNamespace(request_id=request_id)))
    finally:
        task_association.reset_current_mcp_request_context(request_binding)
        task_association.reset_current_task_turn_capability(capability_binding)


def test_catalog_free_strips_reserved_context_before_binding_and_executes(capability):
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.ALLOW), order)
    result = _call(
        _server(store, order, executed, approval_required=False), capability, _stamped_args(capability)
    )
    assert executed == [("llm-bawt.restart-app", {})]
    assert store.rows == []
    assert len(result.content) == 1
    assert '"ran": "llm-bawt.restart-app"' in result.content[0].text


@pytest.mark.parametrize("action", [PolicyAction.ALLOW, PolicyAction.DENY])
def test_ops_policy_cannot_override_required_catalog_approval(capability, action):
    order, executed = [], []
    store = FakeStore(_policy(action), order)
    result = _call(
        _server(store, order, executed), capability, _stamped_args(capability)
    )
    assert result.structured_content["status"] == "approval_required"
    assert executed == []
    assert len(store.rows) == 1
    assert not hasattr(store, "decision")


def test_require_commits_before_publish_and_returns_pending(capability):
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    result = _call(
        _server(store, order, executed), capability, _stamped_args(capability)
    )
    assert result.structured_content["status"] == "approval_required"
    assert "Do not retry" in result.structured_content["message"]
    assert executed == []
    assert order == ["persist", "publish"]
    row, persisted = store.rows[0]
    assert persisted["tool_arguments"] == {
        "operation": "llm-bawt.restart-app",
        "args": {},
    }
    assert persisted["tool_use_id"] == "toolu_123"
    assert persisted["continuation_capable"] is True
    assert row.bot_id == "snark"


def test_singleton_projects_committed_superseded_cards_before_publishing_new_card(capability, monkeypatch):
    from llm_bawt.approvals import ops_supersede as approval_ops_supersede
    from llm_bawt.service import approval_resolution
    from tests.test_ops_singleton_approvals import snapshot

    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    approved = snapshot()
    approved["execution"]["timeout_seconds"] = 300
    approved["spec"] |= {"github_repository": "fixture/app", "script_path": "scripts/release_build.py"}
    approved["release_source"] = {"expected_sha": "a" * 40, "deploy_authorization": "after_verified_build"}
    mcp._test_ops.prepare_invocation = lambda operation, args: approved
    previous = SimpleNamespace(id="old-card", resolution_message="Superseded by new-card",
                               resolved_by="system:singleton_replaced")
    monkeypatch.setattr(approval_ops_supersede, "superseded_by", lambda _store, _id: [previous])

    async def project(_store, row, **kwargs):
        assert _store is store and row is previous
        assert kwargs["resolved_by"] == previous.resolved_by
        order.append("resolve_old")

    monkeypatch.setattr(approval_resolution, "resolve_mcp_card", project)
    assert _call(mcp, capability, _stamped_args(capability)).structured_content["status"] == "approval_required"
    assert order == ["persist", "resolve_old", "publish"]
    assert executed == []


@pytest.mark.parametrize("clean", [
    {"operation": "llm-bawt.restart-app", "args": {}, "reason": "joined restart"},
    {"operation": "llm-bawt.restart-app", "args": "not-an-object"},
    {"operation": "llm-bawt.restart-app", "idempotency_key": 7},
])
def test_ops_run_schema_violation_files_no_card(capability, clean):
    """TASK-1630: admission would refuse it after approval, so refuse at submit."""
    from llm_bawt.ops.approved_admission import ops_run_arguments_valid

    assert not ops_run_arguments_valid(clean)
    order, executed, prepared = [], [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    mcp._test_ops.prepare_invocation = lambda operation, args: prepared.append(operation) or {}
    stamp = mint_mcp_call_context(
        capability=capability, tool_name="ops_run", tool_input=clean,
        tool_use_id="toolu_bad", agent_request_id="req_bad",
        session_key="snark:operator", backend="claude-code")
    result = _call(mcp, capability, {**clean, MCP_CALL_CONTEXT_KEY: stamp})
    assert result.structured_content["status"] == "args_invalid" and result.structured_content["is_error"] is True
    assert store.rows == [] and order == [] and executed == [] and prepared == []


def test_valid_ops_run_shape_still_files_card(capability):
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    assert _call(mcp, capability, _stamped_args(capability)).structured_content["status"] == "approval_required"
    assert len(store.rows) == 1 and executed == []


def test_regular_chat_ops_run_files_card(capability):
    """TASK-3486: a regular chat turn's stamp (llm-bawt-chat) passes attestation."""
    from llm_bawt.integrations.bawthub_mcp.client import CALL_CONTEXT_BACKEND

    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    result = _call(mcp, capability, _stamped_args(capability, backend=CALL_CONTEXT_BACKEND))
    assert result.structured_content["status"] == "approval_required"
    assert len(store.rows) == 1 and executed == []


@pytest.mark.parametrize("action", ["stop", "start", "restart"])
def test_handoff_only_operation_files_no_card(capability, action):
    """TASK-1707: only a GPU handoff can run it, so an approval would be dead on arrival."""
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    mcp._test_ops.prepare_invocation = lambda operation, args: {
        "spec": {"action": action, "compose_project": "bawthub", "compose_service": "tts"},
        "resolved_args": {}}
    result = _call(mcp, capability, _stamped_args(capability))
    assert result.structured_content["status"] == "gpu_handoff_required" and result.structured_content["is_error"] is True
    assert store.rows == [] and order == [] and executed == []


def test_config_approval_displays_names_mounts_and_enum_values_only(capability):
    from tests.test_ops_config_reconcile import DRIFTED, SECRET, ConfigDocker, snapshot

    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    approved = snapshot(ConfigDocker(compose=DRIFTED))
    approved["operation"] = {"slug": "bawthub.recreate-prod-frontend", "risk_level": "high"}
    mcp._test_ops.prepare_invocation = lambda operation, args: approved
    clean = {"operation": "bawthub.recreate-prod-frontend", "args": {}}
    stamp = mint_mcp_call_context(
        capability=capability, tool_name="ops_run", tool_input=clean,
        tool_use_id="toolu_config", agent_request_id="req_config",
        session_key="snark:operator", backend="claude-code",
    )
    result = _call(mcp, capability, {**clean, MCP_CALL_CONTEXT_KEY: stamp})
    assert result.structured_content["status"] == "approval_required" and not executed
    prompt = store.rows[0][0].prompt
    config = approved["config"]
    for text in (config["container_id"], config["image_ref"], *config["drift"], *config["mounts"],
                 "BAWTHUB_AUTH_SESSIONS=on", config["desired_hash"][:16], "No build or pull"):
        assert text in prompt
    assert SECRET not in prompt


def test_tampered_args_fail_before_policy_or_execution(capability):
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.ALLOW), order)
    args = _stamped_args(capability)
    args["operation"] = "llm-bawt.restart-redis"
    result = _call(_server(store, order, executed), capability, args)
    assert result.structured_content["status"] == "approval_context_invalid"
    assert executed == []
    assert store.rows == []


def test_codex_require_persists_routable_context_once_per_protocol_call(capability):
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    mcp = _server(store, order, executed)
    clean = {"operation": "llm-bawt.restart-app", "args": {}}

    first = _call_codex(mcp, capability, clean).structured_content
    retry = _call_codex(mcp, capability, clean).structured_content

    assert first["approval_request_id"] == retry["approval_request_id"]
    assert order == ["persist", "publish"]
    assert len(store.rows) == 1
    _, persisted = store.rows[0]
    assert persisted["backend"] == "codex"
    assert persisted["bot_id"] == "snark"
    assert persisted["user_id"] == "operator"
    assert persisted["trigger_message_id"]
    assert persisted["session_key"] == "codex:operator"
    assert persisted["tool_use_id"].startswith("mcp-")
    assert persisted["continuation_capable"] is True
    assert executed == []


def test_contextual_call_missing_or_forged_header_executes_nothing(capability):
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.ALLOW), order)
    mcp = _server(store, order, executed)

    result = _call(mcp, capability, {"operation": "llm-bawt.restart-app"})
    assert result.structured_content["status"] == "approval_context_missing"

    forged = mint_mcp_request_context(
        capability="wrong",
        agent_request_id="req_codex",
        session_key="codex:operator",
        backend="codex",
    )
    result = _call_codex(
        mcp,
        capability,
        {"operation": "llm-bawt.restart-app"},
        envelope=forged,
    )
    assert result.structured_content["status"] == "approval_context_invalid"
    assert executed == []
    assert store.rows == []


def test_codex_context_missing_capability_or_invalid_turn_executes_nothing(capability):
    clean = {"operation": "llm-bawt.restart-app"}
    envelope = mint_mcp_request_context(
        capability=capability,
        agent_request_id="req_codex",
        session_key="codex:operator",
        backend="codex",
    )
    order, executed = [], []
    store = FakeStore(_policy(PolicyAction.ALLOW), order)
    mcp = _server(store, order, executed)

    request_binding = task_association.set_current_mcp_request_context(envelope)
    try:
        result = asyncio.run(mcp.call_tool("ops_run", clean))
    finally:
        task_association.reset_current_mcp_request_context(request_binding)
    assert result.structured_content["status"] == "approval_context_missing"

    result = _call_codex(mcp, capability + "forged", clean, envelope=envelope)
    assert result.structured_content["status"] == "approval_context_invalid"
    assert executed == []
    assert store.rows == []


def test_raw_mcp_ops_call_fails_closed_even_with_legacy_allow_policy():
    clean = {"operation": "llm-bawt.restart-app"}
    order, executed = [], []
    allowed = _server(FakeStore(_policy(PolicyAction.ALLOW), order), order, executed)
    result = asyncio.run(allowed.call_tool("ops_run", clean))
    assert result.structured_content["status"] == "approval_context_missing"
    assert executed == []

    order, executed = [], []
    gated_store = FakeStore(_policy(PolicyAction.REQUIRE_APPROVAL), order)
    result = asyncio.run(
        _server(gated_store, order, executed).call_tool("ops_run", clean)
    )
    assert result.structured_content["status"] == "approval_context_missing"
    assert executed == []
    assert gated_store.rows == []


def _email_server(store, order, executed):
    async def publish(_payload):
        order.append("publish")

    mcp = ApprovalAwareFastMCP("test", approval_store_provider=lambda: store, approval_publisher=publish)

    @mcp.tool(name="email_send")
    async def email_send(bot_id: str, to: list[str], body: str, subject: str = "", from_address: str = "",
                         reply_to_uid: str = "", reply_message_id: str | None = None, reply_summary: str = ""):
        executed.append(to)
        return {"sent": True}

    return mcp


def _email_args(capability):
    clean = {"bot_id": "snark", "to": ["friend@example.org"], "body": "Hi", "subject": "Plans"}
    stamp = mint_mcp_call_context(capability=capability, tool_name="email_send", tool_input=clean,
                                  tool_use_id="toolu_mail", agent_request_id="req_mail",
                                  session_key="snark:operator", backend="claude-code")
    return clean, {**clean, MCP_CALL_CONTEXT_KEY: stamp}


@pytest.fixture
def mailbox(monkeypatch):
    from llm_bawt.integrations import email_account

    state = {"address": "agent@example.com"}
    monkeypatch.setattr(email_account, "require_account",
                        lambda config: SimpleNamespace(address=state["address"]))
    return state


def _call_email(mcp, capability, args):
    binding = task_association.set_current_task_turn_capability(capability)
    try:
        return asyncio.run(mcp.call_tool("email_send", args))
    finally:
        task_association.reset_current_task_turn_capability(binding)


def test_email_send_always_files_a_person_card_and_sends_nothing(capability, mailbox):
    order, executed = [], []
    store = FakeStore(None, order)
    mcp = _email_server(store, order, executed)
    clean, stamped = _email_args(capability)
    result = _call_email(mcp, capability, stamped)
    assert result.structured_content["status"] == "approval_required"
    assert executed == []
    assert order == ["persist", "publish"]
    row, persisted = store.rows[0]
    # The stored call is pinned to the mailbox connected when the card was filed.
    assert persisted["tool_arguments"] == {**clean, "from_address": "agent@example.com"}
    assert persisted["severity"] == "high"
    assert persisted["subject"] == "Send email to friend@example.org: Plans"
    for shown in ("friend@example.org", "Hi", "From: agent@example.com", "an AI assistant"):
        assert shown in persisted["prompt"]


def test_email_send_card_shows_the_whole_body_or_refuses(capability, mailbox):
    from llm_bawt.integrations.email_account import MAX_BODY_CHARS

    order, executed = [], []
    store = FakeStore(None, order)
    long_body = "x" * (MAX_BODY_CHARS - 1) + "END"
    clean = {"bot_id": "snark", "to": ["friend@example.org"], "body": long_body[:MAX_BODY_CHARS]}
    stamp = mint_mcp_call_context(capability=capability, tool_name="email_send", tool_input=clean,
                                  tool_use_id="toolu_long", agent_request_id="req_long",
                                  session_key="snark:operator", backend="claude-code")
    _call_email(_email_server(store, order, executed), capability, {**clean, MCP_CALL_CONTEXT_KEY: stamp})
    assert clean["body"] in store.rows[0][1]["prompt"]

    too_long = {**clean, "body": "y" * (MAX_BODY_CHARS + 1)}
    stamp = mint_mcp_call_context(capability=capability, tool_name="email_send", tool_input=too_long,
                                  tool_use_id="toolu_too", agent_request_id="req_too",
                                  session_key="snark:operator", backend="claude-code")
    result = _call_email(_email_server(store, order, executed), capability,
                         {**too_long, MCP_CALL_CONTEXT_KEY: stamp})
    assert result.structured_content["status"] == "refused"
    assert len(store.rows) == 1 and executed == []


def test_email_send_without_caller_context_fails_closed(capability):
    order, executed = [], []
    store = FakeStore(None, order)
    clean, _ = _email_args(capability)
    result = asyncio.run(_email_server(store, order, executed).call_tool("email_send", clean))
    assert result.structured_content["status"] == "approval_context_missing"
    assert executed == [] and store.rows == []


def test_approved_email_send_runs_the_stored_call(capability, mailbox):
    from agent_bridge.mcp_call_context import canonical_invocation_hash

    order, executed = [], []
    mcp = _email_server(FakeStore(None, order), order, executed)
    mcp._tools_registered = True
    clean, _ = _email_args(capability)
    asyncio.run(mcp.call_approved_tool(
        "email_send", clean, expected_invocation_hash=canonical_invocation_hash("email_send", clean)))
    assert executed == [["friend@example.org"]]


def test_email_reply_card_shows_and_binds_the_thread(capability, mailbox, monkeypatch):
    from llm_bawt.integrations import email_account

    monkeypatch.setattr(email_account, "parent_info", lambda account, uid, folder="INBOX": {
        "message_id": "<p@example.org>", "from": "Friend <friend@example.org>",
        "subject": "Plans", "reply_subject": "Re: Plans"})
    order, executed = [], []
    store = FakeStore(None, order)
    clean = {"bot_id": "snark", "to": ["friend@example.org"], "body": "Sure", "reply_to_uid": "7"}
    stamp = mint_mcp_call_context(capability=capability, tool_name="email_send", tool_input=clean,
                                  tool_use_id="toolu_reply", agent_request_id="req_reply",
                                  session_key="snark:operator", backend="claude-code")
    mcp = _email_server(store, order, executed)
    _call_email(mcp, capability, {**clean, MCP_CALL_CONTEXT_KEY: stamp})
    persisted = store.rows[0][1]
    assert persisted["tool_arguments"]["reply_message_id"] == "<p@example.org>"
    assert persisted["tool_arguments"]["subject"] == "Re: Plans"
    assert "Subject: Re: Plans" in persisted["prompt"]
    assert "In reply to: Plans (from Friend <friend@example.org>)" in persisted["prompt"]
