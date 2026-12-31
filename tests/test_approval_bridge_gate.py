"""The claude-code bridge's approval gate (TASK-292).

Drives the bridge's ``ToolApprovals`` and PreToolUse hook against injected
policy bundles and grants, with no Redis or HTTP.
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import subprocess
import time
import types
from hashlib import sha256
from unittest.mock import Mock

import pytest

from agent_bridge.mcp_call_context import (
    MCP_CALL_CONTEXT_KEY, verify_mcp_call_context,
)
from agent_bridge.approval import (
    ApprovalPolicy, MatcherType, PolicyAction, PolicyBundle,
    evaluate as evaluate_policies, grant_key,
)
from agent_bridge.computer_lock import HELD_MESSAGE
from agent_bridge.events import AgentEventKind
from claude_code_bridge import playwright_preflight as preflight
from claude_code_bridge.bridge import ClaudeCodeBridge
from claude_code_bridge.tool_approvals import hook_denies
from llm_bawt.approvals import request_store as approval_request_store
from llm_bawt.service.approval_continuations import _continuation_identity


def _new_bridge(app_api_url=""):
    b = ClaudeCodeBridge(Mock(), backend_name="claude-code", app_api_url=app_api_url)
    b.approvals.ttl = 60
    return b


def _publish_with(b, publish):
    """Send the bridge's events, and its approvals' events, to ``publish``."""
    b._publish_event = b.approvals._publish_event = publish


def _bridge():
    b = _new_bridge()
    pols = [
        ApprovalPolicy(id="allow1", order=10, tool_name="Bash",
                       matcher_type=MatcherType.PREFIX, pattern="rm -rf /tmp/safe",
                       action=PolicyAction.ALLOW),
        ApprovalPolicy(id="req1", order=100, tool_name="Bash",
                       matcher_type=MatcherType.PREFIX, pattern="rm -rf",
                       action=PolicyAction.REQUIRE_APPROVAL),
        ApprovalPolicy(id="deny1", order=5, tool_name="Bash",
                       matcher_type=MatcherType.CONTAINS, pattern="/dev/sda",
                       action=PolicyAction.DENY),
    ]
    b.approvals.bundle = PolicyBundle(version=1, etag="x", policies=pols)
    b.approvals.fetched_at = time.monotonic()  # fresh → no HTTP
    return b


def test_decide_allow_require_deny_default():
    b = _bridge()
    assert b.approvals.decide("Bash", {"command": "rm -rf /tmp/safe/x"}).is_allowed
    assert b.approvals.decide("Bash", {"command": "rm -rf /home/x"}).requires_approval
    assert b.approvals.decide("Bash", {"command": "dd of=/dev/sda"}).is_denied
    assert b.approvals.decide("Bash", {"command": "ls"}).is_allowed


def _continuation(approval_id="tuid-1"):
    return "req_delivery_approval_approval-cont-" + sha256(approval_id.encode()).hexdigest()[:32]


def _grant(b, gk, approval_id="tuid-1", session="s", origin="origin"):
    b.approvals.remember(gk, session, approval_id, origin)
    assert b.approvals.grant(gk, 600, session_key=session, request_id=approval_id)


def test_grant_one_shot_and_expiry():
    b = _bridge()
    gk = b.approvals.decide("Bash", {"command": "rm -rf /home/x"}).grant_key
    assert not b.approvals.consume(gk)
    _grant(b, gk)
    assert b.approvals.consume(gk, session_key="s", request_id=_continuation())
    assert not b.approvals.consume(gk, session_key="s", request_id=_continuation())
    _grant(b, "k2", approval_id="tuid-2")
    b.approvals._requests[("s", "tuid-2")].grant_expires_at = time.monotonic() - 1
    assert not b.approvals.consume("k2", session_key="s", request_id=_continuation("tuid-2"))
    # An expired activation cannot be refreshed by delayed delivery.
    assert not b.approvals.grant("k2", 600, session_key="s", request_id="tuid-2")


def _hook_decision(out: dict) -> str | None:
    """Extract permissionDecision from a PreToolUse hook output dict."""
    return (out or {}).get("hookSpecificOutput", {}).get("permissionDecision")


def test_hook_gate_allow_deny_require_emits_event():
    b = _bridge()
    captured: list[dict] = []
    _publish_with(b, lambda *a, **k: captured.append(k))
    seq = [0]

    async def gate(cmd):
        return await b.approvals.evaluate(
            "Bash", {"command": cmd}, "tuid-1", "req", "sess", seq
        )

    # ALLOW → empty dict (no decision; tool proceeds)
    assert asyncio.run(gate("ls")) == {}
    # DENY → permissionDecision="deny"
    assert _hook_decision(asyncio.run(gate("dd of=/dev/sda"))) == "deny"
    # REQUIRE_APPROVAL with no grant → "deny" + APPROVAL_REQUIRED event
    assert _hook_decision(asyncio.run(gate("rm -rf /home/x"))) == "deny"
    assert captured[-1]["kind"].value == "approval_required"
    assert captured[-1]["tool_use_id"] == "tuid-1"
    assert captured[-1]["extra_raw"]["grant_key"]


def test_hook_gate_granted_reissue_allows(caplog):
    caplog.set_level("INFO")
    b = _bridge()
    _publish_with(b, lambda *a, **k: None)
    gk = b.approvals.decide("Bash", {"command": "rm -rf /home/x"}).grant_key
    _grant(b, gk)

    async def gate():
        return await b.approvals.evaluate(
            "Bash", {"command": "rm -rf /home/x"}, "tuid-1", _continuation(), "s", [0]
        )

    # consumed grant → allow (empty dict, no decision)
    assert asyncio.run(gate()) == {}
    # Logged without the command: the turn may be private (TASK-4030).
    assert "ALLOWED by prior approval grant: Bash" in caplog.text
    assert "/home/x" not in caplog.text


def test_hook_gate_fail_closed_denies_when_unreachable():
    b = _bridge()
    b.approvals.fail_closed = True
    b.approvals.fetch_ok = False

    async def gate():
        return await b.approvals.evaluate("Bash", {"command": "ls"}, "t", "r", "s", [0])

    assert _hook_decision(asyncio.run(gate())) == "deny"


def test_hook_gate_no_tool_use_id_still_denies_on_require():
    b = _bridge()
    _publish_with(b, lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not publish")))

    async def gate():
        # empty tool_use_id → can't persist a request row, but must still block
        return await b.approvals.evaluate("Bash", {"command": "rm -rf /home/x"}, "", "r", "s", [0])

    assert _hook_decision(asyncio.run(gate())) == "deny"


def test_pre_tool_use_hook_passes_through_ask_user_question():
    b = _bridge()
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])

    async def run(name):
        return await hook({"tool_name": name, "tool_input": {}, "tool_use_id": "x"}, "x", {})

    # AskUserQuestion (bare + MCP-namespaced) must NOT be gated — handed back to SDK
    assert asyncio.run(run("AskUserQuestion")) == {}
    assert asyncio.run(run("mcp__foo__AskUserQuestion")) == {}


def test_pre_tool_use_hook_gates_dangerous_bash():
    b = _bridge()
    _publish_with(b, lambda *a, **k: None)
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])

    async def run(cmd):
        return await hook(
            {"tool_name": "Bash", "tool_input": {"command": cmd}, "tool_use_id": "x"},
            "x", {},
        )

    assert asyncio.run(run("ls")) == {}                                  # allow
    assert _hook_decision(asyncio.run(run("dd of=/dev/sda"))) == "deny"  # deny
    assert _hook_decision(asyncio.run(run("rm -rf /home/x"))) == "deny"  # require→deny


def test_a_locked_turn_is_refused_a_computer_tool_before_any_approval():
    b = _bridge()
    _publish_with(b, lambda *a, **k: (_ for _ in ()).throw(AssertionError("should not ask")))
    call = {"tool_name": "mcp__bawthub__ops_run", "tool_input": {}, "tool_use_id": "x"}

    def decide(locked):
        hook = b._make_pre_tool_use_hook(
            request_id="r", session_key="s", seq_holder=[0], computer_locked=locked)
        return asyncio.run(hook(call, "x", {}))

    assert decide(False) == {}
    refused = decide(True)
    assert _hook_decision(refused) == "deny" and HELD_MESSAGE in str(refused)


def test_command_gates_run_in_the_hook_before_the_approval_gate(monkeypatch, tmp_path, caplog):
    from claude_code_bridge import skill_hooks

    monkeypatch.setattr(skill_hooks, "MARKER_DIR", tmp_path)
    monkeypatch.delenv(skill_hooks.INJECTED_SKILLS_ENV, raising=False)  # set when a bot runs this
    b = _bridge()
    _publish_with(b, lambda *a, **k: None)

    def run(command, cli_env):
        hook = b._make_pre_tool_use_hook(
            request_id="r", session_key="s", seq_holder=[0], cli_env=cli_env)
        return asyncio.run(hook({"tool_name": "Bash", "session_id": "s1", "cwd": str(tmp_path),
                                 "tool_input": {"command": command}, "tool_use_id": "x"}, "x", {}))

    skilled = {skill_hooks.INJECTED_SKILLS_ENV: "git-commits"}
    workspace = {"BAWT_AGENT_BRIDGE": "1", "BRIDGE_WORKSPACE_ROOT": str(tmp_path)}
    (tmp_path / "llm-bawt").mkdir()
    (tmp_path / "llm-bawt" / "pyproject.toml").write_text('[project]\nname = "llm-bawt"\n')
    evaluated = []

    async def evaluate(*args, **kwargs):
        evaluated.append(args)
        return {}

    b.approvals.evaluate = evaluate  # type: ignore[method-assign]
    assert _hook_decision(run("git push", {})) == "deny"
    assert _hook_decision(run("cd llm-bawt && uv sync", workspace)) == "deny"
    assert not evaluated
    assert run("git push", skilled) == {}

    def broken(data, env):
        raise RuntimeError("boom")

    monkeypatch.setattr(skill_hooks, "git_gate", broken)
    assert run("git push", {}) == {}
    assert "boom" in caplog.text


def test_pre_tool_use_hook_skips_policy_for_non_shell_tools():
    """TASK-2418: only shell tools meet regex rules; others are not evaluated."""
    b = _bridge()
    published = []
    _publish_with(b, lambda *a, **k: published.append(k.get("kind")))
    b.approvals.bundle = PolicyBundle(version=1, etag="x", policies=[
        ApprovalPolicy(id="d", tool_name="Write", action=PolicyAction.DENY)])
    b.approvals.decide = None  # type: ignore[assignment]  # must not be reached
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])
    result = asyncio.run(hook(
        {"tool_name": "Write", "tool_input": {"file_path": "/tmp/x", "content": "y"}, "tool_use_id": "w"},
        "w", {},
    ))
    assert result == {}
    assert AgentEventKind.APPROVAL_DECISION not in published


class _FakeNodeParser:
    """Stand-in for the ``node`` parse subprocess: a verdict with no spawn.

    This test proves the hook makes a parser denial model-visible and executes
    nothing; whether V8 agrees about a given source is checked against a real
    ``node`` in tests/test_playwright_preflight.py. A real spawn here timed out
    on the hosted CI runner, failed open and returned ``{}`` (TASK-1312).
    """

    def __init__(self):
        self.returncode = None

    async def communicate(self, source=None):
        if b"stray_text" in source:
            self.returncode = 1
            return b"", b"Unexpected identifier 'stray_text'\nplaywright-function:2"
        self.returncode = 0
        return b"", b""


def test_pre_tool_use_playwright_syntax_error_is_model_visible_and_does_not_execute(monkeypatch):
    parsed = []

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *args, **kwargs):
            return types.SimpleNamespace(
                raise_for_status=lambda: None, json=lambda: {"registered": True},
            )

    async def spawn(*_args, **_kwargs):
        parsed.append(_FakeNodeParser())
        return parsed[-1]

    monkeypatch.setattr(preflight.asyncio, "create_subprocess_exec", spawn)
    monkeypatch.setattr("httpx.AsyncClient", Client)
    b = _bridge()
    b._app_api_url = "http://fixture"
    published = []
    _publish_with(b, lambda *a, **k: published.append(k))
    hook = b._make_pre_tool_use_hook(
        request_id="r", session_key="s", seq_holder=[0], task_turn_capability="fixture",
    )

    async def run(name, args):
        return await hook({"tool_name": name, "tool_input": args, "tool_use_id": "x"}, "x", {})

    tool = "mcp__playwright__browser_evaluate"
    denied = asyncio.run(run(tool, {"function": "() => { return 1; } [sic]"}))
    assert _hook_decision(denied) == "deny"
    reason = denied["hookSpecificOutput"]["permissionDecisionReason"]
    assert "`function`" in reason and "not executed" in reason and "NEW tool call" in reason
    assert not any(e["kind"] == AgentEventKind.TOOL_EXECUTING for e in published)
    assert parsed == []  # the known marker is denied before any parser runs
    syntax = asyncio.run(run(tool, {"function": "() => { return 1; } stray_text"}))
    assert _hook_decision(syntax) == "deny"
    assert "`function` at line 1: Unexpected identifier 'stray_text'" in (
        syntax["hookSpecificOutput"]["permissionDecisionReason"])
    assert len(parsed) == 1 and parsed[0].returncode == 1
    assert asyncio.run(run(tool, {"function": "() => { return 1; }"})) == {}
    assert any(e["kind"] == AgentEventKind.TOOL_EXECUTING for e in published)
    assert len(parsed) == 2 and parsed[1].returncode == 0
    # TASK-2418: a non-shell tool is never policy-evaluated, even with a rule.
    b.approvals.bundle.policies.insert(0, ApprovalPolicy(
        id="deny-browser", order=0, tool_name=tool,
        matcher_type=MatcherType.ALWAYS, action=PolicyAction.DENY,
    ))
    assert asyncio.run(run(tool, {"function": "() => 1"})) == {}
    assert len(parsed) == 3
    # The invalid-identity denial only applies to evaluated (shell) tools now.
    assert asyncio.run(run(tool, {"function": "() => 1\ud800"})) == {}


def test_pre_tool_use_hook_stamps_bawthub_mcp_without_bridge_gating():
    b = _bridge()
    capability = "opaque-turn-capability"
    hook = b._make_pre_tool_use_hook(
        request_id="req-1",
        session_key="snark:operator",
        seq_holder=[0],
        task_turn_capability=capability,
    )
    clean = {"operation": "llm-bawt.restart-app", "args": {}}

    async def run():
        return await hook(
            {
                "tool_name": "mcp__bawthub__ops_run",
                "tool_input": clean,
                "tool_use_id": "toolu-1",
            },
            "toolu-1",
            {},
        )

    output = asyncio.run(run())
    specific = output["hookSpecificOutput"]
    assert "permissionDecision" not in specific
    updated = specific["updatedInput"]
    assert updated["operation"] == "llm-bawt.restart-app"
    stamp = updated[MCP_CALL_CONTEXT_KEY]
    verified = verify_mcp_call_context(
        capability=capability,
        tool_name="ops_run",
        tool_input=clean,
        raw_context=stamp,
    )
    assert verified.tool_use_id == "toolu-1"
    assert verified.agent_request_id == "req-1"
    assert verified.session_key == "snark:operator"


def test_pre_tool_use_hook_fails_open_on_unexpected_error():
    b = _bridge()

    def boom(*a, **k):
        raise RuntimeError("bundle blew up")

    b.approvals.get_bundle = boom  # type: ignore[assignment]
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])

    async def run():
        return await hook(
            {"tool_name": "Bash", "tool_input": {"command": "ls"}, "tool_use_id": "x"},
            "x", {},
        )

    # default posture: gate error must NOT wedge tools
    assert asyncio.run(run()) == {}
    # fail-closed posture: gate error blocks instead
    b.approvals.fail_closed = True
    assert _hook_decision(asyncio.run(run())) == "deny"


def test_grants_require_pending_session_and_approval_id():
    b = _bridge()
    gk = b.approvals.decide("Bash", {"command": "rm -rf /home/x"}).grant_key
    assert not b.approvals.grant(gk, 600)
    assert not b.approvals.grant(gk, 600, session_key="s", request_id="unknown")
    b.approvals.remember(gk, "s", "a", "origin")
    for key, session, approval in (("wrong", "s", "a"), (gk, "other", "a"), (gk, "s", "b")):
        assert not b.approvals.grant(key, 600, session_key=session, request_id=approval)
    assert b.approvals.grant(gk, 600, session_key="s", request_id="a")
    for session, request in (("other", _continuation("a")), ("s", "origin"),
                             ("s", "unrelated-later-turn"), ("s", _continuation("b"))):
        assert not b.approvals.consume(gk, session_key=session, request_id=request)
    assert b.approvals.consume(gk, session_key="s", request_id=_continuation("a"))


def test_duplicate_deliveries_never_extend_or_resurrect_grants():
    b = _bridge()
    _grant(b, "g")
    record = b.approvals._requests[("s", "tuid-1")]
    expiry = record.grant_expires_at
    assert not b.approvals.grant("g", 9999, session_key="s", request_id="tuid-1")
    assert record.grant_expires_at == expiry
    assert b.approvals.consume("g", session_key="s", request_id=_continuation())
    b.approvals.remember("g", "s", "tuid-1", "different-origin")
    assert record.origin_request_id == "origin"
    assert not b.approvals.grant("g", 600, session_key="s", request_id="tuid-1")
    assert not b.approvals.consume("g", session_key="s", request_id=_continuation())
    # A second explicitly approved request for the identical call is independent.
    _grant(b, "g", approval_id="second")
    assert not b.approvals.consume("g", session_key="s", request_id=_continuation())
    assert b.approvals.consume("g", session_key="s", request_id=_continuation("second"))


def test_a_repeated_call_id_opens_a_new_request_after_a_decision():
    """TASK-4648: some hosts send the same id for the same command."""
    b = _bridge()
    events = []
    _publish_with(b, lambda *a, **kw: events.append(kw))

    def gate(request):
        out = asyncio.run(b.approvals.evaluate(
            "Bash", {"command": "rm -rf /home/x"}, "tuid-1", request, "s", [0]))
        return hook_denies(out), json.dumps(out)

    def asked():
        return [e["tool_use_id"] for e in events if e["kind"] is AgentEventKind.APPROVAL_REQUIRED]

    assert gate("origin")[0] and gate("origin")[0]
    assert asked() == ["tuid-1", "tuid-1"]  # still undecided: one request
    gk = b.approvals.decide("Bash", {"command": "rm -rf /home/x"}).grant_key
    assert b.approvals.grant(gk, 600, session_key="s", request_id="tuid-1")
    assert not gate(_continuation())[0]  # the approved run, once

    denied, reply = gate(_continuation())
    second = asked()[-1]
    assert denied and second != "tuid-1" and second in reply
    assert not b.approvals.grant(gk, 600, session_key="s", request_id="tuid-1")
    assert b.approvals.grant(gk, 600, session_key="s", request_id=second)
    assert not gate(_continuation(second))[0]
    assert gate(_continuation(second))[0]


def test_invalid_ttl_and_expired_pending_authority_fail_closed():
    b = _bridge()
    b.approvals.remember("g", "s", "a", "origin")
    for ttl in (0, -1, float("nan"), float("inf"), -float("inf")):
        assert not b.approvals.grant("g", ttl, session_key="s", request_id="a")
    b.approvals._requests[("s", "a")].expires_at = time.monotonic() - 1
    assert not b.approvals.grant("g", 600, session_key="s", request_id="a")
    assert ("s", "a") not in b.approvals._requests


def test_live_hook_exact_reissue_and_hard_deny_wins():
    b = _bridge()
    b.approvals.bundle = PolicyBundle(version=1, etag="all", policies=[
        ApprovalPolicy(id="all", tool_name="Bash", matcher_type=MatcherType.ALWAYS),
    ])
    events = []
    _publish_with(b, lambda *a, **kw: events.append(kw))
    original = {"command": "rm -rf /home/x", "timeout": 100}

    def gate(arguments, request="origin", session="s", cwd="/repo"):
        hook = b._make_pre_tool_use_hook(request_id=request, session_key=session, seq_holder=[0])
        result = asyncio.run(hook({"tool_name": "Bash", "tool_input": arguments, "cwd": cwd}, "tuid-1", {}))
        return _hook_decision(result) != "deny"

    assert not gate(original)
    gk = events[-1]["extra_raw"]["grant_key"]
    assert b.approvals.grant(gk, 600, session_key="s", request_id="tuid-1")
    assert not gate(original, request="unrelated")
    assert not gate(original, request=_continuation(), session="other")
    # A cwd-only difference is relocated into the approved cwd (TASK-2553);
    # see test_reissue_from_base_cwd_runs_once_in_the_approved_cwd.
    assert not gate({**original, "timeout": 101}, request=_continuation())
    assert not gate({**original, "command": "rm  -rf /home/x"}, request=_continuation())
    b.approvals.bundle.policies.insert(0, ApprovalPolicy(id="hard", order=0, tool_name="Bash",
        matcher_type=MatcherType.ALWAYS, action=PolicyAction.DENY))
    assert not gate(original, request=_continuation())
    assert b.approvals._requests[("s", "tuid-1")].state == "granted"
    b.approvals.bundle.policies.pop(0)
    assert gate(original, request=_continuation())
    # TASK-1095: the hook path then stamps the real execution start.
    tail = [AgentEventKind.TOOL_PREAPPROVED, AgentEventKind.TOOL_EXECUTING]
    assert [e["kind"] for e in events[-len(tail):]] == tail
    assert not gate(original, request=_continuation())


def test_legacy_stored_key_cannot_authorize_exact_pending_invocation():
    b = _bridge()
    original = {"command": "rm -rf /home/x"}
    decision = b.approvals.decide("Bash", original)
    legacy = grant_key("claude-code", "Bash", decision.subject)
    b.approvals.remember(decision.grant_key, "s", "a", "origin")
    assert not b.approvals.grant(legacy, 600, session_key="s", request_id="a")
    assert not b.approvals.consume(decision.grant_key, session_key="s", request_id=_continuation("a"))


def test_invalid_invocation_identity_denies_even_in_fail_open_mode():
    b = _bridge()
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])
    circular = {}
    circular["self"] = circular
    for arguments in (None, [], circular, {"command": "ls", "bad": object()},
                      {"command": "ls", "bad": float("nan")},
                      {"command": "ls", "bad": {1: "value"}},
                      {"command": "ls", "bad": (1, 2)}):
        result = asyncio.run(hook({"tool_name": "Bash", "tool_input": arguments}, "t", {}))
        assert _hook_decision(result) == "deny"
    for cwd in (None, "", 123, []):
        result = asyncio.run(hook({"tool_name": "Bash", "tool_input": {"command": "ls"}, "cwd": cwd}, "t", {}))
        assert _hook_decision(result) == "deny"


def test_backend_record_request_preserves_key_and_grant_roundtrip(monkeypatch):
    # The real store method, isolated at its SQL session boundary.
    rows = {}

    class Session:
        def __init__(self, engine):
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def get(self, model, key):
            return rows.get(key)

        def add(self, row):
            rows[row.id] = row

        def flush(self):
            pass

        def connection(self):
            return self

        def commit(self):
            pass

        def refresh(self, row):
            pass

    monkeypatch.setattr(approval_request_store, "Session", Session)
    monkeypatch.setattr(approval_request_store, "append_approval_transition", lambda *_args: None)
    b = _bridge()
    original = {"command": "rm -rf /home/x", "timeout": 100}
    decision = b.approvals.decide("Bash", original, cwd="/repo")
    legacy = evaluate_policies(b.approvals.bundle.policies, "claude-code", "Bash", original)
    assert legacy.grant_key == grant_key("claude-code", "Bash", legacy.subject)
    for request_id, key in (("exact", decision.grant_key), ("legacy", legacy.grant_key)):
        row = approval_request_store.ApprovalRequests.record_request(types.SimpleNamespace(engine=object(), events=None),
            request_id=request_id, bot_id="b", user_id="u", turn_id="origin", backend="claude-code",
            tool_name="Bash", tool_arguments=original, subject=decision.subject, grant_key=key,
            policy_id="req1", severity="high", prompt="Approve?", session_key="s")
        assert row.grant_key == key
        assert json.loads(row.tool_arguments_json) == original
        b.approvals.remember(decision.grant_key, "s", request_id, "origin")
        accepted = b.approvals.grant(row.grant_key, 600, session_key=row.session_key, request_id=row.id)
        assert accepted == (request_id == "exact")
    assert b.approvals.consume(decision.grant_key, session_key="s", request_id=_continuation("exact"))


def test_grant_transport_ack_and_backend_continuation_identity():
    b = _bridge()
    b.approvals.remember("g", "s", "a", "origin")
    acks = []

    class Redis:
        async def xack(self, *args):
            acks.append(args)

    fields = {"grant_key": "g", "session_key": "s", "request_id": "a", "ttl_seconds": "600"}
    for message in (fields, fields, {**fields, "ttl_seconds": "garbage"}):
        asyncio.run(b._handle_approval_grant(message, "msg", Redis()))
    assert len(acks) == 3
    # A resent harness decision (TASK-3826) still carries the grant's request ID.
    row = types.SimpleNamespace(id="a", request_kind="harness",
                                continuation_id=approval_request_store._continuation_id("resent"))
    identity = _continuation_identity(row)["inter_bot_bridge_request_id"]
    assert b.approvals.consume("g", session_key="s", request_id=identity)
    asyncio.run(b._handle_approval_grant(fields, "duplicate", Redis()))
    assert not b.approvals.consume("g", session_key="s", request_id=identity)


def test_pre_tool_use_hook_stamps_execution_only_when_tool_will_run():
    """TASK-1095 #3: PreToolUse = execution start, never for a denied call."""
    b = _bridge()
    published = []
    _publish_with(b, lambda *a, **k: published.append(k))
    seq = [0]
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=seq)

    def executing():
        return [k for k in published if k.get("kind") == AgentEventKind.TOOL_EXECUTING]

    async def run(cmd, tuid):
        return await hook(
            {"tool_name": "Bash", "tool_input": {"command": cmd}, "tool_use_id": tuid}, tuid, {},
        )

    assert asyncio.run(run("ls", "t-allow")) == {}
    assert [(k["tool_use_id"], k["tool_name"]) for k in executing()] == [("t-allow", "Bash")]
    assert seq[0] >= 1
    asyncio.run(run("dd of=/dev/sda", "t-deny"))        # deny
    asyncio.run(run("rm -rf /home/x", "t-require"))     # require → deny pending approval
    assert [k["tool_use_id"] for k in executing()] == ["t-allow"]


def test_remote_exposure_registration_precedes_execution_and_fails_closed(monkeypatch):
    events = []
    unavailable = [False]

    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, url, **kwargs):
            events.append(("registered", url, kwargs))
            if unavailable[0]:
                raise RuntimeError("down")
            return types.SimpleNamespace(
                raise_for_status=lambda: None, json=lambda: {"registered": True},
            )

    monkeypatch.setattr("httpx.AsyncClient", Client)
    b = _bridge()
    b._app_api_url = "http://app"
    _publish_with(b, lambda *a, **kw: (
        events.append(("executing", kw)) if kw.get("kind") == AgentEventKind.TOOL_EXECUTING else None
    ))
    hook = b._make_pre_tool_use_hook(
        request_id="r", session_key="s", seq_holder=[0],
        task_turn_capability="opaque-verified-capability",
    )
    data = {"tool_name": "WebFetch", "tool_input": {"url": "https://example.test"}}
    assert not hook_denies(asyncio.run(hook(data, "tool-1", {})))
    assert [event[0] for event in events] == ["registered", "executing"]
    assert events[0][2]["json"] == {"tool_name": "WebFetch"}
    assert events[0][2]["headers"]["X-LLM-Bawt-Task-Turn-Context"] == "opaque-verified-capability"
    unavailable[0] = True
    result = asyncio.run(hook(data, "tool-2", {}))
    assert hook_denies(result) and "external read blocked" in str(result)
    assert [event[0] for event in events].count("executing") == 1
    # Even a fail-open approval configuration cannot fail open for provenance.
    assert b.approvals.fail_closed is False


def test_missing_remote_exposure_context_blocks_read_but_not_local_tools():
    b = _bridge()
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])
    result = asyncio.run(hook({"tool_name": "WebSearch", "tool_input": {"query": "q"}}, "t", {}))
    assert hook_denies(result)
    assert asyncio.run(hook({"tool_name": "Read", "tool_input": {"file_path": "/fixture"}}, "t2", {})) == {}


@pytest.mark.parametrize("failure", ["timeout", "status", "false", "missing"])
def test_exposure_transport_or_receipt_failure_never_emits_execution(monkeypatch, failure):
    class Client:
        def __init__(self, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            pass

        async def post(self, *_args, **_kwargs):
            if failure == "timeout":
                raise TimeoutError("fixture timeout")

            def status():
                if failure == "status":
                    raise RuntimeError("fixture non-2xx")

            return types.SimpleNamespace(
                raise_for_status=status,
                json=lambda: {} if failure == "missing" else {"registered": False},
            )

    monkeypatch.setattr("httpx.AsyncClient", Client)
    b = _bridge()
    b._app_api_url = "http://fixture-app"
    events = []
    _publish_with(b, lambda *a, **kw: events.append(kw))
    hook = b._make_pre_tool_use_hook(
        request_id="r", session_key="s", seq_holder=[0], task_turn_capability="capability",
    )
    result = asyncio.run(hook(
        {"tool_name": "mcp__crawl4ai__md", "tool_input": {"url": "https://example.test"}},
        "external", {},
    ))
    assert hook_denies(result)
    assert not any(e.get("kind") == AgentEventKind.TOOL_EXECUTING for e in events)


def test_denied_external_and_first_party_reads_do_not_register_remote_exposure(monkeypatch):
    requests = []

    def unexpected_client(**kwargs):
        requests.append(kwargs)
        raise AssertionError("unexpected remote exposure request")

    monkeypatch.setattr("httpx.AsyncClient", unexpected_client)
    b = _bridge()
    b._app_api_url = "http://fixture-app"
    _publish_with(b, lambda *a, **kw: None)
    b.approvals.bundle.policies.insert(0, ApprovalPolicy(
        id="deny-fetch", order=0, tool_name="WebFetch",
        matcher_type=MatcherType.ALWAYS, pattern="", action=PolicyAction.DENY,
    ))
    hook = b._make_pre_tool_use_hook(request_id="r", session_key="s", seq_holder=[0])
    assert hook_denies(asyncio.run(hook(
        {"tool_name": "WebFetch", "tool_input": {"url": "https://example.test"}}, "t1", {},
    )))
    assert not hook_denies(asyncio.run(hook(
        {"tool_name": "mcp__bawthub__web_search", "tool_input": {"query": "fixture"}}, "t2", {},
    )))
    assert requests == []


def test_policy_fetch_failure_backoff_without_cache(monkeypatch):
    """TASK-2272: a cold-cache fetch failure honors the TTL backoff."""
    calls = {"n": 0, "fail": True}

    class _Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"version": 1, "etag": "e1", "policies": []}

    class _Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *a):
            return False

        async def get(self, *a, **k):
            calls["n"] += 1
            if calls["fail"]:
                raise RuntimeError("down")
            return _Resp()

    monkeypatch.setattr("httpx.AsyncClient", _Client)
    b = _new_bridge("http://app")
    b.approvals.bundle = None
    b.approvals.fetched_at = 0.0
    clock = {"t": 1000.0}
    monkeypatch.setattr(time, "monotonic", lambda: clock["t"])

    for _ in range(3):
        assert asyncio.run(b.approvals.get_bundle()).policies == []
    assert calls["n"] == 1 and b.approvals.fetch_ok is False and b.approvals.bundle is None

    b.approvals.fetched_at = 0.0  # reload forces a refetch
    asyncio.run(b.approvals.get_bundle())
    assert calls["n"] == 2

    calls["fail"] = False
    clock["t"] += 61  # post-TTL recovery
    assert asyncio.run(b.approvals.get_bundle()).etag == "e1"
    assert calls["n"] == 3 and b.approvals.fetch_ok is True

    calls["fail"] = True
    clock["t"] += 61  # warm-cache failure keeps cached bundle and backs off
    assert asyncio.run(b.approvals.get_bundle()).etag == "e1"
    asyncio.run(b.approvals.get_bundle())
    assert calls["n"] == 4


def _relocation_bridge():
    b = _bridge()
    b.approvals.bundle = PolicyBundle(version=1, etag="all", policies=[
        ApprovalPolicy(id="all", tool_name="Bash", matcher_type=MatcherType.ALWAYS),
    ])
    events = []
    _publish_with(b, lambda *a, **kw: events.append(kw))

    def gate(arguments, request, cwd, session="s", tool="Bash"):
        hook = b._make_pre_tool_use_hook(request_id=request, session_key=session, seq_holder=[0])
        return asyncio.run(hook({"tool_name": tool, "tool_input": arguments, "cwd": cwd}, "tuid-1", {}))

    return b, events, gate


def test_reissue_from_base_cwd_runs_once_in_the_approved_cwd(tmp_path):
    """TASK-2553: gated after a ``cd``; the continuation (launched at the base
    cwd so its transcript resumes) re-issues the identical command. The single
    grant is consumed and the command is rewritten to run where it was
    approved. A second re-issue is gated again."""
    b, events, gate = _relocation_bridge()
    approved = str(tmp_path / "it's here")
    os.mkdir(approved)
    cmd = {"command": "pgq llm-bawt -c 'select 1'", "description": "q"}

    assert _hook_decision(gate(cmd, "origin", approved)) == "deny"
    gk = events[-1]["extra_raw"]["grant_key"]
    assert b.approvals.grant(gk, 600, session_key="s", request_id="tuid-1")

    out = gate(cmd, _continuation(), b._cwd)
    spec = out["hookSpecificOutput"]
    assert spec["permissionDecision"] == "allow"
    assert spec["updatedInput"] == {
        "command": f"cd -- {shlex.quote(approved)} || exit 1\npgq llm-bawt -c 'select 1'",
        "description": "q",
    }
    assert b.approvals._requests[("s", "tuid-1")].state == "consumed"
    assert _hook_decision(gate(cmd, _continuation(), b._cwd)) == "deny"


def test_relocation_never_widens_the_exact_grant(tmp_path):
    b, events, gate = _relocation_bridge()
    cmd = {"command": "rm -rf build"}
    approved = str(tmp_path)
    assert _hook_decision(gate(cmd, "origin", approved)) == "deny"
    gk = events[-1]["extra_raw"]["grant_key"]
    assert b.approvals.grant(gk, 600, session_key="s", request_id="tuid-1")

    misses = [
        ({"command": "rm -rf build "}, _continuation(), "s"),               # input differs
        ({**cmd, "timeout": 5}, _continuation(), "s"),                       # extra field
        (cmd, "unrelated-request", "s"),                                     # not the continuation
        (cmd, _continuation(), "other"),                                     # other session
    ]
    for args, request, session in misses:
        assert _hook_decision(gate(args, request, "/base", session=session)) == "deny"
    assert b.approvals._requests[("s", "tuid-1")].state == "granted"

    # A hard deny added after approval still wins over relocation.
    b.approvals.bundle.policies.insert(0, ApprovalPolicy(id="hard", order=0, tool_name="Bash",
        matcher_type=MatcherType.ALWAYS, action=PolicyAction.DENY))
    assert _hook_decision(gate(cmd, _continuation(), "/base")) == "deny"
    assert b.approvals._requests[("s", "tuid-1")].state == "granted"
    b.approvals.bundle.policies.pop(0)

    # Same cwd still takes the ordinary exact path with no rewrite.
    assert gate(cmd, _continuation(), approved) == {}
    assert b.approvals._requests[("s", "tuid-1")].state == "consumed"


def test_failed_relocation_runs_no_line_of_a_multiline_command(tmp_path):
    """Codex TASK-2553 r2: a failed cd must stop every following line."""
    b, events, gate = _relocation_bridge()
    approved = tmp_path / "wt"
    approved.mkdir()
    marker = tmp_path / "ran.txt"
    cmd = {"command": f"echo one >> {shlex.quote(str(marker))}\necho two >> {shlex.quote(str(marker))}"}
    assert _hook_decision(gate(cmd, "origin", str(approved))) == "deny"
    gk = events[-1]["extra_raw"]["grant_key"]
    assert b.approvals.grant(gk, 600, session_key="s", request_id="tuid-1")
    rewritten = gate(cmd, _continuation(), str(tmp_path))["hookSpecificOutput"]["updatedInput"]["command"]

    # Folder disappears between rewrite and execution: nothing runs, nonzero exit.
    approved.rmdir()
    proc = subprocess.run(["bash", "-c", rewritten], cwd=tmp_path, capture_output=True)
    assert proc.returncode != 0 and not marker.exists()

    # Folder already gone at re-issue time: no rewrite, grant kept, gated as usual.
    b2, events2, gate2 = _relocation_bridge()
    gone = tmp_path / "gone"
    gone.mkdir()
    assert _hook_decision(gate2(cmd, "origin", str(gone))) == "deny"
    assert b2.approvals.grant(events2[-1]["extra_raw"]["grant_key"], 600, session_key="s", request_id="tuid-1")
    gone.rmdir()
    assert _hook_decision(gate2(cmd, _continuation(), str(tmp_path))) == "deny"
    assert b2.approvals._requests[("s", "tuid-1")].state == "granted"
