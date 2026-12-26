"""Tests for TASK-639 MCP-kind approval state machine.

Exercises the new ``ToolApprovalPolicyStore`` methods against a real in-memory
SQLite engine:

* ``record_mcp_request`` — KIND_MCP row creation + idempotency
* ``claim_mcp_execution`` — atomic pending→running with lease semantics
* ``complete_mcp_execution`` — exactly-once terminal transitions
* ``enqueue_continuation``, ``claim_continuation``,
  ``mark_continuation_delivered``, ``mark_continuation_failed`` — outbox lifecycle
* ``find_pending_continuations`` — worker query

No Redis, no HTTP, no live SDK. Same _store helper pattern as
test_approval_persist.py.
"""

from __future__ import annotations

import hashlib
import json
import time
from datetime import datetime, timedelta, timezone

import pytest

try:
    from sqlmodel import Session, create_engine, select
    from sqlalchemy.pool import StaticPool

    from llm_bawt.approvals.models import (
        ApprovalPersistError, CONT_DELIVERED, CONT_DISPATCHING, CONT_FAILED, CONT_NOT_NEEDED, CONT_PENDING,
        EXEC_FAILED, EXEC_PENDING, EXEC_RUNNING, EXEC_SKIPPED, EXEC_SUCCEEDED, KIND_HARNESS, KIND_MCP,
        REQ_APPROVED, REQ_PENDING, ToolApprovalRequest,
    )
    from llm_bawt.approvals.policy_store import ToolApprovalPolicyStore
    from tests.approval_tables import create_approval_tables, unprepared_approval_store

    _OK = True
    _SKIP_REASON = ""
except Exception as exc:  # noqa: BLE001
    _OK = False
    _SKIP_REASON = f"llm_bawt deps unavailable ({exc}); run in app container"


def _store():
    store = unprepared_approval_store()
    store.engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    create_approval_tables(store.engine)
    return store


def _mcp_req(**over):
    base = dict(
        request_id="req-mcp-1",
        tool_use_id="toolu_01ABC",
        mcp_server="bawthub",
        bot_id="snark",
        user_id="operator",
        turn_id="turn-1",
        trigger_message_id="message-1",
        session_key="snark:operator",
        backend="claude-code",
        tool_name="ops_run",
        tool_arguments={"operation": "llm-bawt.restart-app", "args": {}},
        subject="operation=llm-bawt.restart-app args={}",
        grant_key="grant-1",
        policy_id="pol-mcp-1",
        severity="high",
        prompt="Approve restart?",
        invocation_hash="deadbeef" * 8,
        continuation_capable=True,
        operations_snapshot={"operation_slug": "llm-bawt.restart-app", "args": {}},
    )
    base.update(over)
    base.setdefault("caller_context_json", json.dumps({
        "session_id": "session-1",
        "turn_id": base["turn_id"],
        "trigger_message_id": base["trigger_message_id"],
        "bot_id": base["bot_id"],
        "user_id": base["user_id"],
        "issued_at": 1,
        "agent_request_id": "agent-request-1",
        "session_key": base["session_key"],
        "backend": base["backend"],
        "tool_use_id": base["tool_use_id"],
    }))
    return base


def _approve(store, request_id):
    """Flip a request to REQ_APPROVED (simulate the resolve path)."""
    from llm_bawt.approvals.models import REQ_APPROVED as _APPROVED
    with Session(store.engine) as session:
        row = session.get(ToolApprovalRequest, request_id)
        row.status = _APPROVED
        session.add(row)
        session.commit()


# ---- default policy seeding ------------------------------------------------


def _default_pattern(category: str) -> str:
    from llm_bawt.approvals.defaults import _DEFAULT_POLICIES

    return next(p["pattern"] for p in _DEFAULT_POLICIES if p["category"] == category)


def test_seed_defaults_only_adds_shell_rules_and_is_idempotent():
    store = _store()
    assert store.seed_defaults() == 8  # six starter rules plus two stable shell denials
    assert store.seed_defaults() == 0
    assert all(row.tool_name == "Bash" for row in store.list_all())
    assert store.get("seed-agent-deny-local-prod-build") is not None
    assert store.get("seed-agent-deny-direct-prod-container-mutation") is not None


def test_seed_defaults_preserves_legacy_ops_rule_until_explicit_retirement():
    from llm_bawt.approvals.models import ToolApprovalPolicy

    store = _store()
    # Represent a pre-upgrade row; new authoring cannot create ops policies.
    with Session(store.engine) as session:
        session.add(ToolApprovalPolicy(
            id="seed-ops-run-require-approval", tool_name="ops_run",
            enabled=False, approval_prompt="Operator changed this",
            version=2, updated_by="operator",
        ))
        session.commit()
    assert store.seed_defaults() == 2  # stable shell denials, not ops replacements
    preserved = store.get("seed-ops-run-require-approval")
    assert preserved is not None
    assert preserved.enabled is False
    assert preserved.approval_prompt == "Operator changed this"
    assert preserved.version == 2
    assert preserved.updated_by == "operator"


def test_seed_defaults_upgrades_unedited_superseded_force_push_rule():
    """TASK-3021: only a seed-written, untouched old rule upgrades."""
    old = r"git\s+push\b.*(--force|-f)\b"
    rule = {"tool_name": "Bash", "matcher_type": "regex", "pattern": old,
            "action": "require_approval", "category": "git"}
    store = _store()
    stale = store.create(rule, actor="seed")
    edited = store.create({**rule, "pattern": old + "x"}, actor="seed")
    authored = store.create(rule, actor="operator")
    toggled = store.create(rule, actor="seed")
    store.update(toggled.id, {"enabled": False}, actor="operator")
    assert store.seed_defaults() == 3  # two stable denials plus the upgrade
    upgraded = store.get(stale.id)
    assert upgraded is not None
    assert upgraded.pattern == _default_pattern("git")
    assert upgraded.updated_by == "seed"
    for row, pattern in ((edited, old + "x"), (authored, old), (toggled, old)):
        kept = store.get(row.id)
        assert kept is not None and kept.pattern == pattern
    assert store.seed_defaults() == 0


def test_store_start_upgrades_existing_install_without_setup():
    """TASK-3021: seed_defaults runs only at first-run setup, so an existing
    install's untouched starter rule upgrades when the app's store starts."""
    old = r"git\s+push\b.*(--force|-f)\b"
    rule = {"tool_name": "Bash", "matcher_type": "regex", "pattern": old,
            "action": "require_approval", "category": "git"}
    existing = _store()
    stale = existing.create(rule, actor="seed")
    authored = existing.create(rule, actor="operator")
    started = ToolApprovalPolicyStore(object(), engine=existing.engine)
    upgraded = started.get(stale.id)
    assert upgraded is not None and upgraded.pattern == _default_pattern("git")
    kept = started.get(authored.id)
    assert kept is not None and kept.pattern == old
    assert len(started.list_all()) == 2  # no setup-only seeding at start


# Release rules exactly as older versions seeded them: the first ones, and the
# start of the rewrite that let more commands through (TASK-3999, TASK-4167).
_FIRST_MAKE_RULE = (
    r"(?i)^\s*(?:ssh\s+(?:-[a-z]+\s+)*[^\s;&|]+\s+['\"]?)?(?:cd\s+[^;&|]+\s*&&\s*)?"
    r"make\s+(?:-o\s+version-release\s+)?(?:rebuild-prod|snapshot-rebuild)\b"
)
_FIRST_DOCKER_RULE = (
    r"(?i)^\s*(?:ssh\s+(?:-[a-z]+\s+)*[^\s;&|]+\s+['\"]?)?(?:cd\s+[^;&|]+\s*&&\s*)?docker\s+"
    r"(?:(?:container\s+)?(?:stop|start|restart|rm|kill)\s+[^;&|]*\bbawthub-frontend-prod-1\b"
    r"|compose\s+(?:-f\s+[^\s]+\s+)*(?:up|down|stop|restart|rm|build)\s+[^;&|]*\bfrontend-prod\b)"
)


@pytest.mark.parametrize("index,old", [(0, _FIRST_MAKE_RULE), (1, _FIRST_DOCKER_RULE)])
def test_store_start_upgrades_the_old_release_denials(index, old):
    """An untouched release rule follows the default; an edited one stays."""
    from llm_bawt.approvals.defaults import _STABLE_SHELL_DEFAULT_POLICIES

    default = _STABLE_SHELL_DEFAULT_POLICIES[index]
    for edited in (False, True):
        existing = _store()
        existing._create_with_id(default["id"], {**{k: v for k, v in default.items() if k != "id"},
                                                 "pattern": old}, actor="seed")
        if edited:
            existing.update(default["id"], {"severity": "high"}, actor="operator")
        started = ToolApprovalPolicyStore(object(), engine=existing.engine)
        assert started.get(default["id"]).pattern == (old if edited else default["pattern"])


def test_every_replaced_starter_pattern_is_recorded_and_no_current_one_is():
    """A default edited without recording the old text strands existing installs."""
    from llm_bawt.approvals import defaults

    current = {
        rule.get("id") or rule["category"]: hashlib.sha256(rule["pattern"].encode()).hexdigest()
        for rule in (*defaults._STABLE_SHELL_DEFAULT_POLICIES, *defaults._DEFAULT_POLICIES)
    }
    assert not set(current.values()) & defaults._SUPERSEDED_DEFAULT_PATTERNS
    # Changing a pattern? Add its hash below to _SUPERSEDED_DEFAULT_PATTERNS first.
    assert {name: digest[:12] for name, digest in current.items()} == {
        "seed-agent-deny-local-prod-build": "a979758b97e2",
        "seed-agent-deny-direct-prod-container-mutation": "0308dc2af50c",
        "filesystem": "28cf115b0ad2",
        "privilege": "478ffdec3cd5",
        "git": "c28ecc360698",
        "database": "bf80b0c466f7",
        "system": "2b056429917d",
        "network": "1d41f159e12f",
    }


def test_policy_update_expect_loses_to_a_concurrent_edit():
    store = _store()
    row = store.create({"tool_name": "Bash", "matcher_type": "regex",
                        "pattern": "a"}, actor="seed")
    store.update(row.id, {"pattern": "b"}, actor="operator")
    stale = {"pattern": "a", "version": row.version, "updated_by": "seed"}
    assert store.update(row.id, {"pattern": "c"}, actor="seed", expect=stale) is None
    current = store.get(row.id)
    assert current is not None and current.pattern == "b"


def test_seed_defaults_does_not_reintroduce_ops_rules_into_existing_policy_table():
    store = _store()
    store.create({"tool_name": "Bash", "matcher_type": "always"}, actor="operator")
    assert store.seed_defaults() == 2
    assert all(row.tool_name != "ops_run" for row in store.list_all())
    assert len(store.list_all()) == 3


# ---- record_mcp_request ----------------------------------------------------

def test_record_mcp_writes_kind_mcp_row_with_pending_execution():
    store = _store()
    row = store.mcp.record_mcp_request(**_mcp_req())
    assert row is not None
    assert row.id == "req-mcp-1"
    assert row.request_kind == KIND_MCP
    assert row.tool_use_id == "toolu_01ABC"
    assert row.mcp_server == "bawthub"
    assert row.invocation_hash == "deadbeef" * 8
    assert row.status == REQ_PENDING
    assert row.execution_state == EXEC_PENDING
    assert row.continuation_state == CONT_NOT_NEEDED
    assert row.continuation_capable is True


def test_record_mcp_idempotent_on_request_id():
    store = _store()
    first = store.mcp.record_mcp_request(**_mcp_req())
    second = store.mcp.record_mcp_request(**_mcp_req())
    assert first.id == second.id == "req-mcp-1"
    assert second.tool_name == "ops_run"
    with Session(store.engine) as s:
        assert len(s.exec(select(ToolApprovalRequest)).all()) == 1


def test_record_mcp_reports_creator_and_rejects_id_collision():
    store = _store()
    first, first_created = store.mcp.record_mcp_request(**_mcp_req(), with_created=True)
    second, second_created = store.mcp.record_mcp_request(**_mcp_req(), with_created=True)
    assert first.id == second.id
    assert first_created is True
    assert second_created is False
    with pytest.raises(ApprovalPersistError, match="different invocation"):
        store.mcp.record_mcp_request(
            **_mcp_req(invocation_hash="0" * 64), with_created=True
        )


def test_record_mcp_none_engine_raises():
    store = unprepared_approval_store()
    raised = False
    try:
        store.mcp.record_mcp_request(**_mcp_req())
    except ApprovalPersistError:
        raised = True
    assert raised


# ---- claim_mcp_execution ---------------------------------------------------

def test_claim_execution_fails_when_not_approved():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    # Still REQ_PENDING — must not be claimable.
    assert store.mcp.claim_mcp_execution("req-mcp-1") is None


def test_claim_execution_succeeds_on_approved_pending():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    row = store.mcp.claim_mcp_execution("req-mcp-1")
    assert row is not None
    assert row.execution_state == EXEC_RUNNING
    assert row.execution_started_at is not None
    assert row.execution_attempts == 1


def test_claim_execution_rejects_double_claim_within_lease():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    assert store.mcp.claim_mcp_execution("req-mcp-1", lease_seconds=60) is not None
    # Second immediate claim must fail — lease held.
    assert store.mcp.claim_mcp_execution("req-mcp-1", lease_seconds=60) is None


def test_claim_execution_reclaims_after_stale_lease():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1", lease_seconds=60)
    # Backdate the lease so it's expired, no result yet.
    with Session(store.engine) as s:
        r = s.get(ToolApprovalRequest, "req-mcp-1")
        r.execution_started_at = datetime.now(timezone.utc) - timedelta(seconds=120)
        s.add(r); s.commit()
    reclaimed = store.mcp.claim_mcp_execution("req-mcp-1", lease_seconds=60)
    assert reclaimed is not None
    assert reclaimed.execution_attempts == 2


def test_claim_execution_never_reclaims_terminal_row():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"ok":true}', is_error=False,
    )
    # Terminal — even with expired lease, cannot reclaim.
    assert store.mcp.claim_mcp_execution("req-mcp-1", lease_seconds=0) is None


# ---- complete_mcp_execution ------------------------------------------------

def test_complete_execution_success_sets_result_and_state():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    row = store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"job_id":"j-1"}', is_error=False,
    )
    assert row.execution_state == EXEC_SUCCEEDED
    assert row.result_json == '{"job_id":"j-1"}'
    assert row.result_is_error is False
    assert row.execution_finished_at is not None


def test_complete_execution_error_sets_failed():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    row = store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"error":"nope"}', is_error=True,
        error="ssh: connection refused",
    )
    assert row.execution_state == EXEC_FAILED
    assert row.result_is_error is True
    assert "ssh: connection refused" in (row.execution_error or "")


def test_complete_execution_is_idempotent_on_terminal():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    first = store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    # Second call with different data must NOT overwrite the stored result.
    second = store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"b":2}', is_error=True,
    )
    assert second.result_json == '{"a":1}'
    assert second.execution_state == EXEC_SUCCEEDED
    assert first.execution_finished_at == second.execution_finished_at


# ---- continuation outbox ---------------------------------------------------

def test_record_mcp_rejects_unroutable_continuation():
    store = _store()
    with pytest.raises(ApprovalPersistError, match="routable continuation"):
        store.mcp.record_mcp_request(**_mcp_req(continuation_capable=False))


@pytest.mark.parametrize("field", [
    "bot_id", "user_id", "turn_id", "trigger_message_id", "session_key",
    "backend", "tool_use_id",
])
def test_record_mcp_rejects_sentinel_identity(field):
    store = _store()
    with pytest.raises(ApprovalPersistError, match="missing or invalid"):
        store.mcp.record_mcp_request(**_mcp_req(**{field: "unknown"}))


def test_enqueue_continuation_moves_to_pending_when_capable():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    row = store.mcp.enqueue_continuation("req-mcp-1")
    assert row.continuation_state == CONT_PENDING
    assert row.continuation_next_attempt_at is not None


def test_enqueue_continuation_ignores_incomplete_execution():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    # execution never claimed/completed
    row = store.mcp.enqueue_continuation("req-mcp-1")
    assert row.continuation_state == CONT_NOT_NEEDED


def test_claim_continuation_moves_pending_to_dispatching():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    store.mcp.enqueue_continuation("req-mcp-1")
    row = store.mcp.claim_continuation("req-mcp-1")
    assert row is not None
    assert row.continuation_state == CONT_DISPATCHING
    assert row.continuation_attempts == 1


def test_claim_continuation_rejects_delivered():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    store.mcp.enqueue_continuation("req-mcp-1")
    store.mcp.claim_continuation("req-mcp-1")
    store.mcp.mark_continuation_delivered("req-mcp-1")
    assert store.mcp.claim_continuation("req-mcp-1") is None


def test_mark_continuation_delivered_is_idempotent():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    store.mcp.enqueue_continuation("req-mcp-1")
    store.mcp.claim_continuation("req-mcp-1")
    first = store.mcp.mark_continuation_delivered("req-mcp-1")
    second = store.mcp.mark_continuation_delivered("req-mcp-1")
    assert first.continuation_state == second.continuation_state == CONT_DELIVERED
    assert first.continuation_delivered_at == second.continuation_delivered_at


def test_mark_continuation_failed_reschedules_with_backoff():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    store.mcp.enqueue_continuation("req-mcp-1")
    store.mcp.claim_continuation("req-mcp-1")
    row = store.mcp.mark_continuation_failed(
        "req-mcp-1", error="redis offline", backoff_seconds=10,
    )
    assert row.continuation_state == CONT_PENDING  # rescheduled
    assert row.continuation_last_error == "redis offline"
    # SQLite strips tzinfo on round-trip; coerce for the compare.
    next_at = row.continuation_next_attempt_at
    if next_at.tzinfo is None:
        next_at = next_at.replace(tzinfo=timezone.utc)
    assert next_at > datetime.now(timezone.utc)


def test_mark_continuation_failed_terminates_after_max_attempts():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    _approve(store, "req-mcp-1")
    store.mcp.claim_mcp_execution("req-mcp-1")
    store.mcp.complete_mcp_execution(
        "req-mcp-1", result_json='{"a":1}', is_error=False,
    )
    store.mcp.enqueue_continuation("req-mcp-1")
    # Simulate 5 failed dispatches.
    for _ in range(5):
        store.mcp.claim_continuation("req-mcp-1", lease_seconds=0)
        store.mcp.mark_continuation_failed(
            "req-mcp-1", error="broken", max_attempts=5, backoff_seconds=0,
        )
    row = store.mcp.claim_continuation("req-mcp-1", lease_seconds=0)  # last claim
    # After hitting max, the mark on the LAST attempt sets CONT_FAILED
    store.mcp.mark_continuation_failed(
        "req-mcp-1", error="broken", max_attempts=5, backoff_seconds=0,
    )
    with Session(store.engine) as s:
        final = s.get(ToolApprovalRequest, "req-mcp-1")
    assert final.continuation_state == CONT_FAILED
    assert final.continuation_next_attempt_at is None


# ---- find_pending_continuations --------------------------------------------

def test_find_pending_returns_due_pending_rows():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req(request_id="req-1"))
    # Distinct invocation: identical pending calls are refused (TASK-959).
    store.mcp.record_mcp_request(**_mcp_req(request_id="req-2", invocation_hash="cafebabe" * 8))
    for rid in ("req-1", "req-2"):
        _approve(store, rid)
        store.mcp.claim_mcp_execution(rid)
        store.mcp.complete_mcp_execution(rid, result_json='{"ok":1}', is_error=False)
        store.mcp.enqueue_continuation(rid)
    due = store.mcp.find_pending_continuations(limit=10)
    assert {r.id for r in due} == {"req-1", "req-2"}


def test_find_pending_excludes_future_attempts():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req(request_id="req-1"))
    _approve(store, "req-1")
    store.mcp.claim_mcp_execution("req-1")
    store.mcp.complete_mcp_execution("req-1", result_json='{"ok":1}', is_error=False)
    store.mcp.enqueue_continuation("req-1")
    # Push next_attempt_at into the future.
    with Session(store.engine) as s:
        r = s.get(ToolApprovalRequest, "req-1")
        r.continuation_next_attempt_at = datetime.now(timezone.utc) + timedelta(minutes=5)
        s.add(r); s.commit()
    assert store.mcp.find_pending_continuations(limit=10) == []


def test_find_pending_includes_stale_dispatching():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req(request_id="req-1"))
    _approve(store, "req-1")
    store.mcp.claim_mcp_execution("req-1")
    store.mcp.complete_mcp_execution("req-1", result_json='{"ok":1}', is_error=False)
    store.mcp.enqueue_continuation("req-1")
    store.mcp.claim_continuation("req-1")
    # Backdate the dispatching lease.
    with Session(store.engine) as s:
        r = s.get(ToolApprovalRequest, "req-1")
        r.continuation_next_attempt_at = datetime.now(timezone.utc) - timedelta(minutes=10)
        s.add(r); s.commit()
    due = store.mcp.find_pending_continuations(
        limit=10, include_dispatching_older_than_s=60,
    )
    assert len(due) == 1
    assert due[0].id == "req-1"


# ---- harness-kind backward compatibility -----------------------------------

def test_existing_record_request_still_defaults_to_kind_harness():
    """TASK-639 must not change legacy harness behavior: record_request() rows
    still land as KIND_HARNESS with EXEC_NOT_APPLICABLE."""
    from llm_bawt.approvals.models import EXEC_NOT_APPLICABLE
    store = _store()
    row = store.requests.record_request(
        request_id="tuid-legacy",
        bot_id="snark",
        user_id="operator",
        turn_id="turn-1",
        backend="claude-code",
        tool_name="Bash",
        tool_arguments={"command": "make rebuild-prod"},
        subject="make rebuild-prod",
        grant_key="g-1",
        policy_id="p-1",
        severity="medium",
        prompt="",
    )
    assert row.request_kind == KIND_HARNESS
    assert row.execution_state == EXEC_NOT_APPLICABLE
    assert row.continuation_state == CONT_NOT_NEEDED
    assert row.tool_use_id is None


# ---- TASK-959: one pending approval per identical call ----------------------

def _dup(**over):
    """A second transport call of the same invocation: new tool_use id/turn."""
    return _mcp_req(request_id="req-mcp-2", tool_use_id="toolu_02DEF",
                    turn_id="turn-2", **over)


def test_identical_pending_call_is_refused_with_existing_id():
    from llm_bawt.approvals.models import ApprovalDuplicatePending
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    with pytest.raises(ApprovalDuplicatePending) as refused:
        store.mcp.record_mcp_request(**_dup())
    assert refused.value.existing_request_id == "req-mcp-1"
    assert isinstance(refused.value, ApprovalPersistError)  # fails closed
    assert store.requests.get_request("req-mcp-2") is None


def test_same_request_id_retry_is_still_idempotent_not_refused():
    store = _store()
    first = store.mcp.record_mcp_request(**_mcp_req())
    again, created = store.mcp.record_mcp_request(**_mcp_req(), with_created=True)
    assert again.id == first.id and created is False


@pytest.mark.parametrize("terminal", ["approved", "denied", "expired"])
def test_identical_call_allowed_again_after_resolution(terminal):
    from llm_bawt.approvals.models import REQ_DENIED, REQ_EXPIRED
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    status = {"approved": REQ_APPROVED, "denied": REQ_DENIED, "expired": REQ_EXPIRED}[terminal]
    store.requests.resolve_request("req-mcp-1", status=status)
    row, created = store.mcp.record_mcp_request(**_dup(), with_created=True)
    assert created and row.id == "req-mcp-2" and row.status == REQ_PENDING


def test_different_args_or_caller_are_not_duplicates():
    store = _store()
    store.mcp.record_mcp_request(**_mcp_req())
    other_args = store.mcp.record_mcp_request(**_dup(invocation_hash="cafebabe" * 8))
    assert other_args.status == REQ_PENDING
    other_bot = store.mcp.record_mcp_request(**_mcp_req(
        request_id="req-mcp-3", tool_use_id="toolu_03", turn_id="turn-3",
        bot_id="caid", session_key="caid:operator"))
    assert other_bot.status == REQ_PENDING


if __name__ == "__main__":
    import sys
    import traceback

    if not _OK:
        print(f"SKIP test_approval_mcp_state: {_SKIP_REASON}")
        sys.exit(0)

    fns = [v for k, v in sorted(globals().items())
           if k.startswith("test_") and callable(v)]
    passed = failed = 0
    for fn in fns:
        try:
            fn()
            passed += 1
        except Exception:  # noqa: BLE001
            failed += 1
            print(f"FAIL {fn.__name__}")
            traceback.print_exc()
    print(f"\n{passed} passed, {failed} failed ({len(fns)} total)")
    sys.exit(1 if failed else 0)
