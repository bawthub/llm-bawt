"""Delegated ops approval against an isolated PostgreSQL DB (TASK-1609).

A bot holding ``approve_ops`` lists and resolves another bot's pending
``ops_run`` card through ``/v1/ops-approvals``. The real routes run over HTTP
on the real tag and approval stores; the turn capability, the event
subscriber and the tool-card store are stand-ins. Fixture bots only.
"""
from __future__ import annotations

import json
import uuid
from types import SimpleNamespace

import pytest

from llm_bawt.approvals.models import (
    EXEC_PENDING,
    KIND_MCP,
    REQ_APPROVED,
    REQ_DENIED,
    REQ_PENDING,
    RESOLVED_VIA_BOT_GRANT,
    RESOLVED_VIA_USER,
)
from llm_bawt.bot_tags import BehaviorTag
from llm_bawt.service import approval_resolution
from llm_bawt.service.routes import approval_policies as approval_routes
from llm_bawt.service import approval_resolution
from llm_bawt.service.routes import ops_approvals as routes
from llm_bawt.service.routes import turn_logs as turn_log_routes
from llm_bawt.service.routes.service_auth import require_service_token
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError
from tests.approval_tables import approval_store
from tests.bot_tag_fixtures import tag
from tests.test_approval_mcp_state import _mcp_req
from tests.test_bot_grants_pg import grant_api  # noqa: F401
from tests.test_bot_tag_api_pg import api  # noqa: F401
from tests.test_bot_tags_pg import rig, upsert  # noqa: F401

pytestmark = pytest.mark.integration

HOLDER = "fixture-target"      # granted approve_ops below
REQUESTER = "fixture-peer"     # asks for the ops run
BYSTANDER = "fixture-manager"  # holds no grant
USER = "fixture-user"
SECRET = "fixture-secret-value"
SNAPSHOT = {
    "snapshot_version": 1,
    "operation": {"slug": "fixture.restart", "title": "Restart fixture", "risk_level": "medium"},
    "schema": {"type": "object", "properties": {
        "service": {"type": "string"},
        "token": {"type": "string", "x-sensitive": True}}},
    "resolved_args": {"service": "fixture-svc", "token": SECRET},
}


@pytest.fixture
def ops(grant_api, monkeypatch):  # noqa: F811
    store = approval_store(grant_api.rig.engine)
    events, cards = [], []

    def open_turn(token):
        if not token.startswith("turn:"):
            raise TaskTurnContextError("bad turn capability")
        bot = token.removeprefix("turn:")
        return SimpleNamespace(bot_id=bot, user_id=USER, turn_id=f"turn-of-{bot}")

    async def xadd(stream, fields, **_kwargs):
        events.append((stream, json.loads(fields["payload"])))

    class Cards:
        def __init__(self, engine):
            pass

        def mark_approval_status(self, **kwargs):
            cards.append(("mark", kwargs))

        def resolve_approval_result(self, **kwargs):
            cards.append(("result", kwargs))

    monkeypatch.setattr(routes, "open_task_turn_context", open_turn)
    monkeypatch.setattr(routes, "_store", lambda: store)
    monkeypatch.setattr(approval_routes, "_store", lambda: store)
    from agent_bridge.subscriber import RedisSubscriber
    subscriber = RedisSubscriber.__new__(RedisSubscriber)
    subscriber._redis = SimpleNamespace(xadd=xadd)
    monkeypatch.setattr(approval_routes, "approval_subscriber", lambda: subscriber)
    monkeypatch.setattr(approval_resolution, "approval_subscriber", lambda: subscriber)
    monkeypatch.setattr(approval_routes, "get_turn_log_store", lambda: SimpleNamespace(engine=object()))
    monkeypatch.setattr(approval_resolution, "get_turn_log_store", lambda: SimpleNamespace(engine=object()))
    monkeypatch.setattr(approval_resolution, "ToolCallStore", Cards)
    grant_api.client.app.include_router(routes.router)
    grant_api.client.app.include_router(approval_routes.router)
    # The person route needs BawtHub's bearer (TASK-2370); these tests are about who resolves.
    grant_api.client.app.dependency_overrides[require_service_token] = lambda: None
    assert grant_api.as_person(HOLDER).status_code == 200

    def card(*, bot=REQUESTER, user=USER, tool="ops_run", snapshot=SNAPSHOT, **over):
        request_id = f"req-{uuid.uuid4().hex}"
        fields = dict(
            request_id=request_id, tool_use_id=f"toolu_{uuid.uuid4().hex}",
            turn_id=f"turn-{uuid.uuid4().hex}", invocation_hash=uuid.uuid4().hex * 2,
            bot_id=bot, user_id=user, session_key=f"{bot}:{user}", tool_name=tool,
            prompt=f"Approve? {SECRET}", subject=f"args token={SECRET}",
            tool_arguments={"operation": "fixture.restart", "args": {"token": SECRET}},
            operations_snapshot=snapshot)
        store.mcp.record_mcp_request(**_mcp_req(**{**fields, **over}))
        return request_id

    def as_bot(bot, method, path, body=None, headers=None):
        hdrs = {TASK_TURN_CONTEXT_HEADER: f"turn:{bot}"} if headers is None else headers
        return grant_api.client.request(method, path, json=body, headers=hdrs)

    def resolve(bot, request_id, decision="approve", reason="fixture reason", **kw):
        return as_bot(bot, "POST", f"/v1/ops-approvals/{request_id}/resolve",
                      {"decision": decision, "reason": reason}, **kw)

    ctx = SimpleNamespace(api=grant_api, store=store, events=events, cards=cards, card=card,
                          resolve=resolve, listing=lambda bot, **kw: as_bot(bot, "GET", "/v1/ops-approvals", **kw))
    return ctx


def _code(response) -> str:
    return response.json()["detail"]["code"]


def _private(ops, slug):
    with ops.api.rig.engine.begin() as conn:
        tag(conn, slug, BehaviorTag.PRIVATE)


# --- resolve ------------------------------------------------------------------


def test_a_holder_approves_another_bots_ops_card_with_provenance(ops):
    request_id = ops.card()

    response = ops.resolve(HOLDER, request_id, reason="safe to restart")

    assert response.status_code == 200, response.text
    assert response.json() == {
        "request_id": request_id, "status": REQ_APPROVED, "resolved_by": f"bot:{HOLDER}",
        "resolved_by_bot": HOLDER, "reason": "safe to restart",
        "awaiting_admission": True, "execution_state": EXEC_PENDING}
    row = ops.store.requests.get_request(request_id)
    assert (row.status, row.resolved_by, row.resolved_via, row.resolved_turn_id) == (
        REQ_APPROVED, f"bot:{HOLDER}", RESOLVED_VIA_BOT_GRANT, f"turn-of-{HOLDER}")
    assert row.resolution_message == "safe to restart"
    # The approval waits for ops admission exactly as a person's does.
    assert [r.id for r in ops.store.mcp.find_admittable_ops_requests()] == [request_id]
    assert [kind for kind, _ in ops.cards] == ["mark"]
    [(stream, event)] = ops.events
    assert stream == f"events:{REQUESTER}:{USER}"
    assert {k: event[k] for k in ("request_id", "status", "resolved_by", "resolved_via",
                                  "resolved_by_bot", "resolution_message")} == {
        "request_id": request_id, "status": REQ_APPROVED, "resolved_by": f"bot:{HOLDER}",
        "resolved_via": RESOLVED_VIA_BOT_GRANT, "resolved_by_bot": HOLDER,
        "resolution_message": "safe to restart"}
    assert "result" not in event


def test_a_holder_denies_and_the_card_gets_the_denial(ops):
    request_id = ops.card()

    response = ops.resolve(HOLDER, request_id, decision="deny", reason="not now")

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["status"], body["resolved_by_bot"], body["reason"]) == (REQ_DENIED, HOLDER, "not now")
    assert body["awaiting_admission"] is False
    row = ops.store.requests.get_request(request_id)
    assert (row.status, row.resolved_via) == (REQ_DENIED, RESOLVED_VIA_BOT_GRANT)
    assert ops.store.mcp.find_admittable_ops_requests() == []
    assert [kind for kind, _ in ops.cards] == ["result"]
    assert ops.events[0][1]["resolved_by_bot"] == HOLDER


@pytest.mark.parametrize("caller", [BYSTANDER, "fixture-nobody"])
def test_a_bot_without_the_grant_is_refused(ops, caller):
    request_id = ops.card()
    for response in (ops.resolve(caller, request_id), ops.listing(caller)):
        assert response.status_code == 403 and _code(response) == "grant_required"
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_a_private_holder_is_not_a_holder(ops):
    request_id = ops.card()
    _private(ops, HOLDER)
    response = ops.resolve(HOLDER, request_id)
    assert response.status_code == 403 and _code(response) == "grant_required"
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_a_revoke_takes_effect_on_the_next_call(ops):
    first, second = ops.card(), ops.card()
    assert ops.resolve(HOLDER, first).status_code == 200
    assert ops.api.as_person(HOLDER, granted=False).status_code == 200
    response = ops.resolve(HOLDER, second)
    assert response.status_code == 403 and _code(response) == "grant_required"


def test_a_holder_cannot_approve_its_own_request(ops):
    request_id = ops.card(bot=HOLDER)
    response = ops.resolve(HOLDER, request_id)
    assert response.status_code == 403 and _code(response) == "self_approval_refused"
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING and ops.events == []


def _withdraw(ops, bot, request_id, body=None, **kwargs):
    return ops.api.client.post(
        f"/v1/ops-approvals/{request_id}/withdraw",
        json=body or {"reason": "request replaced"},
        headers=kwargs.get("headers", {TASK_TURN_CONTEXT_HEADER: f"turn:{bot}"}),
    )


def test_requester_without_a_grant_can_only_withdraw_its_own_pending_card(ops):
    from llm_bawt.approvals.models import EXEC_SKIPPED, REQ_CANCELLED, RESOLVED_VIA_REQUESTER

    request_id = ops.card()
    response = _withdraw(ops, REQUESTER, request_id)
    assert response.status_code == 200, response.text
    row = ops.store.requests.get_request(request_id)
    assert (row.status, row.execution_state, row.resolved_via) == (
        REQ_CANCELLED, EXEC_SKIPPED, RESOLVED_VIA_REQUESTER)
    assert row.resolved_by == f"requester:{REQUESTER}"
    assert row.resolved_by_bot is None  # not an approve_ops decision
    assert row.continuation_state != "pending"  # cancellation stays silent
    assert ops.store.mcp.find_admittable_ops_requests() == []
    assert ops.events[0][1]["status"] == REQ_CANCELLED


@pytest.mark.parametrize("caller", [HOLDER, BYSTANDER])
def test_other_bots_cannot_withdraw_even_with_approve_ops(ops, caller):
    request_id = ops.card()
    response = _withdraw(ops, caller, request_id)
    assert response.status_code == 404 and _code(response) == "not_found"
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_withdraw_cannot_cross_user_or_approve_or_cancel_approved_work(ops):
    foreign = ops.card(user="fixture-other-user")
    assert _withdraw(ops, REQUESTER, foreign).status_code == 404
    request_id = ops.card()
    response = _withdraw(ops, REQUESTER, request_id, {"reason": "x", "decision": "approve"})
    assert response.status_code == 422
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING
    assert ops.resolve(REQUESTER, request_id).status_code == 403
    assert ops.resolve(HOLDER, request_id).status_code == 200
    response = _withdraw(ops, REQUESTER, request_id)
    assert response.status_code == 409
    assert ops.store.requests.get_request(request_id).status == REQ_APPROVED


def test_a_bot_takes_back_its_own_gated_tool_call(ops):
    from llm_bawt.approvals.models import REQ_CANCELLED, RESOLVED_VIA_REQUESTER

    row = ops.store.requests.record_request(
        request_id="fixture-tool-use", bot_id=REQUESTER, user_id=USER, turn_id="fixture-turn",
        backend="claude-code", tool_name="Bash", tool_arguments={"command": "rm -r build"},
        subject="rm -r build", grant_key="fixture", policy_id=None, severity="high", prompt="Allow?")
    assert _withdraw(ops, HOLDER, row.id).status_code == 404
    response = _withdraw(ops, REQUESTER, row.id)
    assert response.status_code == 200, response.text
    final = ops.store.requests.get_request(row.id)
    assert (final.status, final.resolved_via, final.continuation_owner) == (
        REQ_CANCELLED, RESOLVED_VIA_REQUESTER, "none")
    assert [(e["request_id"], e["status"]) for _, e in ops.events] == [(row.id, REQ_CANCELLED)]
    assert _withdraw(ops, REQUESTER, row.id).status_code == 409


@pytest.mark.parametrize("tool", ["provider_key", "email_send", "youtube_delete_video"])
def test_a_bot_takes_back_its_own_key_email_or_video_card(ops, tool):
    """TASK-4728: and a later Approve runs nothing."""
    from llm_bawt.approvals.models import EXEC_SKIPPED, REQ_CANCELLED

    request_id = ops.card(tool=tool, snapshot=None, tool_arguments={})
    assert _withdraw(ops, HOLDER, request_id).status_code == 404
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING
    response = _withdraw(ops, REQUESTER, request_id)
    assert response.status_code == 200, response.text
    late = ops.api.client.post(f"/v1/chat/approvals/{request_id}/resolve",
                               json={"decision": "approve", "user_id": USER})
    assert late.status_code == 200 and late.json()["status"] == REQ_CANCELLED, late.text
    row = ops.store.requests.get_request(request_id)
    assert (row.status, row.execution_state) == (REQ_CANCELLED, EXEC_SKIPPED)


def test_withdraw_obeys_the_winning_concurrent_approval(ops, monkeypatch):
    request_id = ops.card()
    stale = ops.store.requests.get_request(request_id)
    assert ops.resolve(HOLDER, request_id).status_code == 200
    real_get = ops.store.requests.get_request
    monkeypatch.setattr(ops.store.requests, "get_request", lambda rid: stale)
    response = _withdraw(ops, REQUESTER, request_id)
    assert response.status_code == 409
    assert real_get(request_id).status == REQ_APPROVED


@pytest.mark.parametrize("headers", [{}, {TASK_TURN_CONTEXT_HEADER: "forged"}])
def test_withdraw_requires_a_signed_turn(ops, headers):
    request_id = ops.card()
    assert _withdraw(ops, REQUESTER, request_id, headers=headers).status_code == 403
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


@pytest.fixture
def singleton_ops(ops):
    from sqlmodel import Session
    from llm_bawt.ops.models import OpsOperation
    from tests.test_ops_singleton_approvals import snapshot

    # Disposable PG database only. No release executor or live catalog involved.
    OpsOperation.__table__.create(ops.api.rig.engine)
    op = OpsOperation(id="fixture-singleton", slug="fixture.release", executor_kind="release",
                      max_concurrent=1, command_script="{}", script_hash="fixture-hash")
    with Session(ops.api.rig.engine) as session:
        session.add(op)
        session.commit()
        session.refresh(op)
    snap = snapshot()
    snap["operation"] = op.to_api()
    return ops, snap


def test_pg_singleton_replacement_serializes_concurrent_new_cards(singleton_ops):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from llm_bawt.approvals.models import REQ_SUPERSEDED

    ops, snap = singleton_ops
    first = ops.card(snapshot=snap)
    start = Barrier(2)

    def submit():
        start.wait(timeout=20)
        return ops.card(snapshot=snap)

    with ThreadPoolExecutor(2) as pool:
        futures = [pool.submit(submit) for _ in range(2)]
        ids = [first, *(future.result(timeout=30) for future in futures)]
    rows = [ops.store.requests.get_request(rid) for rid in ids]
    assert sorted(row.status for row in rows) == [REQ_PENDING, REQ_SUPERSEDED, REQ_SUPERSEDED]
    assert ops.store.requests.count_requests(status=REQ_PENDING, user_id=USER) == 1
    assert ops.store.mcp.find_admittable_ops_requests() == []
    by_id = {row.id: row for row in rows}
    for row in rows:
        if row.status == REQ_SUPERSEDED:
            successor = json.loads(row.result_json)["superseded_by"]
            assert successor in by_id and successor != row.id
    # No cycle; every replaced card eventually points to the pending winner.
    for row in rows:
        seen = set()
        while row.status == REQ_SUPERSEDED:
            assert row.id not in seen
            seen.add(row.id)
            row = by_id[json.loads(row.result_json)["superseded_by"]]
        assert row.status == REQ_PENDING


def test_pg_new_singleton_card_racing_approval_never_reopens_the_old_card(singleton_ops):
    from concurrent.futures import ThreadPoolExecutor
    from threading import Barrier
    from llm_bawt.approvals.models import REQ_SUPERSEDED

    ops, snap = singleton_ops
    first = ops.card(snapshot=snap)
    start = Barrier(2)

    def approve():
        start.wait(timeout=20)
        return ops.store.requests.resolve_request(first, status=REQ_APPROVED, resolved_by="fixture-person")

    def replace():
        start.wait(timeout=20)
        return ops.card(snapshot=snap)

    with ThreadPoolExecutor(2) as pool:
        approval, replacement = pool.submit(approve), pool.submit(replace)
        approval.result(timeout=30)
        new = replacement.result(timeout=30)
    assert ops.store.requests.get_request(first).status in (REQ_SUPERSEDED, REQ_APPROVED)
    assert ops.store.requests.get_request(new).status == REQ_PENDING
    ops.store.requests.resolve_request(first, status=REQ_APPROVED)
    # First terminal decision is absorbing, regardless of the race's winner.
    old_status = ops.store.requests.get_request(first).status
    assert old_status in (REQ_SUPERSEDED, REQ_APPROVED)


def test_committed_supersession_projects_result_and_event_without_changing_decision(singleton_ops):
    import asyncio
    from llm_bawt.approvals.models import REQ_SUPERSEDED

    ops, snap = singleton_ops
    old_id = ops.card(snapshot=snap)
    new_id = ops.card(snapshot=snap)
    old = ops.store.requests.get_request(old_id)
    result, final = asyncio.run(approval_routes.resolve_mcp_card(
        ops.store, old, outcome="deny", message=old.resolution_message, resolved_by=old.resolved_by))
    assert (result["status"], final.status) == (REQ_SUPERSEDED, REQ_SUPERSEDED)
    assert result["result"]["superseded_by"] == new_id
    assert ops.store.mcp.find_admittable_ops_requests() == []
    assert [kind for kind, _ in ops.cards] == ["result"]
    assert ops.events[0][1]["status"] == REQ_SUPERSEDED
    assert ops.events[0][1]["result"]["superseded_by"] == new_id


@pytest.mark.parametrize("headers,code", [
    ({}, "turn_capability_required"),
    ({TASK_TURN_CONTEXT_HEADER: "forged"}, "turn_capability_invalid"),
])
def test_a_missing_or_forged_turn_capability_is_refused(ops, headers, code):
    request_id = ops.card()
    for response in (ops.resolve(HOLDER, request_id, headers=headers),
                     ops.listing(HOLDER, headers=headers)):
        assert response.status_code == 403 and _code(response) == code
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_a_card_that_is_not_an_ops_run_is_refused(ops):
    mcp_card = ops.card(tool="tasks_create", snapshot=None)
    harness = f"req-{uuid.uuid4().hex}"
    ops.store.requests.record_request(
        request_id=harness, bot_id=REQUESTER, user_id=USER, turn_id="turn-h", backend="claude-code",
        tool_name="Bash", tool_arguments={"command": "true"}, subject="true", grant_key="g",
        policy_id=None, severity="high", prompt="Run it?")
    assert ops.store.requests.get_request(harness).request_kind != KIND_MCP
    for request_id in (mcp_card, harness):
        response = ops.resolve(HOLDER, request_id)
        assert response.status_code == 409 and _code(response) == "not_ops_card"
        assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_an_operator_run_record_is_never_a_grant_holders_to_read_or_decide(ops):
    row, _ = ops.store.requests.record_orchestration_request(
        request_id="operator-run-fixture", bot_id=REQUESTER, user_id=USER, turn_id="turn-1",
        backend="bawthub-operator", tool_name="ops_operator_run", subject="fixture",
        tool_arguments={"operation": "fixture.restart"}, grant_key="g" * 64, severity="high",
        prompt="Run?", operations_snapshot=SNAPSHOT)
    assert _code(_get(ops, HOLDER, row.id)) == "not_found"
    assert _code(ops.resolve(HOLDER, row.id)) == "not_ops_card"
    assert ops.store.requests.get_request(row.id).status == REQ_PENDING


def test_cards_the_caller_cannot_see_are_not_found(ops):
    other_user = ops.card(user="fixture-other-user")
    hidden = ops.card(bot=BYSTANDER)
    _private(ops, BYSTANDER)
    for request_id in (other_user, hidden, "req-missing"):
        response = ops.resolve(HOLDER, request_id)
        assert response.status_code == 404 and _code(response) == "not_found"
    assert ops.store.requests.get_request(other_user).status == REQ_PENDING
    assert ops.store.requests.get_request(hidden).status == REQ_PENDING


@pytest.mark.parametrize("body", [
    {"decision": "approve", "reason": ""},
    {"decision": "cancel", "reason": "x"},
    {"decision": "approve", "reason": "x", "resolved_by": "operator"},
    {"decision": "approve", "reason": "x" * 1001},
])
def test_a_bad_body_changes_nothing(ops, body):
    request_id = ops.card()
    response = ops.api.client.post(f"/v1/ops-approvals/{request_id}/resolve", json=body,
                                   headers={TASK_TURN_CONTEXT_HEADER: f"turn:{HOLDER}"})
    assert 400 <= response.status_code < 500 and response.status_code != 404
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_an_already_resolved_card_reports_its_resolver(ops):
    request_id = ops.card()
    ops.store.requests.resolve_request(request_id, status=REQ_DENIED, resolved_by="fixture-person",
                              message="person said no", continuation_owner="server")
    response = ops.resolve(HOLDER, request_id)
    assert response.status_code == 409 and _code(response) == "already_resolved"
    detail = response.json()["detail"]
    assert (detail["status"], detail["resolved_by"], detail["resolved_by_bot"], detail["reason"]) == (
        REQ_DENIED, "fixture-person", None, "person said no")


def test_the_loser_of_a_race_gets_the_winners_decision(ops, monkeypatch):
    """A person resolves after the route read the card as pending, before its CAS."""
    request_id = ops.card()
    stale = ops.store.requests.get_request(request_id)
    real_get = ops.store.requests.get_request
    calls = []

    def get_request(rid):
        calls.append(rid)
        if len(calls) == 1:
            ops.store.requests.resolve_request(rid, status=REQ_DENIED, resolved_by="fixture-person",
                                      message="person first", continuation_owner="server")
            return stale
        return real_get(rid)

    monkeypatch.setattr(ops.store.requests, "get_request", get_request)
    response = ops.resolve(HOLDER, request_id)

    assert response.status_code == 409 and _code(response) == "already_resolved"
    detail = response.json()["detail"]
    assert (detail["status"], detail["resolved_by"], detail["resolved_by_bot"], detail["reason"]) == (
        REQ_DENIED, "fixture-person", None, "person first")
    row = real_get(request_id)
    assert (row.resolved_by, row.resolved_via, row.resolved_turn_id) == (
        "fixture-person", RESOLVED_VIA_USER, None)


# --- the person route and the derived field -----------------------------------


@pytest.mark.parametrize("resolver", ["bot:fixture-target", "BOT:fixture-target", " bot:x"])
def test_the_person_route_refuses_a_bot_resolver_name(ops, resolver):
    request_id = ops.card()
    response = ops.api.client.post(f"/v1/chat/approvals/{request_id}/resolve",
                                   json={"user_id": USER, "decision": "approve", "resolved_by": resolver})
    assert response.status_code == 400 and _code(response) == "reserved_resolver"
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_resolved_by_bot_comes_only_from_a_bot_grant_resolution(ops):
    request_id = ops.card()
    ops.store.requests.resolve_request(request_id, status=REQ_APPROVED, resolved_by="bot:fixture-target",
                              continuation_owner="server")
    row = ops.store.requests.get_request(request_id)
    assert row.resolved_via == RESOLVED_VIA_USER and row.resolved_by_bot is None
    assert row.to_api()["resolved_by_bot"] is None and row.to_api()["resolved_via"] == RESOLVED_VIA_USER


def test_history_tool_cards_name_the_bot_that_resolved_them(ops, monkeypatch):
    by_bot = ops.card()
    assert ops.resolve(HOLDER, by_bot, reason="fixture: safe restart").status_code == 200
    by_person = ops.card()
    ops.store.requests.resolve_request(by_person, status=REQ_APPROVED, resolved_by="bot:fixture-target",
                              continuation_owner="server")
    monkeypatch.setattr(turn_log_routes, "get_tool_approval_policy_store", lambda _config: ops.store)
    monkeypatch.setattr(turn_log_routes, "get_service", lambda: SimpleNamespace(config=None))
    calls = [{"approval_request_id": rid, "approval_status": "approved"} for rid in (by_bot, by_person)]
    calls.append({"approval_request_id": None, "approval_status": None})

    turn_log_routes._enrich_call_approvals(calls)

    assert calls[0] == {"approval_request_id": by_bot, "approval_status": "approved",
                        "approval_resolved_by_bot": HOLDER,
                        "approval_resolution_message": "fixture: safe restart"}
    assert "approval_resolved_by_bot" not in calls[1] and "approval_resolved_by_bot" not in calls[2]


# --- list -----------------------------------------------------------------------


def test_the_list_shows_resolvable_cards_masked_and_nothing_else(ops):
    shown = ops.card()
    ops.card(bot=HOLDER)                                     # own request
    ops.card(user="fixture-other-user")                      # another user's
    ops.card(tool="tasks_create", snapshot=None)             # not ops_run
    ops.card(snapshot={"operation": {"slug": "x"}})          # unreadable snapshot
    decided = ops.card()
    ops.store.requests.resolve_request(decided, status=REQ_DENIED, resolved_by="fixture-person",
                              continuation_owner="server")
    hidden = ops.card(bot=BYSTANDER)
    _private(ops, BYSTANDER)

    response = ops.listing(HOLDER)

    assert response.status_code == 200, response.text
    [card] = response.json()["data"]
    assert card["request_id"] == shown and hidden != shown
    assert {k: card[k] for k in ("requested_by", "severity", "operation", "title", "risk_level", "args")} == {
        "requested_by": REQUESTER, "severity": "high", "operation": "fixture.restart",
        "title": "Restart fixture", "risk_level": "medium",
        "args": {"service": "fixture-svc", "token": "***"}}
    assert SECRET not in response.text
    assert set(card) == {"request_id", "requested_by", "created_at", "severity", "operation",
                         "title", "risk_level", "args"}


def test_older_cards_the_caller_cannot_see_do_not_fill_the_page(ops, monkeypatch):
    monkeypatch.setattr(routes, "LIST_LIMIT", 2)
    ops.card(bot=HOLDER)                                     # own requests, oldest
    ops.card(bot=HOLDER)
    ops.card(bot=BYSTANDER)                                  # private requester
    ops.card(bot="fixture-unknown-bot")                      # not a known bot
    shown = ops.card()
    _private(ops, BYSTANDER)

    response = ops.listing(HOLDER)

    assert response.status_code == 200, response.text
    assert [c["request_id"] for c in response.json()["data"]] == [shown]


# --- exact-ID read (TASK-1661) ------------------------------------------------


def _get(ops, bot, request_id):
    return ops.api.client.get(f"/v1/ops-approvals/{request_id}",
                              headers={TASK_TURN_CONTEXT_HEADER: f"turn:{bot}"})


def test_a_card_past_the_listing_cap_is_readable_by_id(ops, monkeypatch):
    monkeypatch.setattr(routes, "LIST_LIMIT", 1)
    ops.card()
    newest = ops.card()
    assert newest not in ops.listing(HOLDER).text

    response = _get(ops, HOLDER, newest)

    assert response.status_code == 200, response.text
    body = response.json()
    assert (body["request_id"], body["status"], body["requested_by"]) == (newest, REQ_PENDING, REQUESTER)
    assert body["args"] == {"service": "fixture-svc", "token": "***"} and body["reason"] is None
    assert SECRET not in response.text


def test_an_ineligible_read_by_id_is_not_found(ops):
    other_user = ops.card(user="fixture-other-user")
    hidden = ops.card(bot=BYSTANDER)
    own = ops.card(bot=HOLDER)
    not_ops = ops.card(tool="tasks_create", snapshot=None)
    _private(ops, BYSTANDER)
    for request_id in (other_user, hidden, own, not_ops, "req-missing"):
        response = _get(ops, HOLDER, request_id)
        assert response.status_code == 404 and _code(response) == "not_found", request_id
    assert _get(ops, REQUESTER, ops.card()).status_code == 403   # no grant


def test_only_the_resolver_reads_its_reason(ops):
    request_id = ops.card()
    assert ops.resolve(HOLDER, request_id, reason="holder reason").status_code == 200
    assert ops.api.as_person(BYSTANDER).status_code == 200

    mine, theirs = _get(ops, HOLDER, request_id).json(), _get(ops, BYSTANDER, request_id).json()

    assert (mine["status"], mine["resolved_by_bot"], mine["reason"]) == (REQ_APPROVED, HOLDER, "holder reason")
    assert (theirs["status"], theirs["resolved_by_bot"], theirs["reason"]) == (REQ_APPROVED, HOLDER, None)


# --- TASK-1489: user-only (freeze) cards ----------------------------------------

FREEZE = "llm-bawt.freeze"


def _freeze_card(ops, via):
    if via == "snapshot":
        snap = {**SNAPSHOT, "operation": {**SNAPSHOT["operation"], "slug": FREEZE}}
        return ops.card(snapshot=snap)
    return ops.card(tool_arguments={"operation": FREEZE, "args": {}})


@pytest.mark.parametrize("via", ["snapshot", "arguments"])
def test_a_holder_can_neither_list_read_nor_resolve_a_freeze_card(ops, via):
    from llm_bawt.approvals.models import REQ_PENDING

    request_id = _freeze_card(ops, via)
    listed = ops.listing(HOLDER)
    assert listed.status_code == 200
    assert request_id not in listed.text
    read = ops.api.client.get(f"/v1/ops-approvals/{request_id}",
                              headers={TASK_TURN_CONTEXT_HEADER: f"turn:{HOLDER}"})
    assert read.status_code == 404
    response = ops.resolve(HOLDER, request_id)
    assert response.status_code == 404 and _code(response) == "not_found"
    assert ops.store.requests.get_request(request_id).status == REQ_PENDING


def test_the_requester_can_still_withdraw_its_freeze_card(ops):
    request_id = _freeze_card(ops, "arguments")
    assert _withdraw(ops, REQUESTER, request_id).status_code == 200


def test_a_holder_still_resolves_an_ordinary_card_beside_a_freeze_card(ops):
    _freeze_card(ops, "snapshot")
    request_id = ops.card()
    assert request_id in ops.listing(HOLDER).text
    assert ops.resolve(HOLDER, request_id).status_code == 200


def test_an_unknown_approval_id_is_not_found(ops):
    response = ops.api.client.get("/v1/ops-approvals/req-does-not-exist",
                                  headers={TASK_TURN_CONTEXT_HEADER: f"turn:{HOLDER}"})
    assert response.status_code == 404
