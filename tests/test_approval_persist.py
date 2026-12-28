"""Tests for confirmed approval-request persistence (TASK-306 Section A).

Exercises ``ToolApprovalPolicyStore.requests.record_request`` against a real in-memory
SQLite engine — commit, idempotency, and the two hard-failure paths that now
raise ``ApprovalPersistError`` instead of silently returning ``None``.

No Redis, no live SDK turn, no HTTP. Skips cleanly if the llm_bawt package /
its deps aren't importable (i.e. when run outside the app container).

Runnable under pytest, or standalone: ``python tests/test_approval_persist.py``.
"""

from __future__ import annotations
from tests.support.turn_context import turn_context

try:
    from sqlmodel import Session, create_engine, select

    from llm_bawt.approvals.models import ApprovalPersistError, REQ_PENDING, ToolApprovalRequest
    from llm_bawt.approvals.policy_store import ToolApprovalPolicyStore
    from tests.approval_tables import create_approval_tables, unprepared_approval_store

    _OK = True
    _SKIP_REASON = ""
except Exception as exc:  # noqa: BLE001
    _OK = False
    _SKIP_REASON = f"llm_bawt deps unavailable ({exc}); run in app container"


def _store(*, with_tables: bool = True, engine_none: bool = False) -> "ToolApprovalPolicyStore":
    """Build a store with an isolated in-memory engine, bypassing __init__
    (which needs a Config + live DB credentials)."""
    store = unprepared_approval_store()
    if engine_none:
        return store
    # A fresh in-memory DB per store; StaticPool keeps it alive across sessions.
    from sqlalchemy.pool import StaticPool

    store.engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    if with_tables:
        create_approval_tables(store.engine)
    return store


def _req(**over):
    base = dict(
        request_id="tuid-1",
        bot_id="snark",
        user_id="operator",
        turn_id="turn-1",
        backend="claude-code",
        tool_name="make rebuild-prod",
        tool_arguments={"target": "prod"},
        subject="rebuild prod",
        grant_key="grant-1",
        policy_id="pol-1",
        severity="high",
        prompt="Approve rebuild?",
    )
    base.update(over)
    return base


def test_commit_returns_pending_row():
    store = _store()
    row = store.requests.record_request(**_req())
    assert row is not None
    assert row.id == "tuid-1"
    assert row.status == REQ_PENDING
    assert row.tool_name == "make rebuild-prod"
    # And it is actually durable in the DB, not just returned.
    with Session(store.engine) as s:
        found = s.exec(select(ToolApprovalRequest)).all()
    assert len(found) == 1
    assert found[0].id == "tuid-1"


def test_idempotent_on_request_id():
    store = _store()
    first = store.requests.record_request(**_req())
    # Same request_id, different incidental fields — must NOT insert a 2nd row
    # and must return the pre-existing record.
    second = store.requests.record_request(**_req(tool_name="something-else"))
    assert first.id == second.id == "tuid-1"
    assert second.tool_name == "make rebuild-prod"  # original preserved
    with Session(store.engine) as s:
        count = len(s.exec(select(ToolApprovalRequest)).all())
    assert count == 1


def test_a_decided_request_is_not_reused_by_another_turn():
    store = _store()
    store.requests.record_request(**_req())
    store.requests.resolve_request("tuid-1", status="approved", resolved_by="operator")
    # The same turn's event delivered twice is still the same request.
    assert store.requests.record_request(**_req()).status == "approved"
    try:
        store.requests.record_request(**_req(turn_id="turn-2"))
    except ApprovalPersistError as exc:
        assert "already decided" in str(exc)
    else:
        raise AssertionError("a decided request must not stand in for a new one")


def test_none_engine_raises():
    store = _store(engine_none=True)
    raised = False
    try:
        store.requests.record_request(**_req())
    except ApprovalPersistError as exc:
        raised = True
        assert "no DB engine" in str(exc)
    assert raised, "expected ApprovalPersistError when engine is None"


def test_insert_failure_raises():
    # Engine present but tables never created → the INSERT fails. The store must
    # surface ApprovalPersistError, NOT swallow it to None (the old bug).
    store = _store(with_tables=False)
    raised = False
    try:
        store.requests.record_request(**_req())
    except ApprovalPersistError as exc:
        raised = True
        assert "tuid-1" in str(exc)
    assert raised, "expected ApprovalPersistError when the insert fails"


def _record_mcp(store, words):
    from tests.test_approval_mcp_state import _mcp_req

    store.mcp.record_mcp_request(**_mcp_req(
        tool_arguments={"note": words}, subject=words, prompt=words))


def _record_orchestration(store, words):
    store.requests.record_orchestration_request(
        request_id="orch-1", bot_id="snark", user_id="operator", turn_id="turn-1",
        backend="server", tool_name="ops_run", tool_arguments={"note": words}, subject=words,
        grant_key="", severity="high", prompt=words)


def _record_harness(store, words):
    store.requests.record_request(**_req(tool_arguments={"note": words}, subject=words, prompt=words))


def test_a_failed_save_never_quotes_the_request(caplog):
    """TASK-4075: the driver error lists the values it couldn't write."""
    import traceback

    words = "plum-lantern"
    # The lookup still works; only the write fails, as a conflict or an outage.
    refusals = ("SELECT RAISE(FAIL, 'refused')", "INSERT INTO missing VALUES (1)")
    for record in (_record_harness, _record_mcp, _record_orchestration):
        for refusal in refusals:
            store = _store()
            with store.engine.begin() as conn:
                conn.exec_driver_sql("CREATE TRIGGER refuse BEFORE INSERT ON tool_approval_requests "
                                     f"BEGIN {refusal}; END")
            caplog.clear()
            told = ""
            try:
                record(store, words)
            except ApprovalPersistError as exc:
                told = "".join(traceback.format_exception(exc))
            assert "Error" in told and words not in told + caplog.text, (record.__name__, refusal)


def test_a_failed_save_reaches_the_user_without_the_request(monkeypatch, caplog):
    from types import SimpleNamespace

    from llm_bawt.service import turn_stream_publish

    monkeypatch.setattr(turn_stream_publish.time, "sleep", lambda _s: None)
    words, events = "plum-lantern", []
    publisher = turn_stream_publish.TurnStreamPublishMixin()
    publisher.ctx = turn_context(
        svc=SimpleNamespace(_tool_approval_policy_store=_store(with_tables=False)),
        request=SimpleNamespace(session_id=None), trigger_message_id="m1")
    publisher._publish_event_direct = events.append
    publisher._persist_publish_approval({
        "tool_use_id": "t1", "tool_name": "Bash", "arguments": {"command": words},
        "subject": words, "prompt": words})

    assert [event["_type"] for event in events] == ["tool_approval_persist_failed"]
    assert events[0]["tool_name"] == "Bash" and "OperationalError" in events[0]["detail"]
    failure = publisher.ctx.progress.approval_persist_failure
    assert words not in f"{events}{failure}{caplog.text}"


if __name__ == "__main__":
    import sys
    import traceback

    if not _OK:
        print(f"SKIP test_approval_persist: {_SKIP_REASON}")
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
