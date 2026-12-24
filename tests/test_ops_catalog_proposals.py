"""TASK-2630: bots propose ops catalog edits; a person applies a batch at once."""

import json

import pytest
from sqlmodel import create_engine
from sqlalchemy.pool import StaticPool

from llm_bawt.ops import catalog_proposals as cp
from llm_bawt.ops.store import OpsStore
from tests.ops_tables import create_ops_tables


@pytest.fixture
def store(monkeypatch):
    s = object.__new__(OpsStore)
    s.engine = create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)
    s.events = None
    create_ops_tables(s.engine)
    bots = {"vex"}

    def refuse(engine, actor):
        if not actor or actor in bots:
            raise PermissionError("a bot cannot decide catalog edits")
    monkeypatch.setattr(cp, "_refuse_bot", refuse)
    for slug in ("test.one", "test.two"):
        s.create_operation(dict(
            slug=slug, title=slug, description="d", enabled=True,
            command_script='{"action":"restart","container_name":"old-repo"}',
            args_schema_json='{"type":"object","additionalProperties":false,"properties":{}}',
            args_defaults_json="{}", timeout_seconds=60, max_output_bytes=1000, risk_level="low"),
            actor="seed")
    return s


def _edit(slug, version=1, name="new-repo"):
    return {"slug": slug, "expect_version": version,
            "changes": {"command_script": json.dumps({"action": "restart", "container_name": name}, separators=(",", ":"))}}


def test_batch_approves_with_one_decision_and_records_revisions(store):
    batch = cp.propose(store, items=[_edit("test.one"), _edit("test.two")],
                       reason="rename repo", proposed_by="vex")
    pending = cp.list_batches(store)
    assert [len(b["items"]) for b in pending] == [2]
    item = pending[0]["items"][0]
    assert item["before"] == {"command_script": '{"action":"restart","container_name":"old-repo"}'}
    out = cp.decide(store, batch_id=batch["batch_id"], decided_by="person", approve=True)
    assert out == {"batch_id": batch["batch_id"], "status": "approved",
                   "applied": {"test.one": 2, "test.two": 2}}
    for slug in ("test.one", "test.two"):
        row = store.get_operation_by_slug(slug)
        assert "new-repo" in row.command_script and row.updated_by == "person"
        revisions, total = store.list_revisions(slug)
        assert total == 2 and revisions[0].actor == "person"
    assert cp.list_batches(store) == []
    again = cp.decide(store, batch_id=batch["batch_id"], decided_by="other", approve=False)
    assert again == {"batch_id": batch["batch_id"], "status": "approved", "recorded": True}


def test_moved_operation_makes_whole_batch_stale(store):
    batch = cp.propose(store, items=[_edit("test.one"), _edit("test.two")],
                       reason="rename repo", proposed_by="vex")
    store.update_operation("test.two", {"title": "changed"}, actor="person")
    out = cp.decide(store, batch_id=batch["batch_id"], decided_by="person", approve=True)
    assert out["status"] == "stale" and out["moved"] == ["test.two"]
    assert "old-repo" in store.get_operation_by_slug("test.one").command_script
    assert cp.list_batches(store, status="stale")[0]["status"] == "stale"


def test_bot_cannot_decide_and_reject_applies_nothing(store):
    batch = cp.propose(store, items=[_edit("test.one")], reason="r", proposed_by="vex")
    with pytest.raises(PermissionError):
        cp.decide(store, batch_id=batch["batch_id"], decided_by="vex", approve=True)
    assert cp.decide(store, batch_id=batch["batch_id"], decided_by="person",
                     approve=False)["status"] == "rejected"
    assert store.get_operation_by_slug("test.one").version == 1


@pytest.mark.parametrize("item, message", [
    (_edit("test.one", version=3), "not 3"),
    ({"slug": "test.one", "expect_version": 1, "changes": {"slug": "x"}}, "not editable"),
    (_edit("test.one", name="old-repo"), "match the current"),
    ({"slug": "test.one", "expect_version": 1, "changes": {"timeout_seconds": 0}}, "timeout_seconds"),
    ({"slug": "test.one", "expect_version": 1, "changes": {"target_host": None}}, "cannot store"),
    (_edit("test.missing"), "no such operation"),
])
def test_invalid_proposals_are_refused(store, item, message):
    with pytest.raises(cp.ProposalError, match=message):
        cp.propose(store, items=[item], reason="r", proposed_by="vex")
    assert cp.list_batches(store) == []


def test_failure_mid_apply_applies_nothing_and_keeps_the_card_pending(store, monkeypatch):
    batch = cp.propose(store, items=[_edit("test.one"), _edit("test.two")],
                       reason="rename repo", proposed_by="vex")
    real = store.apply_update_in
    calls = []

    def flaky(session, row, clean, **kw):
        calls.append(row.slug)
        if len(calls) == 2:
            raise ValueError("interrupted")
        return real(session, row, clean, **kw)
    monkeypatch.setattr(store, "apply_update_in", flaky)
    with pytest.raises(cp.ProposalError, match="nothing applied"):
        cp.decide(store, batch_id=batch["batch_id"], decided_by="person", approve=True)
    assert [store.get_operation_by_slug(s).version for s in ("test.one", "test.two")] == [1, 1]
    assert store.list_revisions("test.one")[1] == 1
    assert cp.list_batches(store)[0]["status"] == "pending"
    monkeypatch.setattr(store, "apply_update_in", real)
    assert cp.decide(store, batch_id=batch["batch_id"], decided_by="person", approve=True)["status"] == "approved"


def test_edit_after_proposal_but_before_lock_is_stale_not_partial(store, monkeypatch):
    batch = cp.propose(store, items=[_edit("test.one"), _edit("test.two")],
                       reason="rename repo", proposed_by="vex")
    real = store._lock_operation

    def racing(session, slug):
        row = real(session, slug)
        if slug == "test.two":
            row.version += 1  # another writer got there first
        return row
    monkeypatch.setattr(store, "_lock_operation", racing)
    out = cp.decide(store, batch_id=batch["batch_id"], decided_by="person", approve=True)
    assert out["status"] == "stale" and out["moved"] == ["test.two"]
    monkeypatch.setattr(store, "_lock_operation", real)
    assert store.get_operation_by_slug("test.one").version == 1


# -- TASK-2719: a decision wakes the proposer -------------------------------------------

class _Deliveries:
    def __init__(self):
        self.rows = {}

    def enqueue(self, **kw):
        key = kw["idempotency_key"]
        duplicate = key in self.rows
        if not duplicate:
            self.rows[key] = type("Record", (), {"id": f"d{len(self.rows) + 1}", "kw": kw})()
        return self.rows[key], duplicate


def _sender(store, monkeypatch, tasks=None):
    from llm_bawt.ops import catalog_decision_wake as wake

    turn = type("TurnTask", (), {"turn_id": "turn-1", "task_ref": "TASK-9"})
    monkeypatch.setattr(wake, "resolve_turn_tasks",
                        lambda conn, turn_ids: [turn] if tasks is None and turn_ids == ["turn-1"] else [])
    deliveries, announced = _Deliveries(), []
    sender = wake.CatalogDecisionSender(store.engine, deliveries,
                                        on_enqueued=lambda record, dup: announced.append((record.id, dup)))
    return sender, deliveries, announced


@pytest.mark.parametrize("approve,status", [(True, "approved"), (False, "rejected")])
def test_decision_wakes_proposer_once_on_its_card(store, monkeypatch, approve, status):
    batch = cp.propose(store, items=[_edit("test.one")], reason="rename repo",
                       proposed_by="vex", proposer_turn_id="turn-1")["batch_id"]
    sender, deliveries, announced = _sender(store, monkeypatch)
    assert sender.deliver_due() == []  # pending: nobody to wake yet
    cp.decide(store, batch_id=batch, decided_by="person", approve=approve)
    assert sender.deliver_due() == [batch]
    (record,) = deliveries.rows.values()
    kw = record.kw
    assert kw["target_bot_id"] == "vex" and kw["task_id"] == "TASK-9"
    assert kw["idempotency_key"] == f"ops-catalog-decision:{batch}" and kw["on_gate"] == "hold"
    facts = json.loads(kw["message"].split("\n", 1)[1])
    assert facts["decision"] == status and facts["decided_by"] == "person"
    assert facts["operations"] == [{"slug": "test.one", "result_version": 2 if approve else None}]
    # Replay: the stamped batch is never sent again, and a crash before the
    # stamp re-reads the same delivery instead of sending a second.
    assert sender.deliver_due() == [] and announced == [("d1", False)]
    assert sender.deliver(batch) == "d1" and len(deliveries.rows) == 1


def test_old_decisions_and_unlinked_proposals_are_handled(store, monkeypatch):
    from datetime import datetime, timedelta, timezone

    batch = cp.propose(store, items=[_edit("test.one")], reason="r", proposed_by="vex")["batch_id"]
    cp.decide(store, batch_id=batch, decided_by="person", approve=False)
    sender, deliveries, _ = _sender(store, monkeypatch, tasks=[])
    # Decided long before this sender ran: not replayed.
    assert sender.deliver_due(now=datetime.now(timezone.utc) + timedelta(hours=2)) == []
    # No proposing turn: still woken, just without a card.
    assert sender.deliver_due() == [batch]
    assert next(iter(deliveries.rows.values())).kw["task_id"] is None
