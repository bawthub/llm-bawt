"""Hermetic producer/outbox/dispatcher integration; no external services.

SQLite exercises transaction rollback and shared gates, not PostgreSQL locking.
The transport store shim persists receipts but never calls a bot or Redis.
"""
import asyncio
import json
from contextlib import nullcontext
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import event, text
from sqlmodel import Session

from llm_bawt.delivery.store import DeliveryRecord, InterBotDeliveryStore
from llm_bawt.delivery.preclaim import load_claim_head
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity
from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
from llm_bawt.delivery.prompt_capabilities import resolve_prompt_target
from llm_bawt.service.scheduled_prompts.delivery import CARD_CURRENT, PromptDeliveryWorker
from llm_bawt.service.scheduled_prompts.delivery_state import receipt
from llm_bawt.service.scheduled_prompts.models import PromptOccurrence, PromptSchedule
from llm_bawt.utils.prompt_timing import PromptTiming
from llm_bawt.service.scheduler import JobRun
from tests.scheduler_tables import create_schedule, create_scheduler_tables
from tests.sqlite_support import fast_sqlite_engine
from tests.turn_fakes import finished_turn
from tests.service_stub import ServiceStub

NOW = datetime.now(timezone.utc)
BOT = "disposable-schedule-bot"
OWNER = "test-owner"


class LocalDeliveryStore:
    """Only transport I/O is substituted; outbox and claim gates are real."""
    def __init__(self, engine):
        self.engine = engine
        self.calls = 0
        self.failure = None

    def get(self, delivery_id):
        with self.engine.connect() as conn:
            row = conn.execute(text("SELECT * FROM inter_bot_deliveries WHERE id=:id"),
                               {"id": delivery_id}).mappings().first()
            return DeliveryRecord.from_mapping(row) if row else None

    def enqueue(self, **kwargs):
        self.calls += 1
        self.last_task_id = kwargs.get("task_id")
        if self.failure == "before":
            raise RuntimeError("injected before enqueue")
        # System notices join the caller's transaction, as production enqueue
        # does; the schedule outbox keeps its own commit so the "after" fault
        # still models a committed enqueue.
        joined = kwargs.get("message_kind") and kwargs.get("connection") is not None
        with (nullcontext(kwargs["connection"]) if joined else self.engine.begin()) as conn:
            row = conn.execute(text("SELECT * FROM inter_bot_deliveries WHERE idempotency_key=:key"),
                               {"key": kwargs["idempotency_key"]}).mappings().first()
            if row:
                return DeliveryRecord.from_mapping(row), True
            delivery_id, message_id, turn_id = InterBotDeliveryStore.stable_ids()
            payload = dict(kwargs["payload"], user_message_id=message_id,
                           inter_bot_delivery_id=delivery_id, inter_bot_turn_id=turn_id,
                           inter_bot_bridge_request_id="req_delivery_" + delivery_id[9:])
            author = kwargs.get("author") or AuthorReference.bot(kwargs["sender_bot_id"])
            values = dict(id=delivery_id, sender=kwargs["sender_bot_id"],
                          author_type=author.entity_type, owner=author.entity_id, target=kwargs["target_bot_id"],
                          message=kwargs["message"], key=kwargs["idempotency_key"],
                          message_id=message_id, turn_id=turn_id,
                          payload=json.dumps(payload), meta=json.dumps(kwargs["metadata"]))
            conn.execute(text("""INSERT INTO inter_bot_deliveries
                (id,sender_bot_id,author_entity_type,author_entity_id,target_bot_id,message,
                 idempotency_key,user_message_id,turn_id,payload_json,metadata_json)
                VALUES (:id,:sender,:author_type,:owner,:target,:message,:key,:message_id,
                        :turn_id,:payload,:meta)"""), values)
            if joined:
                return DeliveryRecord.from_mapping(conn.execute(text(
                    "SELECT * FROM inter_bot_deliveries WHERE id=:id"), {"id": delivery_id}
                ).mappings().first()), False
        if self.failure == "after":
            raise RuntimeError("injected after committed enqueue")
        return self.get(delivery_id), False

    def payload(self, delivery_id):
        with self.engine.connect() as conn:
            return json.loads(conn.execute(text("SELECT payload_json FROM inter_bot_deliveries WHERE id=:id"),
                                           {"id": delivery_id}).scalar_one())

    def update(self, delivery_id, **fields):
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE inter_bot_deliveries SET " + ",".join(f"{k}=:{k}" for k in fields)
                              + " WHERE id=:id"), dict(fields, id=delivery_id))
        return self.get(delivery_id)

    def mark_transport_accepted(self, delivery_id, claim_token):
        self.update(delivery_id, transport_accepted_at=NOW.isoformat())
        return True

    def mark_delivered(self, delivery_id, claim_token, **kwargs):
        return self.update(delivery_id, status="DELIVERED", **kwargs)


@pytest.fixture
def rig(tmp_path, monkeypatch):
    import llm_bawt.bots as bots
    bot = bots.Bot(slug=BOT, name="Disposable", description="Test only", system_prompt="Test",
                   agent_backend="claude-code", harness="claude-code", default_model="first", endpoint_id=1)
    monkeypatch.setattr(bots.BotManager, "get_bot", lambda self, slug: bot if slug == BOT else None)
    # Use a dispatch-supported native path; catalog/transport stay entirely local.
    catalog = ModelCatalog([
        ModelEndpoint(i, ModelIdentity(i, name, "anthropic", name),
                      AccessPath(1, "anthropic-api", "anthropic", "anthropic-messages", None, "test"), name)
        for i, name in [(1, "first"), (2, "second")]
    ])
    config = SimpleNamespace(ensure_model_catalog=lambda: catalog)
    engine = fast_sqlite_engine(tmp_path / "delivery.db")
    create_scheduler_tables(engine)
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE sessions (id TEXT PRIMARY KEY, bot_id TEXT, user_id TEXT,
            status TEXT, started_at TEXT, ended_at TEXT, archived_at TEXT, session_metadata TEXT)"""))
        conn.execute(text("""CREATE TABLE turn_logs (id TEXT PRIMARY KEY, status TEXT, ended_at TEXT, error_text TEXT,
            response_text TEXT, assistant_message_id TEXT)"""))
        conn.execute(text("""CREATE TABLE inter_bot_deliveries (
            ordinal INTEGER PRIMARY KEY AUTOINCREMENT, id TEXT UNIQUE, sender_bot_id TEXT,
            author_entity_type TEXT, author_entity_id TEXT, target_bot_id TEXT, message TEXT,
            payload_json TEXT, metadata_json TEXT, user_message_id TEXT, turn_id TEXT,
            idempotency_key TEXT UNIQUE, status TEXT DEFAULT 'QUEUED', attempt_count INTEGER DEFAULT 0,
            max_attempts INTEGER DEFAULT 5, created_at TEXT DEFAULT CURRENT_TIMESTAMP,
            updated_at TEXT DEFAULT CURRENT_TIMESTAMP, available_at TEXT DEFAULT CURRENT_TIMESTAMP,
            transport_accepted_at TEXT, delivered_at TEXT, last_error TEXT, response_model TEXT, response_chars INTEGER,
            next_retry_at TEXT, claim_token TEXT, claim_owner TEXT, lease_expires_at TEXT,
            session_policy TEXT DEFAULT 'continue', lane TEXT DEFAULT 'normal',
            delivery_mode TEXT, batch_head_id TEXT, kind TEXT, target_turn_id TEXT)"""))
        conn.execute(text("INSERT INTO sessions(id,bot_id,user_id,status) VALUES ('personal',:bot,:owner,'active')"),
                     {"bot": BOT, "owner": OWNER})
    delivery = LocalDeliveryStore(engine)
    turns = {}
    service = ServiceStub(config=config, _turn_log_store=SimpleNamespace(get_turn=lambda turn_id, session=None: turns.get(turn_id)))
    dispatcher = SimpleNamespace(store=delivery, _emit=AsyncMock(), wake=lambda target: None)
    service.dispatcher = dispatcher
    worker = PromptDeliveryWorker(engine, service)
    yield SimpleNamespace(engine=engine, bot=bot, catalog=catalog, service=service,
                          worker=worker, dispatcher=dispatcher, delivery=delivery, turns=turns)
    engine.dispose()


def reserve(rig, *, clear=True, once=False, now=NOW, grace=3600, creator=None, task=None,
            task_owner=None, model="second", for_user=False, ring=False):
    timing = (PromptTiming(kind="once", once_at=now + timedelta(seconds=1)) if once else
              PromptTiming(kind="interval", interval_seconds=60, anchor_at=now + timedelta(seconds=1)))
    job = create_schedule(rig.engine, owner=OWNER, bot_id=BOT, name="Automation", prompt="Literal saved prompt",
                          now=now, timing=timing, clear_context=clear, creator_bot_id=creator, task_id=task,
                          task_owner_bot_id=task_owner, requested_model=model, misfire_grace_seconds=grace, for_user=for_user, ring=ring)
    run = rig.worker.store.reserve_due(now + timedelta(seconds=1))[0]
    return job, run


def enqueue(rig, run, now=NOW):
    prepared = rig.worker._prepare(run, now)
    return rig.worker._enqueue(run, prepared, rig.dispatcher, now)


def test_scheduled_task_identity_survives_snapshot_and_enqueue(rig):
    job, run = reserve(rig, task="TASK-2019")
    assert occurrence(rig, run).snapshot_json["task_id"] == "TASK-2019"
    # A later schedule edit cannot change an accepted occurrence's attribution.
    with Session(rig.engine) as session:
        row = session.get(PromptSchedule, job)
        row.task_id = "TASK-2020"
        session.add(row)
        session.commit()
    assert enqueue(rig, run) is not None
    assert rig.delivery.last_task_id == "TASK-2019"


@pytest.mark.parametrize("reason", ["Skipped: TASK-9 is completed", None])
def test_stale_wakeup_skips_at_fire_time_with_its_reason(rig, monkeypatch, reason):
    """TASK-2056: the sweep reads task state outside the locks and skips stale wake-ups."""
    from llm_bawt.service.scheduled_prompts import delivery as prompt_delivery

    seen = []

    def fake_reason(snapshot, kind):
        seen.append((snapshot["task_id"], kind))
        return reason

    monkeypatch.setattr(prompt_delivery, "wakeup_stale_reason", fake_reason)
    job, run = reserve(rig, once=True, creator=BOT, task="TASK-9")
    rig.worker._sweep(rig.dispatcher)
    row = occurrence(rig, run)
    assert seen == [("TASK-9", "scheduled")]
    if reason:
        assert (row.state, row.last_error, row.delivery_id) == ("skipped", reason, None)
        with Session(rig.engine) as session:
            assert session.get(JobRun, run).error_message == reason
        # TASK-2294: the creator is told, once, with the reason and its prompt.
        with rig.engine.connect() as conn:
            rows = conn.execute(text(
                "SELECT target_bot_id, sender_bot_id, message, idempotency_key"
                " FROM inter_bot_deliveries"
            )).mappings().all()
        assert len(rows) == 1
        notice = rows[0]
        assert (notice["target_bot_id"], notice["sender_bot_id"]) == (BOT, "system")
        assert rig.dispatcher.store.last_task_id == "TASK-9"
        assert notice["idempotency_key"] == f"wakeup-skipped:{run}"
        facts = json.loads(notice["message"].split("\n", 1)[1])
        assert facts["reason"] == reason and facts["prompt"] == "Literal saved prompt"
        rig.worker._sweep(rig.dispatcher)
        with rig.engine.connect() as conn:
            assert conn.execute(text("SELECT count(*) FROM inter_bot_deliveries")).scalar() == 1
    else:
        assert row.state == "queued" and row.delivery_id


def test_sweep_leaves_an_unchanged_queued_wakeup_alone(rig):
    """TASK-3912: a waiting wake-up is written, published and woken only when it changes."""
    _, run = reserve(rig, once=True)
    now = datetime.now(timezone.utc)
    with Session(rig.engine) as session:
        row = session.get(PromptOccurrence, run)
        row.snapshot_json = {**row.snapshot_json, "start_deadline": (now + timedelta(hours=1)).isoformat()}
        session.add(row)
        session.commit()
    assert len(rig.worker._sweep(rig.dispatcher)) == 1
    queued = occurrence(rig, run)
    assert queued.state == "queued"
    for _ in range(3):
        assert rig.worker._sweep(rig.dispatcher) == []
    assert occurrence(rig, run).updated_at == queued.updated_at

    rig.delivery.update(queued.delivery_id, status="DISPATCHING")
    assert [r.status for r in rig.worker._sweep(rig.dispatcher)] == ["DISPATCHING"]
    assert occurrence(rig, run).state == "running"
    assert rig.worker._sweep(rig.dispatcher) == []

    # Same occurrence state, new detail: a requeue's error is still recorded.
    rig.delivery.update(queued.delivery_id, last_error="bridge busy")
    assert len(rig.worker._sweep(rig.dispatcher)) == 1
    assert occurrence(rig, run).last_error == "bridge busy"


def test_sweep_still_skips_a_queued_wakeup_past_its_deadline(rig):
    _, run = reserve(rig, once=True)
    enqueue(rig, run)
    with Session(rig.engine) as session:
        row = session.get(PromptOccurrence, run)
        row.snapshot_json = {**row.snapshot_json, "start_deadline": "2020-01-01T00:00:00+00:00"}
        session.add(row)
        session.commit()
    rig.worker._sweep(rig.dispatcher)
    assert occurrence(rig, run).state == "skipped"


def test_reconcile_pages_reach_every_unfinished_wakeup(rig):
    runs = sorted(reserve(rig)[1] for _ in range(3))
    pages = [rig.worker._reconcile_page(limit=2) for _ in range(3)]
    assert pages == [runs[:2], runs[2:], runs[:2]]


def occurrence(rig, run):
    with Session(rig.engine) as session:
        return session.get(PromptOccurrence, run)


def failed_notices(rig):
    with rig.engine.connect() as conn:
        return conn.execute(text(
            "SELECT target_bot_id, sender_bot_id, message, idempotency_key FROM inter_bot_deliveries"
            " WHERE idempotency_key LIKE 'wakeup-failed:%' ORDER BY target_bot_id"
        )).mappings().all()


def end_wakeup(rig, run, record, outcome):
    """Drive one enqueued occurrence to a terminal state the way production does."""
    if outcome == "failed":
        rig.turns[record.turn_id] = SimpleNamespace(
            ended_at=NOW, status="error", error_text="Turn failed before start: " + "x" * 600,
            response_text="", model=None)
        rig.delivery.update(record.id, status="FAILED")
    elif outcome == "unknown":
        with rig.engine.begin() as conn:
            conn.execute(text("DELETE FROM inter_bot_deliveries WHERE id=:id"), {"id": record.id})
    elif outcome == "succeeded":
        rig.turns[record.turn_id] = SimpleNamespace(
            ended_at=NOW, status="ok", error_text=None, response_text="done", model="second")
        rig.delivery.update(record.id, status="DELIVERED", transport_accepted_at=NOW.isoformat())
    else:
        with Session(rig.engine) as session:
            row = session.get(JobRun, run)
            row.result_json = json.dumps({**receipt(row), "cancel_requested": True})
            session.add(row)
            session.commit()
    rig.worker._reconcile(run, NOW)
    assert occurrence(rig, run).state == outcome


@pytest.mark.parametrize("outcome", ["failed", "unknown"])
def test_failed_wakeup_notifies_its_bots_once_not_retried(rig, outcome):
    """TASK-2436: a failed wake-up wakes its bots now, not on some later turn."""
    _, run = reserve(rig, once=True, creator=BOT, task="TASK-9", task_owner="task-owner-bot")
    end_wakeup(rig, run, enqueue(rig, run), outcome)
    notices = failed_notices(rig)
    assert [(n["target_bot_id"], n["sender_bot_id"]) for n in notices] == [
        (BOT, "system"), ("task-owner-bot", "system")]
    assert {n["idempotency_key"] for n in notices} == {
        f"wakeup-failed:{run}:{BOT}", f"wakeup-failed:{run}:task-owner-bot"}
    head, facts = notices[0]["message"].split("\n", 1)[0], json.loads(notices[0]["message"].rsplit("\n", 1)[1])
    assert "not a retry" in head
    assert facts["state"] == outcome and facts["task_id"] == "TASK-9" and facts["retried"] is False
    assert facts["prompt_excerpt"] == "Literal saved prompt" and facts["occurrence_id"] == run
    assert len(facts["error"]) <= 300 and facts["error"]
    assert rig.delivery.last_task_id == "TASK-9"
    # Replayed reconcile and later sweeps neither resend nor re-enqueue the wake-up.
    rig.worker._reconcile(run, NOW)
    rig.worker._sweep(rig.dispatcher)
    assert len(failed_notices(rig)) == 2
    with rig.engine.connect() as conn:
        assert conn.execute(text(
            "SELECT count(*) FROM inter_bot_deliveries WHERE idempotency_key LIKE 'schedule:%'"
        )).scalar() == (0 if outcome == "unknown" else 1)


@pytest.mark.parametrize("outcome", ["succeeded", "cancelled"])
def test_succeeded_or_cancelled_wakeup_sends_no_failure_notice(rig, outcome):
    _, run = reserve(rig, once=True, creator=BOT, task="TASK-9", task_owner="task-owner-bot")
    end_wakeup(rig, run, enqueue(rig, run), outcome)
    assert failed_notices(rig) == []


def test_failed_user_schedule_sends_no_wakeup_notice(rig):
    """A schedule no bot created is not a bot's wake signal."""
    _, run = reserve(rig, once=True)
    end_wakeup(rig, run, enqueue(rig, run), "failed")
    assert failed_notices(rig) == []


def test_failure_before_enqueue_notifies(rig, monkeypatch):
    """A wake-up that fails during preparation is reported the same way."""
    import llm_bawt.bots as bots
    from llm_bawt.service.scheduled_prompts import delivery as prompt_delivery

    monkeypatch.setattr(prompt_delivery, "wakeup_stale_reason", lambda *a: None)
    _, run = reserve(rig, once=True, creator=BOT, task="TASK-9")
    monkeypatch.setattr(bots.BotManager, "get_bot", lambda *a: None)
    rig.worker._sweep(rig.dispatcher)
    assert occurrence(rig, run).state == "failed"
    assert [n["target_bot_id"] for n in failed_notices(rig)] == [BOT]


def test_notice_fault_still_records_the_failure(rig, monkeypatch):
    _, run = reserve(rig, once=True, creator=BOT, task="TASK-9")
    record = enqueue(rig, run)
    original = rig.delivery.enqueue

    def broken(**kwargs):
        if kwargs["idempotency_key"].startswith("wakeup-failed:"):
            raise RuntimeError("injected notice fault")
        return original(**kwargs)

    monkeypatch.setattr(rig.delivery, "enqueue", broken)
    end_wakeup(rig, run, record, "failed")
    assert failed_notices(rig) == []
    assert occurrence(rig, run).state == "failed"


def test_notices_are_sent_after_the_failure_commits(rig, monkeypatch):
    """Each notice is its own transaction, after the failure is durable.

    Enqueue holds the recipient's admission lock to commit; sending several
    inside one transaction could deadlock against a reciprocal failure.
    """
    _, run = reserve(rig, once=True, creator=BOT, task="TASK-9", task_owner="task-owner-bot")
    record = enqueue(rig, run)
    original = rig.delivery.enqueue
    seen = []

    def watched(**kwargs):
        if kwargs["idempotency_key"].startswith("wakeup-failed:"):
            seen.append((kwargs["target_bot_id"], kwargs.get("connection"),
                         occurrence(rig, run).state))
        return original(**kwargs)

    monkeypatch.setattr(rig.delivery, "enqueue", watched)
    end_wakeup(rig, run, record, "failed")
    assert seen == [(BOT, None, "failed"), ("task-owner-bot", None, "failed")]


def test_one_notice_fault_keeps_the_other_recipients(rig, monkeypatch):
    _, run = reserve(rig, once=True, creator=BOT, task="TASK-9", task_owner="task-owner-bot")
    record = enqueue(rig, run)
    original = rig.delivery.enqueue

    def broken(**kwargs):
        if kwargs["idempotency_key"] == f"wakeup-failed:{run}:{BOT}":
            raise RuntimeError("injected notice fault")
        return original(**kwargs)

    monkeypatch.setattr(rig.delivery, "enqueue", broken)
    end_wakeup(rig, run, record, "failed")
    assert [n["target_bot_id"] for n in failed_notices(rig)] == ["task-owner-bot"]


def mutate(rig, job, run, *, lifecycle=None, cancel=False):
    with Session(rig.engine) as session:
        if lifecycle:
            row = session.get(PromptSchedule, job)
            row.lifecycle = lifecycle
            session.add(row)
        if cancel:
            row = session.get(JobRun, run)
            row.result_json = json.dumps({**receipt(row), "cancel_requested": True})
            session.add(row)
        session.commit()


def test_validator_actual_catalog_default_explicit_and_harness(rig):
    assert resolve_prompt_target(rig.service, BOT, None, OWNER) == "first@anthropic-api"
    assert resolve_prompt_target(rig.service, BOT, "second", OWNER) == "second@anthropic-api"
    assert rig.bot.default_model == "first" and rig.bot.endpoint_id == 1
    with pytest.raises(ValueError, match="missing"):
        resolve_prompt_target(rig.service, "not-a-bot", None, OWNER)
    with pytest.raises(ValueError, match="Unknown model"):
        resolve_prompt_target(rig.service, BOT, "removed", OWNER)
    rig.bot.harness = "codex"
    with pytest.raises(ValueError, match="Disposable can't run reminders"):
        resolve_prompt_target(rig.service, BOT, None, OWNER)


@pytest.mark.parametrize("clear", [True, False])
def test_end_to_end_two_occurrences_sessions_model_authorship_and_completion(rig, clear):
    job, first = reserve(rig, clear=clear)
    first_record = enqueue(rig, first)
    first_session = occurrence(rig, first).session_id
    assert first_record.author == AuthorReference.user(OWNER)
    payload = rig.delivery.payload(first_record.id)
    assert payload["prefer_steer"] is False
    assert payload["model"] == "second@anthropic-api"
    assert payload["session_id"] == first_session != "personal"
    assert payload["messages"] == [{"role": "user", "content": "Literal saved prompt"}]
    # Real dispatcher drains the ordinary service generator; only inference is mocked.
    calls = []
    async def stream(request):
        calls.append(request)
        rig.turns[first_record.turn_id] = SimpleNamespace(ended_at=NOW, status="ok", error_text=None,
                                                        response_text="done", model=request.model)
        return finished_turn()
    rig.service.start_turn = stream
    dispatcher = object.__new__(InterBotDeliveryDispatcher)
    dispatcher.service, dispatcher.store, dispatcher._emit = rig.service, rig.delivery, AsyncMock()
    claimed = rig.delivery.update(first_record.id, status="DISPATCHING", claim_token="claim-test")
    asyncio.run(dispatcher._dispatch(claimed))
    rig.worker._reconcile(first, NOW + timedelta(seconds=10))
    assert len(calls) == 1 and occurrence(rig, first).state == "succeeded"
    second = rig.worker.store.reserve_due(NOW + timedelta(seconds=61))[0]
    second_record = enqueue(rig, second, NOW + timedelta(seconds=61))
    second_session = occurrence(rig, second).session_id
    assert (first_session != second_session) is clear
    assert first_record.id != second_record.id
    with rig.engine.connect() as conn:
        sessions = conn.execute(text("SELECT id,status FROM sessions")).all()
        assert ("personal", "active") in sessions
        assert all(status == "archived" for sid, status in sessions if sid != "personal")
    assert rig.bot.default_model == "first" and rig.bot.endpoint_id == 1


def finish_schedule_occurrence(rig, run, record, now):
    rig.turns[record.turn_id] = SimpleNamespace(
        ended_at=now, status="ok", error_text=None,
        response_text="done", model="second@anthropic-api",
    )
    rig.delivery.update(record.id, status="DELIVERED", transport_accepted_at=now.isoformat())
    rig.worker._reconcile(run, now)
    assert occurrence(rig, run).state == "succeeded"


@pytest.mark.parametrize("status", ["deleted", "active"])
def test_persistent_schedule_replaces_unavailable_session_and_reuses_replacement(rig, status):
    job, first = reserve(rig, clear=False)
    first_record = enqueue(rig, first)
    original_id = occurrence(rig, first).session_id
    finish_schedule_occurrence(rig, first, first_record, NOW + timedelta(seconds=10))
    with rig.engine.begin() as conn:
        if status == "active":
            # Model a user's activation without leaving two active threads.
            conn.execute(text("UPDATE sessions SET status='archived' WHERE id='personal'"))
        conn.execute(text("UPDATE sessions SET status=:status WHERE id=:id"),
                     {"status": status, "id": original_id})
        before = dict(conn.execute(text("SELECT * FROM sessions WHERE id=:id"),
                                   {"id": original_id}).mappings().one())
        personal_before = dict(conn.execute(text("SELECT * FROM sessions WHERE id='personal'"))
                               .mappings().one())

    second_time = NOW + timedelta(seconds=61)
    second = rig.worker.store.reserve_due(second_time)[0]
    second_record = enqueue(rig, second, second_time)
    replacement = occurrence(rig, second)
    assert replacement.session_id not in {original_id, "personal"}
    assert rig.delivery.payload(second_record.id)["session_id"] == replacement.session_id
    reason = replacement.snapshot_json["context_reset_reason"]
    assert reason and "replaced" in reason.lower()
    with Session(rig.engine) as session:
        assert session.get(PromptSchedule, job).dedicated_session_id == replacement.session_id
        assert receipt(session.get(JobRun, second))["context_reset_reason"] == reason
    with rig.engine.connect() as conn:
        assert dict(conn.execute(text("SELECT * FROM sessions WHERE id=:id"),
                                 {"id": original_id}).mappings().one()) == before
        assert dict(conn.execute(text("SELECT * FROM sessions WHERE id='personal'"))
                    .mappings().one()) == personal_before
        new_session = conn.execute(text("SELECT * FROM sessions WHERE id=:id"),
                                   {"id": replacement.session_id}).mappings().one()
        assert (new_session["bot_id"], new_session["user_id"], new_session["status"]) == (
            BOT, OWNER, "archived",
        )
        metadata = json.loads(new_session["session_metadata"])
        assert metadata["origin"] == "automation" and metadata["schedule_id"] == job
        assert metadata["prompt_scope"] == f"schedule:{job}:bot:{BOT}:owner:{OWNER}"

    finish_schedule_occurrence(rig, second, second_record, second_time + timedelta(seconds=10))
    # A new worker must recover the random replacement from the persisted schedule,
    # rather than returning to the unavailable deterministic session on each tick.
    rig.worker = PromptDeliveryWorker(rig.engine, rig.service)
    third_time = NOW + timedelta(seconds=121)
    third = rig.worker.store.reserve_due(third_time)[0]
    third_record = enqueue(rig, third, third_time)
    assert occurrence(rig, third).session_id == replacement.session_id
    assert rig.delivery.payload(third_record.id)["session_id"] == replacement.session_id
    assert "context_reset_reason" not in occurrence(rig, third).snapshot_json
    with Session(rig.engine) as session:
        assert session.get(PromptSchedule, job).dedicated_session_id == replacement.session_id
        assert "context_reset_reason" not in receipt(session.get(JobRun, third))
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sessions")).scalar_one() == 3


@pytest.mark.parametrize("status", ["deleted", "active"])
@pytest.mark.parametrize("fault", ["before", "after"])
def test_persistent_schedule_enqueue_retry_retains_original_session(rig, status, fault):
    job, run = reserve(rig, clear=False)
    prepared = rig.worker._prepare(run, NOW)
    original_id = occurrence(rig, run).session_id
    assert occurrence(rig, run).enqueue_attempts == 1
    rig.delivery.failure = fault
    with pytest.raises(RuntimeError, match="injected"):
        rig.worker._enqueue(run, prepared, rig.dispatcher, NOW)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET status=:status WHERE id=:id"),
                     {"status": status, "id": original_id})
        before = dict(conn.execute(text("SELECT * FROM sessions WHERE id=:id"),
                                   {"id": original_id}).mappings().one())

    rig.worker = PromptDeliveryWorker(rig.engine, rig.service)
    rig.delivery.failure = None
    retry_time = NOW + timedelta(seconds=2)
    retry = rig.worker._prepare(run, retry_time)
    assert retry == prepared
    assert occurrence(rig, run).enqueue_attempts == 2
    record = rig.worker._enqueue(run, retry, rig.dispatcher, retry_time)
    assert record is not None
    assert rig.delivery.payload(record.id)["session_id"] == original_id
    assert occurrence(rig, run).session_id == original_id
    assert "context_reset_reason" not in occurrence(rig, run).snapshot_json
    with Session(rig.engine) as session:
        assert session.get(PromptSchedule, job).dedicated_session_id == original_id
        assert "context_reset_reason" not in receipt(session.get(JobRun, run))
    with rig.engine.connect() as conn:
        assert dict(conn.execute(text("SELECT * FROM sessions WHERE id=:id"),
                                 {"id": original_id}).mappings().one()) == before
        assert conn.execute(text("SELECT count(*) FROM sessions")).scalar_one() == 2
        assert conn.execute(text("SELECT count(*) FROM inter_bot_deliveries")).scalar_one() == 1
    assert rig.delivery.calls == (1 if fault == "after" else 2)


def test_auto_schedule_target_switch_keeps_dedicated_sessions_scoped(rig, monkeypatch):
    import copy
    import llm_bawt.bots as bots
    from llm_bawt import route_dispatch_gate
    from llm_bawt.service import message_routing

    other_id = "disposable-schedule-bot-two"
    other_bot = copy.copy(rig.bot)
    other_bot.slug = other_id
    monkeypatch.setattr(bots.BotManager, "get_bot",
                        lambda self, slug: {BOT: rig.bot, other_id: other_bot}.get(slug))
    selected = [BOT]
    selections = []

    def preview(self, request, *, connection=None):
        selections.append(selected[0])
        assert request.user_id == OWNER and request.scope == "schedule"
        return {
            "selected_bot_id": selected[0], "reason": "Hermetic target selection",
            "candidates": [{"bot_id": bot_id, "last_message_at": None,
                            "available": True, "pending_routes": 0, "eligible": True}
                           for bot_id in (BOT, other_id)],
        }

    monkeypatch.setattr(message_routing.MessageRouter, "preview", preview)
    monkeypatch.setattr(route_dispatch_gate, "route_opted_in", lambda *args: True)
    job = create_schedule(
        rig.engine, owner=OWNER, bot_id=None, target_mode="auto", candidate_bot_ids=[BOT, other_id],
        name="Automatic automation", now=NOW, timing=PromptTiming(kind="interval", interval_seconds=60,
                                   anchor_at=NOW + timedelta(seconds=1)),
        clear_context=False, requested_model="second",
    )
    session_ids = []
    for index, target in enumerate((BOT, other_id, BOT)):
        selected[0] = target
        now = NOW + timedelta(seconds=1 + 60 * index)
        run = rig.worker.store.reserve_due(now)[0]
        record = enqueue(rig, run, now)
        row = occurrence(rig, run)
        session_ids.append(row.session_id)
        assert row.snapshot_json["bot_id"] == record.target_bot_id == target
        assert "context_reset_reason" not in row.snapshot_json
        assert rig.delivery.payload(record.id)["session_id"] == row.session_id
        with Session(rig.engine) as session:
            assert session.get(PromptSchedule, job).dedicated_session_id == row.session_id
        with rig.engine.connect() as conn:
            stored = conn.execute(text("SELECT * FROM sessions WHERE id=:id"),
                                  {"id": row.session_id}).mappings().one()
            assert (stored["bot_id"], stored["user_id"], stored["status"]) == (target, OWNER, "archived")
            assert json.loads(stored["session_metadata"])["prompt_scope"] == (
                f"schedule:{job}:bot:{target}:owner:{OWNER}:model:second@anthropic-api"
            )
        finish_schedule_occurrence(rig, run, record, now + timedelta(seconds=10))
    assert selections == [BOT, other_id, BOT]
    assert session_ids[0] != session_ids[1]
    assert session_ids[0] == session_ids[2]
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sessions")).scalar_one() == 3
        assert conn.execute(text("SELECT status FROM sessions WHERE id='personal'")).scalar_one() == "active"


@pytest.mark.parametrize("fault", ["before", "after"])
def test_restart_after_enqueue_fault_is_bounded_and_never_duplicates(rig, fault):
    job, run = reserve(rig, once=True, grace=60)
    prepared = rig.worker._prepare(run, NOW)
    rig.delivery.failure = fault
    with pytest.raises(RuntimeError, match="injected"):
        rig.worker._enqueue(run, prepared, rig.dispatcher, NOW)
    assert occurrence(rig, run).state == "pending"
    # Restart after the deadline. A committed delivery must be recovered FIRST;
    # an attempt that never committed is safely skipped without sending.
    rig.worker = PromptDeliveryWorker(rig.engine, rig.service)
    rig.delivery.failure = None
    prepared = rig.worker._prepare(run, NOW + timedelta(minutes=2))
    record = rig.worker._enqueue(run, prepared, rig.dispatcher, NOW + timedelta(minutes=2))
    if fault == "after":
        assert record and rig.delivery.calls == 1
        rig.worker._reconcile(run, NOW + timedelta(minutes=2))
    assert occurrence(rig, run).state == "skipped"
    with Session(rig.engine) as session:
        assert session.get(PromptSchedule, job).lifecycle == "completed"


@pytest.mark.parametrize("action, expected", [("pause", "cancelled"), ("cancel", "cancelled"), ("expire", "skipped")])
def test_claim_gate_linearizes_lifecycle_deadline_and_removes_reservation(rig, action, expected):
    job, run = reserve(rig, now=NOW - timedelta(minutes=2), grace=3600)
    record = enqueue(rig, run)
    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs(id,status) VALUES (:id,'reserved')"), {"id": record.turn_id})
    if action == "pause":
        mutate(rig, job, run, lifecycle="paused")
    elif action == "cancel":
        mutate(rig, job, run, cancel=True)
    else:
        with Session(rig.engine) as session:
            row = session.get(PromptOccurrence, run)
            row.snapshot_json = {**row.snapshot_json, "start_deadline": (NOW - timedelta(seconds=1)).isoformat()}
            session.add(row)
            session.commit()
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert occurrence(rig, run).state == expected
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM turn_logs")).scalar_one() == 0


def test_accepted_recovery_ignores_pause_and_deadline_never_blind_replays(rig):
    job, run = reserve(rig)
    record = enqueue(rig, run)
    rig.delivery.update(record.id, transport_accepted_at=NOW.isoformat())
    mutate(rig, job, run, lifecycle="paused", cancel=True)
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config)["id"] == record.id
    rig.worker._reconcile(run, NOW + timedelta(days=8))
    assert occurrence(rig, run).state == "running"
    rig.delivery.update(record.id, status="FAILED", last_error="outcome is ambiguous and was not replayed")
    rig.worker._reconcile(run, NOW + timedelta(days=8))
    assert occurrence(rig, run).state == "unknown"
    assert rig.worker._prepare(run, NOW) is None
    assert rig.delivery.calls == 1


def test_preclaim_disabled_model_and_thread_fail_closed(rig):
    job, run = reserve(rig)
    record = enqueue(rig, run)
    rig.service.config.ensure_model_catalog = lambda: ModelCatalog()
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert rig.delivery.get(record.id).status == "FAILED"
    assert occurrence(rig, run).state == "failed"


def test_valid_claim_reads_bound_model_and_nonactive_thread(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    rig.bot.endpoint_id = 1
    with rig.engine.begin() as conn:
        head = load_claim_head(conn, BOT, rig.service.config)
        assert head["id"] == record.id
        assert json.loads(head["payload_json"])["model"] == "second@anthropic-api"
    assert occurrence(rig, run).state == "queued"


def test_bot_created_wakeup_is_authored_by_its_creator_and_owned_by_the_user(rig):
    """TASK-1790: Snark's wake-up to a bot shows as Snark's, not the user's."""
    _, run = reserve(rig, creator="snark")
    record = enqueue(rig, run)
    assert record.author == AuthorReference.bot("snark")
    assert record.sender_bot_id.startswith("scheduler:")
    assert rig.delivery.payload(record.id)["user"] == OWNER
    assert record.metadata["prompt_schedule"]["owner_user_id"] == OWNER
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config)["id"] == record.id


@pytest.mark.parametrize("author", [AuthorReference.bot("snark"), AuthorReference.user("someone-else")])
def test_outbox_author_must_match_the_schedule_snapshot(rig, author):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    assert record.author == AuthorReference.user(OWNER)
    rig.delivery.update(record.id, author_entity_type=author.entity_type, author_entity_id=author.entity_id)
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config) is None
    failed = rig.delivery.get(record.id)
    assert failed.status == "FAILED" and "no matching immutable outbox" in failed.last_error


@pytest.mark.parametrize("status", ["active", "deleted"])
def test_changed_thread_cannot_be_claimed(rig, status):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET status=:status WHERE id=:id"),
                     {"status": status, "id": occurrence(rig, run).session_id})
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert rig.delivery.get(record.id).status == "FAILED"


def test_pending_removed_bot_is_terminal_without_enqueue(rig, monkeypatch):
    import llm_bawt.bots as bots
    _, run = reserve(rig)
    monkeypatch.setattr(bots.BotManager, "get_bot", lambda *a: None)
    assert rig.worker._prepare(run, NOW) is None
    assert occurrence(rig, run).state == "failed"
    assert rig.delivery.calls == 0


def test_claim_gate_rolls_back_cancellation_with_outer_transaction(rig):
    job, run = reserve(rig)
    record = enqueue(rig, run)
    mutate(rig, job, run, cancel=True)
    with pytest.raises(RuntimeError):
        with rig.engine.begin() as conn:
            assert load_claim_head(conn, BOT, rig.service.config) is None
            raise RuntimeError("claim transaction interrupted")
    assert rig.delivery.get(record.id).status == "QUEUED"
    assert occurrence(rig, run).state == "queued"


def test_pending_cancel_before_prepare_does_not_create_thread(rig):
    job, run = reserve(rig)
    mutate(rig, job, run, cancel=True)
    assert rig.worker._prepare(run, NOW) is None
    assert occurrence(rig, run).state == "cancelled"
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sessions")).scalar_one() == 1


def test_session_transaction_failure_rolls_back_preparation(rig):
    _, run = reserve(rig)
    def fail(_conn, _cursor, statement, _parameters, _context, _many):
        if statement.startswith("UPDATE prompt_occurrences"):
            raise RuntimeError("injected preparation commit")
    event.listen(rig.engine, "before_cursor_execute", fail)
    try:
        with pytest.raises(RuntimeError, match="injected"):
            rig.worker._prepare(run, NOW)
    finally:
        event.remove(rig.engine, "before_cursor_execute", fail)
    assert occurrence(rig, run).session_id is None
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM sessions")).scalar_one() == 1


def test_ordinary_callback_does_not_consult_prompt_tables(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    rig.delivery.update(record.id, metadata_json="{}")
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, None)["id"] == record.id


def test_missing_persisted_receipt_is_unknown_not_recreated(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    with rig.engine.begin() as conn:
        conn.execute(text("DELETE FROM inter_bot_deliveries WHERE id=:id"), {"id": record.id})
    rig.worker._reconcile(run, NOW)
    assert occurrence(rig, run).state == "unknown"
    assert rig.worker._prepare(run, NOW) is None


def test_prompt_seed_only_reads_automation_owner_instance(rig):
    from unittest.mock import Mock
    from llm_bawt.service.scheduled_prompts.execution import build_prompt_seed
    from llm_bawt.models.message import Message

    load = Mock()
    history = SimpleNamespace(load_history=load, build_context_payload=Mock(
        return_value=SimpleNamespace(seed_messages=[])))
    instance = SimpleNamespace(bot_id=BOT, resolved_model_alias="second@anthropic-api",
                               history_manager=history,
                               config_resolver=SimpleNamespace(resolve_scalar=lambda key:
                                   SimpleNamespace(value="inline+summaries" if key == "history_scope" else 3000)))
    rig.service.config.resolve_context_budget = lambda ref: (1000, 100, 900)
    rig.service._resolve_request_model = Mock(side_effect=AssertionError("Personal resolver"))
    rig.service._get_llm_bawt = Mock(side_effect=AssertionError("Personal owner cache"))
    binding = {"thread_session_id": "automation", "explicit_thread": True}
    assert build_prompt_seed(rig.service, instance, binding) == []
    load.assert_called_once_with(session_id="automation")
    history.build_context_payload.return_value.seed_messages = [Message(role="user", content="Only automation")]
    assert build_prompt_seed(rig.service, instance, binding)[0]["content"] == "Only automation"
    load.reset_mock()
    assert build_prompt_seed(rig.service, instance, {**binding, "thread_resume_id": "sdk-automation"}) is None
    load.assert_not_called()


def test_late_terminal_accepted_turn_cannot_be_reserved_again(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    rig.delivery.update(record.id, transport_accepted_at=NOW.isoformat())
    with rig.engine.begin() as conn:
        conn.execute(text("INSERT INTO turn_logs(id,status,ended_at) VALUES (:id,'ok',:ended)"),
                     {"id": record.turn_id, "ended": NOW.isoformat()})
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert rig.delivery.get(record.id).status == "DELIVERED"


def test_real_stream_coordinator_selects_isolated_prompt_instance(rig, monkeypatch):
    from unittest.mock import Mock
    from llm_bawt.service.background_service import BackgroundService
    from llm_bawt.service.schemas import ChatCompletionRequest
    import llm_bawt.service.chat_streaming as streaming
    from llm_bawt.service.scheduled_prompts import execution as prompt_execution
    from llm_bawt.service import stream_execution_selection
    from tests.turn_ending_fake import FakeTurnStore, install_fake_ending

    install_fake_ending(monkeypatch)
    _, run = reserve(rig)
    record = enqueue(rig, run)
    payload = rig.delivery.payload(record.id)
    # The real dispatcher injects the claim token after claiming the row;
    # model that trusted request instead of presenting an unfenced payload.
    rig.delivery.update(record.id, status="DISPATCHING", claim_token="claim-test")
    payload["inter_bot_claim_token"] = "claim-test"
    service = BackgroundService.__new__(BackgroundService)
    service.config = rig.service.config
    service.dispatcher = rig.dispatcher
    service._turn_log_store = FakeTurnStore(get_turn=rig.turns.get)
    service._resolve_request_model = Mock(side_effect=AssertionError("Personal model resolver used"))
    service._get_llm_bawt = Mock(side_effect=AssertionError("Personal cached instance used"))
    service._persist_turn_log = Mock(side_effect=FakeTurnStore.admit)
    service._maybe_summarize_on_new = Mock()
    service._maybe_rotate_agent_session = Mock()
    service._redis_subscriber = None
    rig.delivery.validate_claim = lambda **kwargs: True
    isolated = SimpleNamespace(
        bot=rig.bot, bot_id=BOT, user_id=OWNER,
        client=SimpleNamespace(model_definition={"type": "claude-code"}, _bot_config={}),
        history_manager=SimpleNamespace(_db_backend=SimpleNamespace(
            bot_id=BOT, user_id=OWNER, get_session=lambda sid: {"session_metadata": {}})),
    )
    monkeypatch.setattr(stream_execution_selection, "create_prompt_instance", lambda svc, req: (req.model, isolated))
    monkeypatch.setattr(prompt_execution, "build_prompt_seed", lambda *a: [])
    monkeypatch.setattr("llm_bawt.service.history_seed.maybe_build_session_seed", lambda *a, **kw: None)
    monkeypatch.setattr("llm_bawt.service.dependencies.get_service", lambda: service)
    monkeypatch.setattr("llm_bawt.task_turn_context.mint_task_turn_context", lambda **kw: "test-context")
    monkeypatch.setattr(streaming, "ToolEventCoordinator", lambda engine: None)
    monkeypatch.setattr(streaming, "prepare_stream_request_attachments", AsyncMock(
        return_value=("Literal saved prompt", None, None, None)))
    contexts, events = [], []
    class Worker:
        def __init__(self, context):
            self.context = context
            contexts.append(context)
        async def _publish_unified(self, event):
            events.append(event)
        def _stream_to_queue(self):
            self.context.loop.call_soon_threadsafe(self.context.chunk_queue.put_nowait, "done.")
            self.context.loop.call_soon_threadsafe(self.context.chunk_queue.put_nowait, None)
    monkeypatch.setattr(streaming, "TurnStreamWorker", Worker)
    class Presentations:
        def __init__(self, engine):
            pass
        def resolve_many_safe(self, authors):
            return {(a.entity_type, a.entity_id): a.to_dict() for a in authors}
    monkeypatch.setattr("llm_bawt.entity_presentation.EntityPresentationResolver", Presentations)
    async def collect():
        return [chunk async for chunk in service.chat_completion_stream(ChatCompletionRequest(**payload))]
    chunks = asyncio.run(collect())
    assert any("done." in chunk for chunk in chunks)
    assert contexts[0].llm_bawt is isolated
    assert contexts[0].model_alias == "second@anthropic-api"
    assert contexts[0].thread_binding["thread_session_id"] == payload["session_id"]
    assert contexts[0].thread_binding["explicit_thread"] is True
    service._turn_log_store.accept_session_binding.assert_called_once()
    binding = service._turn_log_store.accept_session_binding.call_args.kwargs
    assert binding["bot_id"] == BOT and binding["user_id"] == OWNER
    assert binding["session_id"] == payload["session_id"]
    assert binding["admission_claim"] is not None
    assert events[0]["session_id"] == payload["session_id"]
    assert events[0]["author"]["entity_type"] == "user"
    assert events[0]["author"]["entity_id"] == OWNER


def test_reconciling_reads_the_turn_on_the_connection_it_holds(rig):
    """TASK-4364: a second connection taken while holding one runs the pool dry."""
    _, run = reserve(rig)
    enqueue(rig, run)
    sessions = []
    rig.service._turn_log_store = SimpleNamespace(get_turn=lambda turn_id, session=None: sessions.append(session))
    rig.worker._unchanged(run, NOW)
    rig.worker._reconcile(run, NOW)
    assert len(sessions) == 2 and None not in sessions


def test_bare_delivery_success_is_not_inference_success(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    record = replace(record, status="DELIVERED", transport_accepted_at=NOW)
    assert rig.worker._delivery_state(None, record)[0] == "unknown"


def test_prompt_instance_uses_override_without_personal_model_or_client_mutation(rig, monkeypatch):
    from llm_bawt.clients.agent_backend_client import AgentBackendClient
    from llm_bawt.service.scheduled_prompts.execution import PromptLLMBawt, create_prompt_instance
    from llm_bawt.service.schemas import ChatCompletionRequest
    from llm_bawt.service.session_lifecycle.bridge_reset import BridgeSessionResetMixin
    import llm_bawt.core.initialization as initialization
    import copy

    config = rig.service.config
    config.resolve_model = lambda ref, harness=None, default=None: rig.catalog.resolve(ref, harness=harness)
    config.get_tool_format = lambda **kw: "none"
    config.model_copy = lambda **kw: copy.copy(config)
    monkeypatch.setattr(initialization, "get_model_lifecycle", lambda config: pytest.fail("Touched personal lifecycle"))
    monkeypatch.setattr(initialization, "RuntimeSettingsResolver", lambda **kw: SimpleNamespace())
    monkeypatch.setattr(initialization, "ConfigResolver", lambda **kw: SimpleNamespace())
    monkeypatch.setattr("llm_bawt.runtime_setting_resolution.resolve_global_runtime_setting", lambda *a, **k: 300)
    def client(self):
        value = AgentBackendClient.__new__(AgentBackendClient)
        value.model_definition = self.model_definition
        value._bot_config = {}
        return value
    monkeypatch.setattr(PromptLLMBawt, "_initialize_client", client)
    for name in ("_init_memory", "_init_search", "_init_home_assistant", "_init_newsapi", "_init_web_fetch", "_init_system_prompt"):
        monkeypatch.setattr(PromptLLMBawt, name, lambda *a: None)
    def history(self):
        self.history_manager = SimpleNamespace(_db_backend=SimpleNamespace(get_session=lambda sid: {
            "session_metadata": {"agent_session_keys": {"claude_code": "sdk-automation"}}
        }))
    monkeypatch.setattr(PromptLLMBawt, "_init_history", history)
    rig.service._session_model_overrides = {(BOT, OWNER): "personal-model"}
    request = ChatCompletionRequest(bot_id=BOT, user=OWNER, model="second@anthropic-api",
                                    session_id="automation", messages=[{"role": "user", "content": "Test"}])
    model, instance = create_prompt_instance(rig.service, request)
    assert model == "second@anthropic-api"
    assert instance.client._bot_config["model"] == "second"
    assert instance.client._bot_config["endpoint_id"] == 2
    assert instance.model_lifecycle is None
    assert instance.config is not config
    assert rig.service._session_model_overrides == {(BOT, OWNER): "personal-model"}
    assert rig.bot.default_model == "first" and rig.bot.endpoint_id == 1
    binder = BridgeSessionResetMixin()
    binder._turn_log_store = None
    binding = binder._bind_agent_thread(instance, request)
    assert binding["explicit_thread"] and binding["thread_session_id"] == "automation"
    assert binding["thread_resume_id"] == "sdk-automation"
    assert "thread_session_id" not in instance.client._bot_config


def test_automation_history_excludes_global_summaries_and_fails_closed():
    from unittest.mock import Mock
    from llm_bawt.models.message import Message
    from llm_bawt.service.scheduled_prompts.execution import PromptHistoryManager
    history = PromptHistoryManager.__new__(PromptHistoryManager)
    loader = Mock(return_value=[
        Message(role="summary", content="Personal secret", session_id="personal"),
        Message(role="user", content="Automation only", session_id="automation"),
        Message(role="summary", content="Own summary", session_id="automation"),
    ])
    history._db_backend = SimpleNamespace(load_session_scoped=loader)
    history.user_id = None
    history.load_history()
    loader.assert_not_called()
    assert history.messages == []
    # TASK-1774: an ownerless automation read is refused before any query.
    with pytest.raises(ValueError, match="requires its owner"):
        history.load_history(session_id="automation")
    loader.assert_not_called()
    history.user_id = OWNER
    history.load_history(session_id="automation")
    assert loader.call_args.kwargs["user_id"] == OWNER
    assert [message.content for message in history.messages] == ["Automation only", "Own summary"]
    loader.side_effect = RuntimeError("scoped read failed")
    with pytest.raises(RuntimeError, match="scoped read"):
        history.load_history(session_id="automation")
    assert history.messages == []


def test_inactive_session_identity_cannot_take_over_another_owner(rig):
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
    with rig.engine.begin() as conn:
        with pytest.raises(ValueError, match="owned thread"):
            PostgreSQLShortTermManager.create_inactive_session_row(
                conn, bot_id=BOT, user_id="another-owner", session_id="personal")


# ---- chat-bot targets (TASK-2817) ------------------------------------------

CHAT_REF = "second@openrouter-chat"


def as_chat_bot(rig):
    rig.bot.agent_backend = None
    rig.bot.harness = "chat"
    # Chat bots run chat-completions endpoints.
    catalog = ModelCatalog([
        ModelEndpoint(i, ModelIdentity(i, name, "openrouter", name),
                      AccessPath(2, "openrouter-chat", "openrouter", "chat-completions", None, "test"), name)
        for i, name in [(1, "first"), (2, "second")]
    ])
    rig.service.config.ensure_model_catalog = lambda: catalog


def session_count(rig):
    with rig.engine.begin() as conn:
        return conn.execute(text("SELECT count(*) FROM sessions")).scalar_one()


def test_chat_bot_schedule_runs_in_the_active_chat_without_an_automation_thread(rig):
    as_chat_bot(rig)
    _, run = reserve(rig)
    record = enqueue(rig, run)
    payload = rig.delivery.payload(record.id)
    assert payload["session_id"] is None
    assert payload["model"] == CHAT_REF
    assert payload["augment_memory"] is True
    assert record.metadata["prompt_schedule"]["execution"] == "chat"
    assert record.metadata["native_turn"] is True  # never replayed once started
    assert occurrence(rig, run).session_id is None
    assert session_count(rig) == 1  # only the personal thread; no automation row
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config)["id"] == record.id
    assert occurrence(rig, run).state == "queued"


def test_chat_schedule_fails_closed_when_the_bot_became_an_agent(rig):
    as_chat_bot(rig)
    _, run = reserve(rig)
    record = enqueue(rig, run)
    rig.bot.agent_backend = rig.bot.harness = "claude-code"
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert rig.delivery.get(record.id).status == "FAILED"
    assert "changed kind" in rig.delivery.get(record.id).last_error


def test_agent_schedule_fails_closed_when_the_bot_became_a_chat_bot(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    as_chat_bot(rig)
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert rig.delivery.get(record.id).status == "FAILED"


def test_chat_schedule_stream_selection_uses_the_ordinary_instance_with_its_bound_model(rig):
    from llm_bawt.service.schemas import ChatCompletionRequest
    from llm_bawt.service.stream_execution_selection import select_stream_execution

    as_chat_bot(rig)
    _, run = reserve(rig)
    record = enqueue(rig, run)
    payload = rig.delivery.payload(record.id)
    request = ChatCompletionRequest(**{k: v for k, v in payload.items()
                                       if k not in {"prefer_steer", "inter_bot_delivery_id"}},
                                    inter_bot_delivery_id=record.id)
    resolved, built = [], []
    rig.service._resolve_request_model = lambda model, bot, local: (resolved.append(model) or (model, []))
    instance_sentinel = object()
    rig.service._get_llm_bawt = lambda *args, **kwargs: (built.append((args, kwargs)) or instance_sentinel)
    model, warnings, instance, prompt_record = select_stream_execution(
        rig.service, request, BOT, local_mode=False)
    assert (model, warnings, instance, prompt_record) == (CHAT_REF, [], instance_sentinel, None)
    assert resolved == [CHAT_REF]
    # The ordinary cached instance, pinned past the user's model override.
    assert built == [((CHAT_REF, BOT, OWNER, False), {"pinned": True})]
    # A request that tries to pick a thread is not the immutable outbox.
    with pytest.raises(ValueError):
        select_stream_execution(rig.service, request.model_copy(update={"session_id": "personal"}),
                                BOT, local_mode=False)
    # A bound model the bot can no longer run never falls back to another.
    rig.service._resolve_request_model = lambda model, bot, local: ("first", ["fell back"])
    with pytest.raises(ValueError, match="bound model"):
        select_stream_execution(rig.service, request, BOT, local_mode=False)


def test_resolve_prompt_target_accepts_chat_bots_but_not_other_harnesses(rig):
    as_chat_bot(rig)
    assert resolve_prompt_target(rig.service, BOT, "second", OWNER) == CHAT_REF
    rig.bot.agent_backend = rig.bot.harness = "codex"
    with pytest.raises(ValueError, match="Disposable can't run reminders"):
        resolve_prompt_target(rig.service, BOT, None, OWNER)


def _route_card_to(rig, monkeypatch, session_id, seen):
    import llm_bawt.runtime_setting_resolution as rs
    import llm_bawt.service.task_session_route as route

    monkeypatch.setattr(rs, "resolve_global_runtime_setting",
                        lambda config, key: {"agent_compact_threshold": 200000,
                                             "agent_auto_new_percent": 80}[key])
    monkeypatch.setattr(route, "resolve_aliases", lambda conn, ref: ["TASK-7", "cuid7"])

    def choose(conn, delivery, **kw):
        seen.update(kw, task=delivery.task_ref)
        return session_id

    monkeypatch.setattr(route, "choose", choose)


def test_card_routed_wakeup_runs_in_the_active_card_session(rig, monkeypatch):
    # TASK-3261: a wake-up routed to the card's session may claim it while active.
    seen = {}
    _route_card_to(rig, monkeypatch, "personal", seen)
    _, run = reserve(rig, clear=False, task="TASK-7")
    record = enqueue(rig, run)
    assert seen["aliases"] == ["TASK-7", "cuid7"]
    assert occurrence(rig, run).session_id == "personal"
    assert occurrence(rig, run).snapshot_json["card_session"] is True
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config)["id"] == record.id


def test_card_wakeup_is_left_for_dispatch_to_route(rig, monkeypatch):
    # No model pin: a card wake-up is not pinned at prepare, so dispatch runs it
    # in the session current when it runs (codex r: a pin taken at prepare
    # undid a session switch the user made before the wake-up ran). A
    # model-pinned one with no warm card session keeps its own thread.
    _route_card_to(rig, monkeypatch, None, {})
    snapshot = {"task_id": "TASK-7", "bot_id": BOT, "owner_user_id": OWNER}
    with rig.engine.begin() as conn:
        assert rig.worker._card_session_for(conn, snapshot) == CARD_CURRENT
        assert rig.worker._card_session_for(conn, {**snapshot, "model": "second"},
                                            aliases=["TASK-7"]) is None


def test_unpinned_card_wakeup_enqueues_and_claims_without_a_thread(rig, monkeypatch):
    seen = {}
    _route_card_to(rig, monkeypatch, "personal", seen)
    _, run = reserve(rig, clear=False, task="TASK-7", model=None)
    record = enqueue(rig, run)
    assert seen == {}  # nothing chosen at prepare
    occ = occurrence(rig, run)
    assert occ.session_id is None
    assert occ.snapshot_json["card_session"] == CARD_CURRENT
    assert rig.dispatcher.store.payload(record.id)["session_id"] is None
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config)["id"] == record.id


def test_unpinned_card_wakeup_runs_as_an_ordinary_turn(rig, monkeypatch):
    # Live regression: every unpinned card wake-up failed at stream selection
    # with "requires its explicit thread". It runs as an ordinary agent turn
    # (no automation instance), so bind routes it to the current session.
    from llm_bawt.service.schemas import ChatCompletionRequest
    from llm_bawt.service.stream_execution_selection import select_stream_execution

    _route_card_to(rig, monkeypatch, "personal", {})
    _, run = reserve(rig, clear=False, task="TASK-7", model=None)
    record = enqueue(rig, run)
    assert rig.delivery.get(record.id).metadata["prompt_schedule"]["card_session"] == CARD_CURRENT
    payload = rig.delivery.payload(record.id)
    request = ChatCompletionRequest(**{k: v for k, v in payload.items()
                                       if k not in {"prefer_steer", "inter_bot_delivery_id"}},
                                    inter_bot_delivery_id=record.id)
    # codex r1: the ordinary resolver warns on a valid canonical ref (it
    # compares against the backend alias); the validated ref is used instead.
    def no_ordinary_resolve(*_args, **_kwargs):
        raise AssertionError("ordinary model resolution must not run")

    rig.service._resolve_request_model = no_ordinary_resolve
    built, sentinel = [], object()
    rig.service._get_llm_bawt = lambda *args, **kwargs: (built.append((args, kwargs)) or sentinel)
    model, warnings, instance, prompt_record = select_stream_execution(
        rig.service, request, BOT, local_mode=False)
    assert (model, warnings, instance, prompt_record) == (payload["model"], [], sentinel, None)
    # Pinned: the user's pending model switch is neither used nor consumed.
    assert built == [((payload["model"], BOT, OWNER, False), {"pinned": True})]
    with pytest.raises(ValueError):
        select_stream_execution(rig.service, request.model_copy(update={"session_id": "personal"}),
                                BOT, local_mode=False)


def test_unrouted_wakeup_still_refuses_an_active_thread(rig):
    _, run = reserve(rig)
    record = enqueue(rig, run)
    occ = occurrence(rig, run)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET status='active' WHERE id=:id"), {"id": occ.session_id})
    with rig.engine.begin() as conn:
        assert load_claim_head(conn, BOT, rig.service.config) is None
    assert rig.delivery.get(record.id).status == "FAILED"


def test_card_wakeup_uses_the_bound_models_compact_threshold(rig, monkeypatch):
    import llm_bawt.runtime_setting_resolution as rs

    monkeypatch.setattr(rs, "resolve_global_runtime_setting",
                        lambda config, key: {"agent_compact_threshold": 200000,
                                             "agent_auto_new_percent": 80}[key])
    rig.service.config.resolve_model = lambda model, **_: (
        {"compact_threshold": 100000} if model == "small" else {})
    assert rig.worker._compact_threshold(BOT, "small") == 100000
    assert rig.worker._compact_threshold(BOT, "other") == 200000
