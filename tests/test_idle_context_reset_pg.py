"""Private PostgreSQL acceptance for pointer selection and ONE scheduler run.

Reset execution is tested through the shared lifecycle, not through a second
scheduler-owned rotation implementation. Snapshot regressions remain in
``test_turn_context_snapshot_pg.py``.
"""
from __future__ import annotations

import asyncio
import json
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import event, text
from sqlmodel import Session, select

from llm_bawt.service.jobs.idle_context_candidates import IdleContextCandidates
from llm_bawt.service.jobs.idle_context_reset import IdleContextResetJob
from llm_bawt.service.scheduler import JobRun, JobScheduler, JobStatus, JobType, ScheduledJob
from llm_bawt.service.session_lifecycle.intent import NewSessionResult, Outcome, Stage

from llm_bawt.service.session_lifecycle.lifecycle import NewSessionLifecycle
from tests.bot_tag_fixtures import PRIVATE_MODES, clear_tags, make_private, tag
from tests.delivery_support import fail_queued
from tests.session_lifecycle_pg_fixtures import scheduled_intent

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def select_one(rig):
    return IdleContextCandidates(rig.engine).read(rig.bot)[0]


def schedule(rig, *, enabled=True, wildcard=False):
    job = ScheduledJob(job_type=JobType.IDLE_CONTEXT_RESET,
                       bot_id="*" if wildcard else rig.bot,
                       enabled=enabled, interval_minutes=5)
    rig.jobs.append(job.id)
    with Session(rig.engine) as session:
        session.add(job)
        session.commit()
        session.refresh(job)
        session.expunge(job)
    return job


def completed(rig):
    return NewSessionResult(outcome=Outcome.COMPLETED, stage=Stage.RECEIPT,
                            old_session_id=rig.session_id, new_session_id="successor",
                            receipt_message_id="persisted-receipt", delivery_id="delivery")


def inject_lifecycle(monkeypatch, lifecycle):
    monkeypatch.setattr("llm_bawt.service.jobs.idle_context_reset.IdleContextResetJob",
                        lambda *args, **kwargs: IdleContextResetJob(*args, lifecycle=lifecycle, **kwargs))


def test_one_pointer_not_one_session_per_user(rig):
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET status='archived' WHERE id=:id"), {"id": rig.session_id})
        for index in range(40):
            conn.execute(text("""
                INSERT INTO sessions (id, bot_id, user_id, status, started_at)
                VALUES (:id, :bot, :user, 'active', now())
            """), {"id": str(uuid.uuid4()), "bot": rig.bot, "user": f"other-{index}"})
    rows = IdleContextCandidates(rig.engine).read(rig.bot)
    assert len(rows) == 1
    assert rows[0]["session_id"] == rig.session_id
    assert rows[0]["user_id"] == rig.user
    assert rows[0]["usage_turn_id"] == rig.turn_id
    assert IdleContextCandidates.skip_reason(rows[0], now=rig.now) is None


@pytest.mark.parametrize("kind,mode", [*(("private", m) for m in PRIVATE_MODES), ("inactive", None)])
def test_private_and_inactive_bots_are_never_candidates(rig, kind, mode):
    assert select_one(rig)["session_id"] == rig.session_id  # the control
    with rig.engine.begin() as conn:
        if kind == "private":
            make_private(conn, rig.bot, mode)
        else:
            tag(conn, rig.bot, kind)
    try:
        candidates = IdleContextCandidates(rig.engine)
        assert candidates.read(rig.bot) == []
        assert rig.bot not in {row["bot_id"] for row in candidates.read("*")}
        with rig.engine.begin() as conn:
            assert NewSessionLifecycle.scheduled_skip_reason(conn, scheduled_intent(rig)) == f"{kind} bot"
    finally:
        with rig.engine.begin() as conn:
            clear_tags(conn, rig.bot)


def test_null_pointer_does_not_fall_back_to_active_session(rig):
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE bot_profiles SET last_session_id=NULL WHERE slug=:bot"), {"bot": rig.bot})
    row = select_one(rig)
    assert row["session_id"] is None
    assert IdleContextCandidates.skip_reason(row, now=rig.now) == "no valid accepted session"


def test_deleted_session_fails_closed(rig):
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE sessions SET status='deleted' WHERE id=:id"), {"id": rig.session_id})
    assert select_one(rig)["session_id"] is None


def test_synthetic_protected_bot_excluded_before_session_scan(rig):
    selector = IdleContextCandidates(rig.engine, protected_bot_ids=[rig.bot.upper()])
    assert selector.read("*") == []
    with rig.engine.connect() as conn:
        assert selector.read_one(conn, rig.bot) is None


def test_connection_recheck_uses_callers_uncommitted_pointer(rig):
    selector = IdleContextCandidates(rig.engine)
    with rig.engine.connect() as conn:
        tx = conn.begin()
        conn.execute(text("UPDATE bot_profiles SET last_session_id=NULL WHERE slug=:bot"), {"bot": rig.bot})
        assert selector.read_one(conn, rig.bot)["session_id"] is None
        tx.rollback()
    assert select_one(rig)["session_id"] == rig.session_id


def test_newer_unlinked_work_invalidates_old_measurement(rig):
    with rig.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, ended_at, path, stream,
                bot_id, user_id, status, user_prompt, response_text)
            VALUES (:id, now(), now(), '/test', false, :bot,
                'another-owner', 'error', '', '')
        """), {"id": f"turn-{uuid.uuid4().hex}", "bot": rig.bot})
    row = select_one(rig)
    assert row["usage_turn_id"] == rig.turn_id
    assert IdleContextCandidates.skip_reason(row, now=rig.now) == "newer bot activity invalidated measurement"


def test_selector_performs_one_read_and_no_mutations(rig):
    statements = []
    def capture(conn, cursor, statement, parameters, context, executemany):
        statements.append(statement)
    event.listen(rig.engine, "before_cursor_execute", capture)
    try:
        assert select_one(rig)["session_id"] == rig.session_id
    finally:
        event.remove(rig.engine, "before_cursor_execute", capture)
    assert len(statements) == 1
    assert statements[0].lstrip().startswith("WITH targets AS MATERIALIZED")


def test_scheduler_owns_one_run_with_real_duration_and_result(rig, monkeypatch):
    lifecycle = SimpleNamespace(submit=AsyncMock(return_value=completed(rig)))
    inject_lifecycle(monkeypatch, lifecycle)
    job = schedule(rig, wildcard=True)
    scheduler = JobScheduler(rig.engine, SimpleNamespace(config=rig.config))
    asyncio.run(scheduler._execute_job(job))
    with Session(rig.engine) as session:
        runs = session.exec(select(JobRun).where(JobRun.job_id == job.id)).all()
        assert len(runs) == 1 and runs[0].bot_id == "*"
        run = runs[0]
        assert run.status is JobStatus.SUCCESS
        assert run.finished_at >= run.started_at and run.duration_ms >= 0
        result = json.loads(run.result_json)
        assert result["reset"] == 1
        assert result["bots"][rig.bot]["receipt_message_id"] == "persisted-receipt"
        intent = lifecycle.submit.call_args.args[0]
        assert intent.run_id == run.id and intent.job_id == job.id
        assert intent.user_id == rig.user and intent.author.entity_id == "system"
        current = session.get(ScheduledJob, job.id)
        assert current.next_run_at - current.last_run_at == timedelta(minutes=5)
    # The mocked handler didn't rotate: the scheduler must not do it itself.
    assert select_one(rig)["session_id"] == rig.session_id


def test_concurrent_due_checks_claim_only_one_occurrence(rig, monkeypatch):
    lifecycle = SimpleNamespace(submit=AsyncMock(return_value=completed(rig)))
    inject_lifecycle(monkeypatch, lifecycle)
    job = schedule(rig)
    def execute():
        scheduler = JobScheduler(rig.engine, SimpleNamespace(config=rig.config))
        asyncio.run(scheduler._execute_job(job))
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(execute) for _ in range(2)]
        for future in futures:
            future.result(timeout=20)
    lifecycle.submit.assert_awaited_once()
    with Session(rig.engine) as session:
        assert len(session.exec(select(JobRun).where(JobRun.job_id == job.id)).all()) == 1


def test_disabled_job_cannot_be_run_from_stale_due_list(rig, monkeypatch):
    lifecycle = SimpleNamespace(submit=AsyncMock(return_value=completed(rig)))
    inject_lifecycle(monkeypatch, lifecycle)
    job = schedule(rig, enabled=False)
    asyncio.run(JobScheduler(rig.engine, SimpleNamespace(config=rig.config))._execute_job(job))
    lifecycle.submit.assert_not_awaited()
    with Session(rig.engine) as session:
        assert session.exec(select(JobRun).where(JobRun.job_id == job.id)).all() == []


@pytest.mark.parametrize("outcome,expected", [(Outcome.AMBIGUOUS, JobStatus.FAILED),
                                             (Outcome.FAILED, JobStatus.FAILED),
                                             (Outcome.SKIPPED, JobStatus.SKIPPED)])
def test_scheduler_does_not_label_unconfirmed_resets_successful(rig, monkeypatch, outcome, expected):
    lifecycle = SimpleNamespace(submit=AsyncMock(return_value=NewSessionResult(
        outcome=outcome, stage=Stage.RECEIPT, detail="unconfirmed or skipped",
    )))
    inject_lifecycle(monkeypatch, lifecycle)
    job = schedule(rig)
    asyncio.run(JobScheduler(rig.engine, SimpleNamespace(config=rig.config))._execute_job(job))
    with Session(rig.engine) as session:
        run = session.exec(select(JobRun).where(JobRun.job_id == job.id)).one()
        assert run.status is expected
        assert json.loads(run.result_json)["reset"] == 0


@pytest.mark.parametrize("lifecycle_backend", ["claude-code", "codex"], indirect=True)
def test_real_submission_is_literal_system_command_and_keyed_retry(rig, real_lifecycle):
    first = asyncio.run(real_lifecycle.submit(scheduled_intent(rig), timeout_seconds=0))
    second = asyncio.run(real_lifecycle.submit(scheduled_intent(rig, run_id="next-run"), timeout_seconds=0))
    assert first.outcome is Outcome.AMBIGUOUS and second.outcome is Outcome.AMBIGUOUS
    assert first.delivery_id == second.delivery_id
    record = real_lifecycle.store.get(first.delivery_id)
    assert record.message == "/new"
    assert record.author_entity_type == "bot" and record.author_entity_id == "system"
    with rig.engine.connect() as conn:
        payload = conn.execute(text("SELECT payload_json FROM inter_bot_deliveries WHERE id=:id"),
                               {"id": record.id}).scalar_one()
        assert payload["messages"] == [{"role": "user", "content": "/new"}]
        assert payload["user"] == rig.user
        assert conn.execute(text("SELECT COUNT(*) FROM inter_bot_deliveries WHERE target_bot_id=:bot"),
                            {"bot": rig.bot}).scalar_one() == 1
        assert conn.execute(text("SELECT COUNT(*) FROM sessions WHERE bot_id=:bot"),
                            {"bot": rig.bot}).scalar_one() == 1


@pytest.mark.parametrize("change", ["pointer", "usage", "estimate", "new_work", "queued_work"])
@pytest.mark.parametrize("lifecycle_backend", ["claude-code", "codex"], indirect=True)
def test_real_claim_skips_stale_scheduled_intent_without_reset(rig, real_lifecycle, change):
    intent = scheduled_intent(rig)
    first = asyncio.run(real_lifecycle.submit(intent, timeout_seconds=0))
    assert first.delivery_id
    with rig.engine.begin() as conn:
        if change == "pointer":
            conn.execute(text("UPDATE bot_profiles SET last_session_id=NULL WHERE slug=:bot"), {"bot": rig.bot})
        elif change == "usage":
            conn.execute(text("UPDATE turn_logs SET token_usage_json=:usage WHERE id=:id"),
                         {"id": rig.turn_id, "usage": '{"resident_tokens":1000}'})
        elif change == "estimate":
            conn.execute(text("UPDATE turn_logs SET token_usage_json=:usage WHERE id=:id"),
                         {"id": rig.turn_id, "usage": json.dumps({
                             "resident_tokens": 200_000, "input_tokens": 200_000,
                             "context_window": 250_000, "usage_status": "estimated",
                         })})
        elif change == "new_work":
            conn.execute(text("""
                INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id,
                    status, user_prompt, response_text)
                VALUES (:id, now(), '/test', true, :bot, :user, 'reserved', '', '')
            """), {"id": f"new-{uuid.uuid4().hex}", "bot": rig.bot, "user": rig.user})
    if change == "queued_work":
        real_lifecycle.store.enqueue(sender_bot_id="test-sender", target_bot_id=rig.bot,
                                     message="later work", payload={"user": rig.user,
                                     "messages": [{"role": "user", "content": "later work"}]})
    assert real_lifecycle.store.claim_next(rig.bot, claim_owner="fixture", steer_capable=False) is None
    observed = asyncio.run(real_lifecycle.submit(intent, timeout_seconds=0))
    assert observed.outcome is Outcome.SKIPPED
    assert real_lifecycle.store.get(first.delivery_id).status == "FAILED"
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM sessions WHERE bot_id=:bot"),
                            {"bot": rig.bot}).scalar_one() == 1
        assert conn.execute(text("SELECT COUNT(*) FROM turn_logs WHERE id=:id"),
                            {"id": first.turn_id}).scalar_one() == 0


def test_a_stale_reset_requeued_after_its_lease_ends_its_reserved_turn(rig, real_lifecycle):
    """TASK-4168: left reserved, that turn made the bot look busy and held its queue."""
    store = real_lifecycle.store
    asyncio.run(real_lifecycle.submit(scheduled_intent(rig), timeout_seconds=0))
    claim = store.claim_next(rig.bot, claim_owner="gone", steer_capable=False)
    with rig.engine.begin() as conn:
        conn.execute(text("UPDATE inter_bot_deliveries SET lease_expires_at=now()-interval '1 second' WHERE id=:id"),
                     {"id": claim.id})
        conn.execute(text("UPDATE bot_profiles SET last_session_id=NULL WHERE slug=:bot"), {"bot": rig.bot})
    store.recover_expired()
    with rig.engine.connect() as conn:
        status = "SELECT status, ended_at IS NOT NULL FROM turn_logs WHERE id=:id"
        assert tuple(conn.execute(text(status), {"id": claim.turn_id}).one()) == ("reserved", False)
    assert store.claim_next(rig.bot, claim_owner="next", steer_capable=False) is None
    assert store.get(claim.id).status == "FAILED"
    with rig.engine.connect() as conn:
        assert tuple(conn.execute(text(status), {"id": claim.turn_id}).one()) == ("error", True)


@pytest.mark.parametrize("lifecycle_backend", ["claude-code", "codex"], indirect=True)
def test_real_scheduler_never_confirms_transport_only_delivery(rig, real_lifecycle):
    def wake(bot):
        claim = real_lifecycle.store.claim_next(bot, claim_owner="fixture", steer_capable=False)
        assert claim is not None
        real_lifecycle.store.mark_delivered(claim.id, claim.claim_token,
                                           response_model="test", response_chars=0)

    def wake_off_loop(bot):  # as the real dispatcher does
        with ThreadPoolExecutor(1) as pool:
            pool.submit(wake, bot).result()
    real_lifecycle.dispatcher.wake = wake_off_loop
    job = schedule(rig)
    asyncio.run(JobScheduler(rig.engine, real_lifecycle.service)._execute_job(job))
    with Session(rig.engine) as session:
        run = session.exec(select(JobRun).where(JobRun.job_id == job.id)).one()
        result = json.loads(run.result_json)
        assert run.status is JobStatus.FAILED
        assert result["ambiguous"] == 1 and result["reset"] == 0
        assert result["bots"][rig.bot]["delivery_id"]


@pytest.mark.parametrize("change", [None, "pointer", "usage", "new_work"])
def test_manual_retry_of_failed_scheduled_reset_is_fenced_at_claim(rig, real_lifecycle, change):
    """TASK-1217: a manual retry copies the scheduler's intent; its stale fences still hold."""
    from llm_bawt.delivery.retry import retry_failed_delivery

    store = real_lifecycle.store
    original = store.get(asyncio.run(real_lifecycle.submit(
        scheduled_intent(rig), timeout_seconds=0)).delivery_id)
    fail_queued(store, original.id, "transport failed")
    child, duplicate = retry_failed_delivery(store, original.id)
    assert not duplicate and child.id != original.id
    assert child.metadata["manual_retry_of"] == original.id
    assert child.metadata["new_session_intent"] == original.metadata["new_session_intent"]
    assert child.transport_accepted_at is None
    with rig.engine.begin() as conn:
        if change == "pointer":
            conn.execute(text("UPDATE bot_profiles SET last_session_id=NULL WHERE slug=:bot"), {"bot": rig.bot})
        elif change == "usage":
            conn.execute(text("UPDATE turn_logs SET token_usage_json=:usage WHERE id=:id"),
                         {"id": rig.turn_id, "usage": '{"resident_tokens":1000}'})
        elif change == "new_work":
            conn.execute(text("""
                INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id,
                    status, user_prompt, response_text)
                VALUES (:id, now(), '/test', true, :bot, :user, 'reserved', '', '')
            """), {"id": f"new-{uuid.uuid4().hex}", "bot": rig.bot, "user": rig.user})
    claim = store.claim_next(rig.bot, claim_owner="retry", steer_capable=False)
    if change is None:
        # Control: an unchanged world admits the retry; the fence excludes its own row.
        assert claim is not None and claim.id == child.id
        return
    assert claim is None
    skipped = store.get(child.id)
    assert skipped.status == "FAILED" and skipped.metadata["new_session_skip_reason"]
    with rig.engine.connect() as conn:
        assert conn.execute(text("SELECT COUNT(*) FROM sessions WHERE bot_id=:bot"),
                            {"bot": rig.bot}).scalar_one() == 1
        assert conn.execute(text("SELECT COUNT(*) FROM turn_logs WHERE id=:id"),
                            {"id": child.turn_id}).scalar_one() == 0


# -- TASK-1771: stale prompt trigger at admission and claim -------------------

def _stale_intent(rig, parameters):
    from dataclasses import replace

    return replace(scheduled_intent(rig), scheduler_parameters=parameters)


def _set(rig, *, usage=None, stale=None):
    from llm_bawt.service.scheduled_prompts.stale import STALE_KEY

    with rig.engine.begin() as conn:
        if usage is not None:
            conn.execute(text("UPDATE turn_logs SET token_usage_json=:u WHERE id=:id"),
                         {"u": json.dumps(usage), "id": rig.turn_id})
        conn.execute(text("UPDATE sessions SET session_metadata=CAST(:m AS jsonb) WHERE id=:id"),
                     {"m": json.dumps({STALE_KEY: stale} if stale else {}), "id": rig.session_id})


@pytest.mark.parametrize("resident,expected", [(5_000, "resident context within threshold"), (100_001, None)])
def test_claim_rechecks_an_old_memory_only_marker_without_another_turn(rig, resident, expected):
    from llm_bawt.service.job_parameters import IdleContextResetParameters

    stamp = (rig.now - timedelta(minutes=30)).isoformat()
    _set(rig, usage={"resident_tokens": resident},
         stale={"since": stamp, "changed_at": stamp, "sections": ["Working Memory"]})
    on = IdleContextResetParameters(reset_when_prompt_stale=True)
    with rig.engine.begin() as conn:
        assert NewSessionLifecycle.scheduled_skip_reason(conn, _stale_intent(rig, on)) == expected


def test_lifecycle_estimate_is_not_size_evidence_but_stale_remains_independent(rig, real_lifecycle):
    from llm_bawt.service.job_parameters import IdleContextResetParameters

    _set(rig, usage={
        "resident_tokens": 200_000, "input_tokens": 200_000,
        "context_window": 250_000, "resident_source": "session_seed_and_skills_estimate",
    })
    result = asyncio.run(real_lifecycle.submit(scheduled_intent(rig), timeout_seconds=0))
    assert result.outcome is Outcome.SKIPPED
    assert result.detail == "resident context estimate is not a provider measurement"
    assert result.delivery_id is None
    stamp = (rig.now - timedelta(minutes=30)).isoformat()
    _set(rig, stale={"since": stamp, "changed_at": stamp, "sections": ["Rules"]})
    parameters = IdleContextResetParameters(reset_when_prompt_stale=True)
    with rig.engine.begin() as conn:
        assert NewSessionLifecycle.scheduled_skip_reason(conn, _stale_intent(rig, parameters)) is None


def test_lifecycle_recheck_lets_a_settled_stale_session_skip_only_the_size_check(rig):
    from llm_bawt.service.job_parameters import IdleContextResetParameters

    on = IdleContextResetParameters(reset_when_prompt_stale=True, prompt_stale_settle_minutes=10)
    stamp = (rig.now - timedelta(minutes=30)).isoformat()
    # Input tokens without a provider window: the size path cannot trust it.
    _set(rig, usage={"input_tokens": 200_000},
         stale={"since": stamp, "changed_at": stamp, "sections": ["Rules"]})
    with rig.engine.begin() as conn:
        assert NewSessionLifecycle.scheduled_skip_reason(conn, _stale_intent(rig, on)) is None
        off = IdleContextResetParameters()
        assert NewSessionLifecycle.scheduled_skip_reason(conn, _stale_intent(rig, off)) == \
            "resident context measurement is not bounded by provider window"
    # Cleared (a boundary ran) or still changing before claim: back to size rules.
    fresh = rig.now.isoformat()
    for stale in (None, {"since": stamp, "changed_at": fresh, "sections": ["Rules"]}):
        _set(rig, stale=stale)
        with rig.engine.begin() as conn:
            assert NewSessionLifecycle.scheduled_skip_reason(conn, _stale_intent(rig, on)) == \
                "resident context measurement is not bounded by provider window"
