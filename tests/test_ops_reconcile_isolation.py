"""One broken ops job never stops the reconcile pass, and never looks healthy (TASK-3997)."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy.exc import OperationalError

from llm_bawt.ops import JOB_ACCEPTED, JOB_FAILED, JOB_LOST, JOB_QUEUED, JOB_RUNNING
from llm_bawt.ops.executor import ExecutorError, ReconcileResult
from llm_bawt.ops.job_holds import release_job_holds, stuck_holds
from tests.gpu_tables import gpu_handoff_store
from tests.test_ops_service import _make, _op_data
from tests.support.stores import ops_store


@pytest.fixture
def rig():
    store = ops_store()
    store.create_operation(_op_data())
    service, executor = _make(store)
    return store, service, executor


def _dispatch(service):
    return service.dispatch_job(operation_slug="test.restart-thing", args={"target": "a"},
                                idempotency_key=uuid.uuid4().hex)["id"]


def _age(store, job_id, seconds):
    from datetime import timedelta

    from sqlmodel import Session

    from llm_bawt.ops.models import OpsJob
    with Session(store.engine) as session:
        job = session.get(OpsJob, job_id)
        job.dispatched_at -= timedelta(seconds=seconds)
        session.add(job)
        session.commit()


def test_a_broken_job_is_marked_and_the_others_and_housekeeping_still_run(rig, monkeypatch):
    store, service, executor = rig
    broken, good = _dispatch(service), _dispatch(service)
    executor.next_reconcile = ReconcileResult(state=JOB_RUNNING)
    status, housekeeping = service.get_job_status, []
    monkeypatch.setattr(service.houses, "settle", lambda: housekeeping.append(1))

    def get_job_status(job_id):
        if job_id == broken:
            raise KeyError("execution")
        return status(job_id)

    monkeypatch.setattr(service, "get_job_status", get_job_status)
    assert service.reconcile_active_jobs() == 2
    assert store.get_job(good).state == JOB_RUNNING and housekeeping
    assert store.get_job(broken).state == JOB_ACCEPTED
    assert "KeyError" in store.get_job(broken).error_text


def test_a_queued_job_that_cannot_start_fails_with_its_reason(rig, monkeypatch):
    store, service, _ = rig
    monkeypatch.setattr(service, "_dispatch_queued", lambda job: None)
    job_id = _dispatch(service)
    assert store.get_job(job_id).state == JOB_QUEUED

    def broken(job):
        raise KeyError("execution")

    monkeypatch.setattr(service, "_dispatch_queued", broken)
    service.reconcile_active_jobs()
    job = store.get_job(job_id)
    assert job.state == JOB_FAILED and "no action submitted" in job.error_text


def test_a_database_outage_is_not_blamed_on_the_job(rig, monkeypatch):
    store, service, _ = rig
    job_id = _dispatch(service)

    def outage(job_id):
        raise OperationalError("SELECT 1", {}, Exception("connection refused"))

    monkeypatch.setattr(service, "get_job_status", outage)
    with pytest.raises(OperationalError):
        service.reconcile_active_jobs()
    assert store.get_job(job_id).error_text is None


def test_an_unreadable_job_says_so_recovers_and_is_lost_only_after_its_limit(rig, monkeypatch):
    store, service, executor = rig
    clock = [1000.0]
    monkeypatch.setattr("llm_bawt.ops.service.time.monotonic", lambda: clock[0])
    job_id = _dispatch(service)
    executor.next_reconcile = ReconcileResult(state=JOB_RUNNING)
    readable = executor.reconcile

    def unreadable(**kwargs):
        raise ExecutorError("receipt is not JSON")

    executor.reconcile = unreadable
    _age(store, job_id, 7 * 86400)
    service.get_job_status(job_id)  # One failed read never ends even a very old job.
    assert store.get_job(job_id).state == JOB_ACCEPTED
    assert "receipt is not JSON" in store.get_job(job_id).error_text

    executor.reconcile = readable
    service.get_job_status(job_id)
    assert store.get_job(job_id).error_text is None

    executor.reconcile = unreadable
    service.get_job_status(job_id)
    clock[0] += service.UNREADABLE_GRACE_SECONDS
    service.get_job_status(job_id)
    job = store.get_job(job_id)
    assert job.state == JOB_LOST and "receipt is not JSON" in job.error_text


def test_an_unreadable_job_still_inside_its_limit_is_never_lost(rig, monkeypatch):
    store, service, executor = rig
    clock = [1000.0]
    monkeypatch.setattr("llm_bawt.ops.service.time.monotonic", lambda: clock[0])
    job_id = _dispatch(service)

    def unreadable(**kwargs):
        raise ExecutorError("docker is unreachable")

    executor.reconcile = unreadable
    for _ in range(3):
        service.get_job_status(job_id)
        clock[0] += service.UNREADABLE_GRACE_SECONDS
    assert store.get_job(job_id).state == JOB_ACCEPTED


# ── reservations a finished job still holds (F048) ─────────────────────────

def _held(rig, monkeypatch, state, **values):
    """A finished GPU recreate whose GPU and house reservations never came back."""
    from sqlmodel import Session

    from llm_bawt.houses.retirement import RESERVATIONS
    from llm_bawt.media.gpu_handoff_store import GpuHandoffFence, _state
    from llm_bawt.ops import store as store_module
    from llm_bawt.ops.house_guard import hold_id, reserve_houses

    store, service, _ = rig
    job_id = _dispatch(service)
    gpu = gpu_handoff_store(store.engine)
    with store.engine.begin() as conn:
        RESERVATIONS.create(conn, checkfirst=True)
        conn.execute(_state.update().where(_state.c.id == 1).values(owner="voice", phase="idle"))
    with Session(store.engine) as session, session.begin():
        GpuHandoffFence.gpu_reconcile(store.get_job(job_id).idempotency_key, "test.restart-thing")(session)
    assert reserve_houses(store.engine, lambda house: [], ["h1"], hold_id(job_id)) is None
    # The outcome was saved, then the process died before the release.
    with monkeypatch.context() as died:
        died.setattr(store_module.OpsStore, "settle_gpu_reconcile", lambda self, job: None)
        store.mark_terminal(job_id, state=state, **values)
    monkeypatch.setattr("llm_bawt.ops.gpu_reconcile.is_gpu_reconcile", lambda spec: True)
    return store, service, gpu, job_id


def _houses(store):
    from llm_bawt.houses.retirement import reservations
    with store.engine.connect() as conn:
        return reservations(conn)


def test_a_gpu_release_lost_to_a_crash_is_retried(rig, monkeypatch):
    _store_, service, gpu, _job = _held(rig, monkeypatch, "succeeded", exit_code=0)
    assert gpu.status().phase == "gpu_reconciling"
    service.reconcile_active_jobs()
    assert gpu.status().phase == "idle"


def test_an_uncertain_job_holds_until_the_operator_releases_it(rig, monkeypatch):
    store, service, gpu, job_id = _held(rig, monkeypatch, JOB_LOST, error_text="worker vanished")
    service.reconcile_active_jobs()
    assert gpu.status().phase == "gpu_reconciling" and list(_houses(store)) == ["h1"]
    (stuck,) = stuck_holds(service.store)
    assert (stuck["job"]["id"], stuck["held"]) == (job_id, ["gpu", "house h1"])
    outcome, job, released = release_job_holds(service.store, job_id, actor="operator", reason="checked it")
    assert (outcome, released, job["state"]) == ("released", ["gpu", "house h1"], JOB_LOST)
    assert gpu.status().phase == "idle" and _houses(store) == {}
    assert store.get_job(job_id).error_text == (
        "worker vanished; holds released by operator (gpu, house h1): checked it")
    assert release_job_holds(service.store, job_id, actor="operator")[0] == "nothing_held"
    assert stuck_holds(service.store) == []


def test_a_running_jobs_reservations_are_not_stuck(rig):
    from llm_bawt.houses.retirement import RESERVATIONS
    from llm_bawt.ops.house_guard import hold_id, reserve_houses

    store, service, _ = rig
    gpu_handoff_store(store.engine)
    with store.engine.begin() as conn:
        RESERVATIONS.create(conn, checkfirst=True)
    assert reserve_houses(store.engine, lambda house: [], ["h1"], hold_id(_dispatch(service))) is None
    assert stuck_holds(service.store) == []


def test_a_running_or_unknown_job_keeps_its_holds(rig):
    store, service, _ = rig
    assert release_job_holds(service.store, _dispatch(service), actor="operator")[0] == "not_finished"
    assert release_job_holds(service.store, "missing", actor="operator")[0] == "missing"
