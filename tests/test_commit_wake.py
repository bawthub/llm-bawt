"""Commit wakes replace the app's short polls (TASK-2108)."""

from __future__ import annotations

import asyncio
import threading
import time
from types import SimpleNamespace

from sqlalchemy import create_engine

from llm_bawt.utils import commit_wake
from llm_bawt.utils.commit_wake import WakeHub, notify_in_transaction, wait_for_wake
from tests.service_stub import ServiceStub


def run(coro):
    return asyncio.run(coro)


def test_hub_fire_from_another_thread_wakes_every_subscriber():
    async def main():
        hub = WakeHub()
        a, b = hub.subscribe(), hub.subscribe()
        threading.Thread(target=hub.fire).start()
        # Promptness is the wait's own timeout result, not a wall-clock read.
        assert await wait_for_wake(a, 1) and await wait_for_wake(b, 1)
        assert not a.is_set()  # cleared for the next wait
        assert await wait_for_wake(a, 0.05) is False
    run(main())


def test_no_hub_is_the_plain_backstop_sleep():
    started = time.monotonic()
    assert run(wait_for_wake(None, 0.05)) is False
    assert time.monotonic() - started >= 0.05
    assert commit_wake.backstop(ServiceStub(), 2.0) == 2.0
    assert commit_wake.backstop(ServiceStub(_commit_wake_hub=WakeHub()), 2.0) == commit_wake.BACKSTOP_SECONDS


def test_notify_is_a_noop_off_postgres():
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        notify_in_transaction(conn)  # no pg_notify on sqlite, never raises


def test_commit_hook_notifies_only_when_something_was_staged(monkeypatch):
    from llm_bawt import system_events

    calls = []
    monkeypatch.setattr(commit_wake, "notify_in_transaction", lambda conn, payload="": calls.append(conn))
    engine = create_engine("sqlite://")
    with engine.begin() as conn:
        system_events.CommitStagedAppends.stage(conn, lambda c: None)
    assert len(calls) == 1
    with engine.begin() as conn:
        pass
    assert len(calls) == 1
    try:
        with engine.begin() as conn:
            system_events.CommitStagedAppends.stage(conn, lambda c: None)
            raise RuntimeError("rolled back")
    except RuntimeError:
        pass
    assert len(calls) == 1


def test_system_event_outbox_publishes_on_wake_not_on_the_backstop(monkeypatch):
    from llm_bawt.service import system_event_outbox

    class Emitter:
        def __init__(self):
            self.calls = []

        def publish_batch(self, client, *, limit, report_only):
            self.calls.append(time.monotonic())
            return 0

    class Client:
        def close(self):
            pass

    monkeypatch.setattr(system_event_outbox, "connect", lambda _url: Client())

    async def main():
        hub, emitter = WakeHub(), Emitter()
        task = asyncio.create_task(system_event_outbox.run_system_event_outbox(emitter, "redis://x", hub=hub))
        while not emitter.calls:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.1)
        assert len(emitter.calls) == 1  # idle: backstop is 60s
        hub.fire()
        for _ in range(100):
            if len(emitter.calls) == 2:
                break
            await asyncio.sleep(0.01)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        assert len(emitter.calls) == 2
    run(main())


def test_continuation_loop_sleeps_until_the_next_retry_is_due(monkeypatch):
    from llm_bawt.service import approval_continuations

    passes = []

    async def once(service, store, **_):
        passes.append(time.monotonic())
        return set()

    monkeypatch.setattr(approval_continuations, "dispatch_due_continuations_once", once)
    store = SimpleNamespace(mcp=SimpleNamespace(seconds_until_next_continuation=lambda **_: 0.1))

    async def main():
        service = ServiceStub(_commit_wake_hub=WakeHub())
        task = asyncio.create_task(approval_continuations.run_mcp_continuation_outbox(service, store))
        await asyncio.sleep(0.5)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    run(main())
    assert 2 <= len(passes) <= 8  # each due retry wakes it, not a 60s backstop


def test_home_audio_worker_claims_the_next_clip_without_waiting():
    from llm_bawt.integrations.home_audio_worker import HomeAudioWorker

    claims = []
    jobs = [{"id": "a"}, {"id": "b"}]

    class Store:
        def claim(self, owner):
            claims.append(time.monotonic())
            return jobs.pop(0) if jobs else None

    async def main():
        worker = HomeAudioWorker(None, Store(), hub=WakeHub())

        async def done(owner, job):
            return None
        worker._run_claim = done
        task = asyncio.create_task(worker.run())
        await asyncio.sleep(0.2)
        assert len(claims) == 3  # a, b, then idle on the backstop
        worker.hub.fire()
        await asyncio.sleep(0.1)
        assert len(claims) == 4
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    run(main())


class _ContinuationStore:
    """Rows ``r00..r20`` all due; ``parked`` ids wait on an active ops job.

    Each row is for its own bot unless ``bots`` names one."""

    def __init__(self, n, parked, bots=()):
        self.bots = dict(bots)
        self.rows = {f"r{i:02d}": "pending" for i in range(n)}
        self.parked = set(parked)
        self.finds = 0
        self.dispatched = []
        self.mcp = self

    def find_pending_continuations(self, *, limit, exclude_ids=()):
        self.finds += 1
        due = [rid for rid, state in sorted(self.rows.items()) if state == "pending" and rid not in exclude_ids]
        return [SimpleNamespace(id=rid, bot_id=self.bots.get(rid, rid), continuation_next_attempt_at=None) for rid in due[:limit]]

    def claim_continuation(self, rid, lease_seconds):
        self.rows[rid] = "dispatching"
        return SimpleNamespace(id=rid, bot_id=self.bots.get(rid, rid))

    def seconds_until_next_continuation(self, *, exclude_ids=()):
        due = [rid for rid, state in self.rows.items() if state == "pending" and rid not in exclude_ids]
        return 0.0 if due else None


def _continuation_loop(monkeypatch, store, seconds, dispatch=None):
    from llm_bawt.service import approval_continuations as mod

    async def no_recovery(_store):
        return None

    async def deliver(service, store_, claimed, result_override=None, on_admitted=None):
        store_.dispatched.append(claimed.id)
        store_.rows[claimed.id] = "delivered"

    monkeypatch.setattr(mod, "recover_approval_requests", no_recovery)
    monkeypatch.setattr(mod, "_terminal_ops_result",
                        lambda service, pending: None if pending.id in store.parked else {})
    monkeypatch.setattr(mod, "_admission_card_result", lambda pending: None)
    monkeypatch.setattr(mod, "dispatch_mcp_result_continuation", dispatch or deliver)

    async def main():
        service = ServiceStub(_commit_wake_hub=WakeHub())
        task = asyncio.create_task(mod.run_mcp_continuation_outbox(service, store))
        await asyncio.sleep(seconds)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
    run(main())


def test_a_full_parked_batch_does_not_hide_a_runnable_row(monkeypatch):
    store = _ContinuationStore(21, parked=[f"r{i:02d}" for i in range(20)])
    _continuation_loop(monkeypatch, store, 0.5)
    assert store.dispatched == ["r20"]
    assert store.finds <= 4  # head batch, the tail, then idle on the backstop


def test_all_parked_rows_do_not_spin_the_loop(monkeypatch):
    store = _ContinuationStore(5, parked=[f"r{i:02d}" for i in range(5)])
    _continuation_loop(monkeypatch, store, 0.5)
    assert store.dispatched == [] and store.finds == 1


def test_one_bots_long_turn_does_not_hold_back_another_approval(monkeypatch):
    """r00's follow-up turn never ends; r01 is still delivered, and stopping
    the loop ends r00's delivery instead of leaving it behind."""
    store = _ContinuationStore(2, parked=[])
    stopped = []

    async def dispatch(service, store_, claimed, result_override=None, on_admitted=None):
        if claimed.id == "r00":
            try:
                await asyncio.Event().wait()
            finally:
                stopped.append(claimed.id)
        store_.dispatched.append(claimed.id)

    _continuation_loop(monkeypatch, store, 0.3, dispatch)
    assert store.dispatched == ["r01"]
    assert stopped == ["r00"]


def test_one_bots_results_go_in_order_while_other_bots_go_ahead(monkeypatch):
    """r00 is slow to take the bot's slot, then its turn never ends; r01 fails."""
    store = _ContinuationStore(4, parked=[], bots={"r00": "a", "r01": "a", "r02": "a"})
    started = []

    async def dispatch(service, store_, claimed, result_override=None, on_admitted=None):
        started.append(claimed.id)
        if claimed.id == "r00":
            await asyncio.sleep(0.2)
            # Still unclaimed, so no lease runs down while they wait.
            assert [store_.rows[rid] for rid in ("r01", "r02")] == ["pending", "pending"]
            started.append("r00 admitted")
            on_admitted()
            await asyncio.Event().wait()
        if claimed.id == "r01":
            raise RuntimeError("not admitted")

    _continuation_loop(monkeypatch, store, 0.8, dispatch)
    assert started == ["r00", "r03", "r00 admitted", "r01", "r02"]


def test_a_finished_delivery_wakes_the_loop_to_see_its_retry(monkeypatch):
    """The loop sleeps while a delivery runs, so a retry it writes must wake it."""
    store = _ContinuationStore(1, parked=[])
    attempts = []

    async def dispatch(service, store_, claimed, result_override=None, on_admitted=None):
        attempts.append(claimed.id)
        await asyncio.sleep(0.05)
        if len(attempts) == 1:
            store_.rows[claimed.id] = "pending"
            raise RuntimeError("first attempt failed")
        store_.rows[claimed.id] = "delivered"

    _continuation_loop(monkeypatch, store, 0.5, dispatch)
    assert attempts == ["r00", "r00"]
