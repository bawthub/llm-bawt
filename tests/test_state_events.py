"""The state watcher publishes only topics whose fingerprint moved (TASK-2109)."""

from __future__ import annotations

import asyncio
from types import SimpleNamespace

from llm_bawt.service import state_events
from llm_bawt.service.state_events import StateWatcher, state_changed_event
from tests.service_stub import ServiceStub


class _Subscriber:
    def __init__(self, fail: bool = False):
        self.events: list[dict] = []
        self.fail = fail

    async def publish_global_config_event(self, event):
        if self.fail:
            return None
        self.events.append(event)
        return "1-0"


def _watcher(readings, subscriber):
    service = ServiceStub(_redis_subscriber=subscriber)
    watcher = StateWatcher(service, engine=None)
    seq = iter(readings)
    watcher._read = lambda: next(seq)
    return watcher


def test_event_is_closed_and_sorted():
    assert state_changed_event(["media", "nope", "gpu", "media"]) == {"_type": "state_changed",
                                                                     "topics": ["gpu", "media"]}
    assert state_changed_event(["nope"]) is None


def test_only_moved_topics_publish_and_new_topics_are_baseline():
    sub = _Subscriber()
    watcher = _watcher([{"media": (1,), "gpu": ("a",)},
                        {"media": (1,), "gpu": ("b",), "ops_jobs": (5,)},
                        {"media": (1,), "gpu": ("b",), "ops_jobs": (5,)}], sub)

    async def main():
        watcher._last = watcher._read()
        assert await watcher.check() == {"gpu"}  # ops_jobs only became readable: no baseline
        assert await watcher.check() == set()

    asyncio.run(main())
    assert sub.events == [{"_type": "state_changed", "topics": ["gpu"]}]


def test_marked_topic_publishes_without_a_fingerprint_change():
    sub = _Subscriber()
    watcher = _watcher([{"media": (1,)}, {"media": (1,)}], sub)

    async def main():
        watcher._last = watcher._read()
        watcher.mark("maintenance_jobs")
        assert await watcher.check() == {"maintenance_jobs"}

    asyncio.run(main())
    assert sub.events[-1]["topics"] == ["maintenance_jobs"]


def test_failed_publish_is_retried_on_the_next_pass():
    sub = _Subscriber(fail=True)
    watcher = _watcher([{"media": (1,)}, {"media": (2,)}, {"media": (2,)}], sub)

    async def main():
        watcher._last = watcher._read()
        await watcher.check()  # moved, but the stream was down
        sub.fail = False
        assert await watcher.check() == {"media"}

    asyncio.run(main())
    assert sub.events == [{"_type": "state_changed", "topics": ["media"]}]


def test_failed_read_keeps_the_baseline():
    sub = _Subscriber()
    calls = iter([{"media": (1,)}, RuntimeError("db down"), {"media": (2,)}])

    def read():
        value = next(calls)
        if isinstance(value, Exception):
            raise value
        return value

    watcher = StateWatcher(ServiceStub(_redis_subscriber=sub), engine=None)
    watcher._read = read

    async def main():
        watcher._last = watcher._read()
        assert await watcher.check() == set()
        assert await watcher.check() == {"media"}

    asyncio.run(main())


def test_run_coalesces_a_burst_of_wakes_into_one_pass():
    sub = _Subscriber()
    state = {"media": (1,)}

    async def main():
        hub = state_events.commit_wake.WakeHub()
        service = ServiceStub(_redis_subscriber=sub, _commit_wake_hub=hub)
        watcher = StateWatcher(service, engine=None, min_interval=0.2)
        watcher._read = lambda: dict(state)
        task = asyncio.create_task(watcher.run())
        while watcher._event is None:
            await asyncio.sleep(0.01)
        await asyncio.sleep(0.25)  # past the first interval
        state["media"] = (2,)
        for _ in range(5):
            hub.fire()
        await asyncio.sleep(0.05)
        watcher.nudge()
        for _ in range(100):
            if sub.events:
                break
            await asyncio.sleep(0.02)
        await asyncio.sleep(0.3)
        task.cancel()
        await asyncio.gather(task, return_exceptions=True)
        return watcher.passes

    passes = asyncio.run(main())
    assert sub.events == [{"_type": "state_changed", "topics": ["media"]}]
    assert passes <= 2


def test_helpers_are_noops_without_a_watcher():
    state_events.mark(ServiceStub(), "media")


class _BotSubscriber(_Subscriber):
    def __init__(self):
        super().__init__()
        self.tool_events: list[tuple] = []

    async def publish_tool_event(self, bot_id, user_id, event):
        self.tool_events.append((bot_id, user_id, event))


def test_fanout_rows_publish_deliveries_and_other_rows_do_not(monkeypatch):
    from llm_bawt.service import inter_bot_delivery_events
    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher

    async def lifecycle(engine, record, *, default_user):
        return {"_type": "inter_bot_delivery", "bot_id": record.sender_bot_id, "user_id": default_user}

    monkeypatch.setattr(inter_bot_delivery_events, "lifecycle_event", lifecycle)
    sub = _BotSubscriber()
    me = SimpleNamespace(service=ServiceStub(_redis_subscriber=sub, config=SimpleNamespace(DEFAULT_USER="u")),
                         store=SimpleNamespace(engine=None))

    def row(author, metadata):
        return SimpleNamespace(id="delivery-1", message_kind="MESSAGE", sender_bot_id="unknown", target_bot_id="al", author_entity_type=author,
                               author_entity_id="u", metadata=metadata, status="DELIVERED", user_message_id=None)

    asyncio.run(InterBotDeliveryDispatcher._emit_one(me, row("user", {"batch_id": "b1"})))
    asyncio.run(InterBotDeliveryDispatcher._emit_one(me, row("user", {})))
    asyncio.run(InterBotDeliveryDispatcher._emit_one(me, row("bot", {"batch_id": "b2"})))
    assert len(sub.tool_events) == 3
    assert sub.events == [{"_type": "state_changed", "topics": ["deliveries"]}]


def test_voice_service_marks_its_cloning_topic(monkeypatch):
    """TASK-2664: the separate voice service marks voice_cloning over HTTP."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.service.routes import voice_state

    marked: list[tuple] = []
    service = SimpleNamespace()
    monkeypatch.setattr(voice_state, "get_service", lambda: service)
    monkeypatch.setattr(voice_state, "mark", lambda svc, *topics: marked.append((svc, topics)))
    app = FastAPI()
    app.include_router(voice_state.router)
    response = TestClient(app).post("/v1/state/voice-cloning")
    assert response.status_code == 204
    assert marked == [(service, ("voice_cloning",))]
    assert state_changed_event(["voice_cloning"]) == {
        "_type": "state_changed", "topics": ["voice_cloning"],
    }


def test_bawthub_marks_release_updates_and_the_bell(monkeypatch):
    """TASK-2532: BawtHub's scheduled release check reaches connected clients."""
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.service.routes import release_state

    marked: list[tuple] = []
    service = SimpleNamespace()
    monkeypatch.setattr(release_state, "get_service", lambda: service)
    monkeypatch.setattr(release_state, "mark", lambda svc, *topics: marked.append((svc, topics)))
    app = FastAPI()
    app.include_router(release_state.router)
    assert TestClient(app).post("/v1/state/release-updates").status_code == 204
    assert marked == [(service, ("release_updates", "notifications"))]
    assert state_changed_event(["release_updates"]) == {
        "_type": "state_changed", "topics": ["release_updates"],
    }


def test_ops_job_change_also_publishes_the_live_rows(monkeypatch):
    """TASK-3183: clients patch the live job list from the event, not a reload."""
    sub = _Subscriber()
    watcher = _watcher([{"ops_jobs": (1,)}, {"ops_jobs": (2,)}, {"media": (1,), "ops_jobs": (2,)}], sub)
    rows = [{"id": "job-1", "state": "running"}]
    monkeypatch.setattr(state_events, "_read_live_jobs", lambda service: rows)

    async def main():
        watcher._last = watcher._read()
        assert await watcher.check() == {"ops_jobs"}

    asyncio.run(main())
    assert sub.events[0] == {"_type": "state_changed", "topics": ["ops_jobs"]}
    assert sub.events[1]["_type"] == "ops_jobs_live"
    assert sub.events[1]["jobs"] == rows
    assert isinstance(sub.events[1]["as_of"], int)


def test_only_an_ops_job_change_publishes_live_rows(monkeypatch):
    sub = _Subscriber()
    watcher = _watcher([{"gpu": (1,), "ops_jobs": (1,)}, {"gpu": (2,), "ops_jobs": (1,)},
                        {"gpu": (2,), "ops_jobs": (2,)}], sub)
    monkeypatch.setattr(state_events, "_read_live_jobs", lambda service: [])

    async def main():
        watcher._last = watcher._read()
        await watcher.check()
        await watcher.check()

    asyncio.run(main())
    assert [event["_type"] for event in sub.events] == ["state_changed", "state_changed", "ops_jobs_live"]


def test_unreadable_or_oversized_live_rows_go_out_as_a_reload_hint(monkeypatch):
    def boom(service):
        raise RuntimeError("db down")

    monkeypatch.setattr(state_events, "_read_live_jobs", boom)
    sub = _Subscriber()
    assert asyncio.run(state_events.publish_live_jobs(ServiceStub(_redis_subscriber=sub)))
    assert sub.events[0]["jobs"] is None
    many = [{"id": str(i)} for i in range(state_events.MAX_LIVE_JOBS_IN_EVENT + 1)]
    assert state_events.live_jobs_event(many, 1)["jobs"] is None


def test_catalog_proposals_topic_is_watched_and_closed():
    assert "ops_catalog_proposals" in state_events.TOPICS
    assert "ops_catalog_proposals" in state_events._FINGERPRINTS


def test_a_helper_pc_change_also_publishes_the_rows(monkeypatch):
    """TASK-4948: the page patches its list from the event; null says reload."""
    sub = _Subscriber()
    watcher = _watcher([{"helper_pcs": (1,)}, {"helper_pcs": (2,)}], sub)
    monkeypatch.setattr(state_events, "_read_helper_pcs", lambda service: [{"id": 1}])

    async def main():
        watcher._last = watcher._read()
        assert await watcher.check() == {"helper_pcs"}

    asyncio.run(main())
    assert [event["_type"] for event in sub.events] == ["state_changed", "helper_pcs"]
    assert sub.events[1]["helpers"] == [{"id": 1}] and isinstance(sub.events[1]["as_of"], int)

    def boom(service):
        raise RuntimeError("db down")

    monkeypatch.setattr(state_events, "_read_helper_pcs", boom)
    assert asyncio.run(state_events.publish_helper_pcs(ServiceStub(_redis_subscriber=sub)))
    assert sub.events[2]["helpers"] is None
