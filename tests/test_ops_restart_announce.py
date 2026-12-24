"""TASK-3250: restart work is dispatched only after its announcement publish returns."""

import time
from types import SimpleNamespace

import fakeredis

from llm_bawt.ops import restart_announce
from llm_bawt.ops.service import OpsService


def _snapshot(category):
    return {"operation": {"category": category, "command_script": "{}"}, "resolved_args": {},
            "execution": {"start_delay_seconds": 0, "timeout_seconds": 60, "max_output_bytes": 1}}


def _run(category):
    order = []

    def slow_announce():
        time.sleep(0.2)  # a delayed publication still finishes before dispatch
        order.append("announced")
        return True

    class Executor:
        def dispatch(self, **_kw):
            order.append("dispatched")
            return SimpleNamespace(host_unit_name="u", status_file_path="s", log_file_path="l")

    store = SimpleNamespace(mark_accepted=lambda *_a, **_k: order.append("accepted"))
    service = SimpleNamespace(_restart_announcer=slow_announce, store=store)
    OpsService._submit(service, SimpleNamespace(id="j1", operation_slug="x.restart-app"), _snapshot(category), Executor())
    return order


def test_restart_announces_before_dispatch():
    assert _run("restart") == ["announced", "dispatched", "accepted"]


def test_other_ops_do_not_announce():
    assert _run("configuration") == ["dispatched", "accepted"]


def test_failed_publication_still_dispatches():
    calls = []

    class Executor:
        def dispatch(self, **_kw):
            calls.append("dispatched")
            return SimpleNamespace(host_unit_name="u", status_file_path="s", log_file_path="l")

    service = SimpleNamespace(_restart_announcer=lambda: False,
                              store=SimpleNamespace(mark_accepted=lambda *_a, **_k: None))
    OpsService._submit(service, SimpleNamespace(id="j1", operation_slug="x.restart-app"), _snapshot("restart"), Executor())
    assert calls == ["dispatched"]


def test_no_redis_means_no_publish():
    assert restart_announce.redis_announcer(SimpleNamespace(REDIS_URL=None), SimpleNamespace(engine=None))() is False


def test_the_announcement_goes_to_every_window(monkeypatch):
    client = fakeredis.FakeRedis(decode_responses=True)
    monkeypatch.setattr(restart_announce, "connect", lambda _url, timeout: client)
    monkeypatch.setattr("llm_bawt.ops.live_jobs.live_jobs_snapshot", lambda _store: [])
    store = SimpleNamespace(engine=object())
    assert restart_announce.redis_announcer(SimpleNamespace(REDIS_URL="redis://unused"), store)() is True
    assert client.xlen("events:system:__config__") == 1
