"""Stale one-time task-tagged wake-ups skip on their own (TASK-2056)."""

import pytest

from llm_bawt.task_chain import wakeup_staleness as ws


def snap(**overrides):
    base = {"creator_bot_id": "caid", "task_id": "TASK-9", "bot_id": "caid",
            "task_owner_bot_id": "caid",
            "timing": {"kind": "once", "once_at": "2026-11-05T22:00:00+00:00"}}
    return {**base, **overrides}


@pytest.mark.parametrize("snapshot,kind", [
    (snap(timing={"kind": "cron", "cron_expression": "0 * * * *"}), "scheduled"),  # recurring
    (snap(creator_bot_id=None), "scheduled"),  # user-created
    (snap(task_id=None), "scheduled"),  # untagged
    (snap(for_user=True), "scheduled"),  # a reminder the user asked for
    (snap(), "manual"),  # explicit run-now
])
def test_exempt_occurrences_are_never_looked_up(monkeypatch, snapshot, kind):
    monkeypatch.setattr(ws, "fetch_task", lambda ref: pytest.fail("looked up"))
    assert ws.wakeup_stale_reason(snapshot, kind) is None


@pytest.mark.parametrize("task,expected", [
    ({"shortId": "TASK-9", "status": "COMPLETED", "agentBotId": "caid"}, "TASK-9 is completed"),
    ({"shortId": "TASK-9", "status": "CANCELLED", "agentBotId": "caid"}, "TASK-9 is cancelled"),
    ({"shortId": "TASK-9", "status": "REVIEW", "agentBotId": "caid"}, "TASK-9 is in REVIEW"),
    ({"shortId": "TASK-9", "status": "NEEDS_USER", "agentBotId": "caid"}, "TASK-9 is waiting on the user"),
    ({"shortId": "TASK-9", "status": "IN_PROGRESS", "agentBotId": "caid",
      "archivedAt": "2026-11-05T00:00:00Z"}, "TASK-9 is archived"),
    ({"shortId": "TASK-9", "status": "IN_PROGRESS", "agentBotId": "Nova"},
     "TASK-9 is now owned by nova, not caid"),
])
def test_stale_task_records_its_reason(monkeypatch, task, expected):
    monkeypatch.setattr(ws, "fetch_task", lambda ref: task)
    assert ws.wakeup_stale_reason(snap(), "scheduled") == f"Skipped: {expected}"


@pytest.mark.parametrize("task", [
    {"shortId": "TASK-9", "status": "IN_PROGRESS", "agentBotId": "caid"},
    {"shortId": "TASK-9", "status": "QUEUED", "agentBotId": "caid"},
    {"shortId": "TASK-9", "status": "BLOCKED", "agentBotId": "caid"},
    None,  # BawtHub unreachable: fail open
])
def test_live_or_unknown_task_fires(monkeypatch, task):
    monkeypatch.setattr(ws, "fetch_task", lambda ref: task)
    assert ws.wakeup_stale_reason(snap(), "scheduled") is None


def test_a_card_in_review_keeps_its_coordinators_wake_up(monkeypatch):
    monkeypatch.setattr(ws, "fetch_task", lambda ref: {"shortId": ref, "status": "REVIEW", "agentBotId": "caid"})
    assert ws.wakeup_stale_reason(snap(bot_id="lead", task_owner_bot_id="caid"), "scheduled") is None


def test_fetch_failure_fails_open(monkeypatch):
    class Broken:
        def __init__(self, *a, **k):
            raise RuntimeError("down")

    monkeypatch.setattr(ws.httpx, "Client", Broken)
    assert ws.fetch_task("TASK-9") is None


def _answers(monkeypatch, response):
    client = ws.httpx.Client

    def answering(**kwargs):
        return client(base_url=kwargs["base_url"], transport=ws.httpx.MockTransport(lambda request: response))

    monkeypatch.setattr(ws.httpx, "Client", answering)


def test_bawthubs_own_not_found_means_the_task_is_missing(monkeypatch):
    _answers(monkeypatch, ws.httpx.Response(404, json={"error": "Task not found"}))
    with pytest.raises(ws.TaskMissing):
        ws.read_task("TASK-9")
    assert ws.fetch_task("TASK-9") is None
    assert ws.fetch_reviews("TASK-9") == []


@pytest.mark.parametrize("response", [
    ws.httpx.Response(404, text="404 page not found"),  # a proxy, while BawtHub restarts
    ws.httpx.Response(404, json={"error": "Not found"}),
    ws.httpx.Response(401, json={"error": "Task not found"}),
    ws.httpx.Response(503, json={"error": "Task not found"}),
])
def test_any_other_failure_is_not_a_missing_task(monkeypatch, response):
    _answers(monkeypatch, response)
    assert ws.read_task("TASK-9") is None


def test_contributor_wakeup_on_someone_elses_task_fires(monkeypatch):
    """An integrator's 'check the gate' on caid's task is not a hand-off."""
    monkeypatch.setattr(ws, "fetch_task", lambda ref: {
        "shortId": "TASK-9", "status": "IN_PROGRESS", "agentBotId": "caid"})
    gavel = snap(creator_bot_id="gavel", bot_id="gavel", task_owner_bot_id="caid")
    assert ws.wakeup_stale_reason(gavel, "scheduled") is None


def test_reowned_owner_wakeup_skips(monkeypatch):
    monkeypatch.setattr(ws, "fetch_task", lambda ref: {
        "shortId": "TASK-9", "status": "IN_PROGRESS", "agentBotId": None})
    assert ws.wakeup_stale_reason(snap(), "scheduled") == "Skipped: TASK-9 is now owned by nobody, not caid"


def test_wakeup_without_a_recorded_owner_never_skips_on_ownership(monkeypatch):
    monkeypatch.setattr(ws, "fetch_task", lambda ref: {
        "shortId": "TASK-9", "status": "IN_PROGRESS", "agentBotId": "nova"})
    assert ws.wakeup_stale_reason(snap(task_owner_bot_id=None), "scheduled") is None
