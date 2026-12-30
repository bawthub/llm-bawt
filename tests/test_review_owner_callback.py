"""A recorded review is delivered to the task's owner (TASK-2056)."""

import asyncio

from llm_bawt.mcp_server import task_review_tools
from llm_bawt.mcp_server.server import mcp  # noqa: F401  (registers tools in order)
from llm_bawt.mcp_server import inter_bot_tools


def run(coro):
    return asyncio.run(coro)


REVIEW = {
    "id": "rev-1", "verdict": "REQUEST_CHANGES", "stage": "IMPLEMENTATION",
    "findings": [{"severity": "BLOCKER"}, {"severity": "NIT"}, {"severity": "NIT"}],
}


def _wire(monkeypatch, task):
    sends = []

    async def fake_get(path, params=None):
        return task

    async def fake_enqueue(**kwargs):
        sends.append(kwargs)
        return {"delivery_id": "d1"}

    monkeypatch.setattr(task_review_tools, "_api_get", fake_get)
    monkeypatch.setattr(inter_bot_tools, "_enqueue_durable", fake_enqueue)
    return sends


def test_owner_gets_one_compact_keyed_delivery(monkeypatch):
    sends = _wire(monkeypatch, {"id": "c1", "shortId": "TASK-7", "agentBotId": "Caid"})
    run(task_review_tools.notify_review_owner("TASK-7", "byte", REVIEW))
    assert len(sends) == 1
    send = sends[0]
    assert send["target_bot_id"] == "caid" and send["sender_bot_id"] == "byte"
    assert send["idempotency_key"] == "review-callback:rev-1"
    assert send["task_id"] == "TASK-7" and send["prefer_steer"] is True
    message = send["message"]
    assert "TASK-7" in message and "REQUEST_CHANGES" in message and "byte" in message
    assert "1 BLOCKER, 2 NIT" in message and "rev-1" in message
    assert "tasks_reviews_list" in message  # the findings are still one read away


def test_owner_notice_carries_the_review_text():
    """TASK-4820: the reviewer needn't send the same verdict a second time."""
    task = {"shortId": "TASK-7"}
    approval = {"id": "rev-2", "verdict": "APPROVE", "targetRevision": "abc1234", "body": "Traced the fix.", "findings": []}
    message = task_review_tools.review_callback_message(task, "byte", approval)
    assert "abc1234" in message and message.endswith("Traced the fix.")
    assert "tasks_reviews_list" not in message
    long = task_review_tools.review_callback_message(task, "byte", {**approval, "body": "x" * 9000})
    assert len(long) < 2000 and long.endswith("…") and "tasks_reviews_list" in long


def test_reviewer_is_told_when_the_owner_was_notified(monkeypatch):
    async def fake_record(*args):
        return {"id": "rev-2", "verdict": "APPROVE", "body": "ok"}

    monkeypatch.setattr(task_review_tools, "_record_review", fake_record)
    add = lambda: run(task_review_tools.add_task_review("TASK-7", "IMPLEMENTATION", "APPROVE", "ok", "byte"))  # noqa: E731
    _wire(monkeypatch, {"shortId": "TASK-7", "agentBotId": "caid"})
    assert "ownerNotified" in add()
    _wire(monkeypatch, {"shortId": "TASK-7", "agentBotId": None})
    assert "ownerNotified" not in add()


def test_replayed_review_reuses_the_same_key(monkeypatch):
    sends = _wire(monkeypatch, {"shortId": "TASK-7", "agentBotId": "caid"})
    run(task_review_tools.notify_review_owner("TASK-7", "byte", REVIEW))
    run(task_review_tools.notify_review_owner("TASK-7", "byte", REVIEW))
    assert {s["idempotency_key"] for s in sends} == {"review-callback:rev-1"}


def test_self_review_and_ownerless_task_send_nothing(monkeypatch):
    sends = _wire(monkeypatch, {"shortId": "TASK-7", "agentBotId": "byte"})
    run(task_review_tools.notify_review_owner("TASK-7", "Byte", REVIEW))
    sends += _wire(monkeypatch, {"shortId": "TASK-7", "agentBotId": None})
    run(task_review_tools.notify_review_owner("TASK-7", "byte", REVIEW))
    assert sends == []


def test_no_review_id_or_lookup_failure_never_raises(monkeypatch):
    sends = _wire(monkeypatch, {"agentBotId": "caid"})
    assert run(task_review_tools.notify_review_owner("TASK-7", "byte", {"verdict": "APPROVE"})) is None

    async def broken(path, params=None):
        raise RuntimeError("bawthub down")

    monkeypatch.setattr(task_review_tools, "_api_get", broken)
    assert run(task_review_tools.notify_review_owner("TASK-7", "byte", REVIEW)) is None
    assert sends == []


def test_add_notifies_only_on_a_recorded_review(monkeypatch):
    notified = []

    async def fake_record(*args):
        return fake_record.result

    async def fake_notify(task_id, reviewer, review):
        notified.append((task_id, reviewer, review["id"]))

    monkeypatch.setattr(task_review_tools, "_record_review", fake_record)
    monkeypatch.setattr(task_review_tools, "notify_review_owner", fake_notify)
    fake_record.result = {"error": "Task not found"}
    run(task_review_tools.add_task_review("TASK-7", "IMPLEMENTATION", "APPROVE", "ok", "byte"))
    assert notified == []
    fake_record.result = {"id": "rev-2", "verdict": "APPROVE"}
    run(task_review_tools.add_task_review("TASK-7", "IMPLEMENTATION", "APPROVE", "ok", "byte"))
    assert notified == [("TASK-7", "byte", "rev-2")]


def test_non_git_target_warns_only_after_recording_implementation_approval(monkeypatch):
    saved, notified = [], []
    receipt = {"id": "rev-3", "verdict": "APPROVE"}

    async def fake_record(*args):
        saved.append(args[5])
        return receipt

    async def fake_notify(task_id, reviewer, review):
        notified.append(review)

    monkeypatch.setattr(task_review_tools, "_record_review", fake_record)
    monkeypatch.setattr(task_review_tools, "notify_review_owner", fake_notify)
    for target in ("patch deadbeef", "sha256:" + "a" * 64):
        result = run(task_review_tools.add_task_review("TASK-7", "IMPLEMENTATION", "APPROVE", "ok", "byte", target))
        assert saved[-1] == target and notified[-1] == receipt
        assert result["id"] == receipt["id"]
        assert "Review recorded" in result["targetRevisionWarning"]
    for target in ("a" * 40, f"llm-bawt:{'c' * 40}; agent-skills:{'b' * 40}", "ops-catalog:cleanup@v1#sha256:" + "d" * 64):
        assert run(task_review_tools.add_task_review("TASK-7", "IMPLEMENTATION", "APPROVE", "ok", "byte", target)) == receipt
    assert run(task_review_tools.add_task_review("TASK-7", "DESIGN", "APPROVE", "ok", "byte", "plan digest")) == receipt
