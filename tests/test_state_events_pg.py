"""State fingerprints and writer commit notifies on real PostgreSQL (TASK-2109)."""

from __future__ import annotations

import asyncio
import threading
import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text

from llm_bawt.approval_policy_store import ToolApprovalPolicyStore
from llm_bawt.media.db import MediaGenerationStore
from llm_bawt.media.gpu_handoff_store import GpuHandoffStore
from llm_bawt.ops.reconciler import JobCreatedWaiter
from llm_bawt.ops.release_view import RELEASE_OUTPUT_SCHEMA
from llm_bawt.ops.store import OpsStore
from llm_bawt.service.commit_wake import WAKE_CHANNEL
from llm_bawt.service.state_events import StateWatcher
from llm_bawt.delivery.user_stop_hold import open_or_extend, resume
from tests.ops_install_rows import SEEDS

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


class _Subscriber:
    def __init__(self):
        self.events: list[dict] = []

    async def publish_global_config_event(self, event):
        self.events.append(event)
        return "1-0"


@pytest.fixture
def stores(private_app_pg):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.runtime_settings import BotProfileStore

    engine = OpsStore(private_app_pg).engine
    InterBotDeliveryStore(private_app_pg)  # provisions the gate schema
    bot = f"test-state-{uuid.uuid4().hex[:12]}"
    BotProfileStore(private_app_pg).upsert({"slug": bot, "name": bot, "bot_type": "agent",
                                            "agent_backend": "claude-code"})
    return SimpleNamespace(
        bot=bot,
        engine=engine,
        media=MediaGenerationStore(private_app_pg),
        gpu=GpuHandoffStore(engine),
        jobs=OpsStore(private_app_pg),
        policies=ToolApprovalPolicyStore(private_app_pg, engine=engine),
    )


def _notifies(engine, write) -> bool:
    waiter = JobCreatedWaiter(engine, channel=WAKE_CHANNEL)
    stop = threading.Event()
    try:
        waiter.wait(stop, 0.05)  # connect and LISTEN
        write()
        return waiter.wait(stop, 2)
    finally:
        waiter.close()


def test_each_writer_moves_only_its_topic_and_notifies(stores):
    sub = _Subscriber()
    watcher = StateWatcher(SimpleNamespace(_redis_subscriber=sub), stores.engine)

    def check():
        return asyncio.run(watcher.check())

    watcher._last = watcher._read()
    for topic in ("media", "gpu", "approval_policies", "ops_jobs", "queue_hold"):
        assert topic in watcher._last, topic
    assert check() == set()

    gen_id = uuid.uuid4().hex
    assert _notifies(stores.engine, lambda: stores.media.insert(
        {"id": gen_id, "status": "processing", "media_type": "image", "prompt": "p", "provider": "x"}))
    assert check() == {"media"}
    assert _notifies(stores.engine, lambda: stores.media.update(gen_id, {"progress": 50}))
    assert check() == {"media"}

    state = stores.gpu.status()
    assert _notifies(stores.engine, lambda: stores.gpu.offer(
        user="operator", target="video", actions=("stop_moshi_tts",), expected_generation=state.generation))
    assert check() == {"gpu"}

    # A running release job's steps move the job list; another job's progress does not.
    operation = stores.jobs.create_operation({
        **next(row for row in SEEDS if row["slug"] == "bawthub.release-prod"),
        "slug": f"test.release-{uuid.uuid4().hex[:8]}", "enabled": True})
    job_id = stores.jobs.create_job(operation=operation, args_json="{}", display_args_json="{}",
                                    idempotency_key=uuid.uuid4().hex).id
    with stores.engine.begin() as conn:
        conn.execute(text("UPDATE ops_jobs SET state='running', host_unit_name=:unit WHERE id=:id"),
                     {"unit": f"release:{job_id}", "id": job_id})
    check()
    sub.events.clear()
    assert _notifies(stores.engine, lambda: stores.jobs.mark_progress(
        job_id, {"schema": RELEASE_OUTPUT_SCHEMA, "state": "building"}))
    assert check() == {"ops_jobs"}

    assert _notifies(stores.engine, stores.policies.seed_defaults)
    assert check() == {"approval_policies"}

    with stores.engine.begin() as conn:
        open_or_extend(conn, stores.bot, 300)
    assert check() == {"queue_hold"}
    resume(stores.engine, stores.bot)
    assert check() == {"queue_hold"}

    assert check() == set()
    assert [event["topics"] for event in sub.events if "topics" in event] == [
        ["ops_jobs"], ["approval_policies"], ["queue_hold"], ["queue_hold"]]
    # TASK-3183: an ops_jobs move also sends the live job list (a reload hint here: no ops store).
    assert [event["_type"] for event in sub.events if "topics" not in event] == ["ops_jobs_live"]


def test_rolled_back_write_does_not_notify(stores):
    def write():
        try:
            with stores.engine.connect() as conn:
                from llm_bawt.service.commit_wake import notify_in_transaction
                notify_in_transaction(conn)
                conn.rollback()
        except Exception:
            pass

    assert _notifies(stores.engine, write) is False


def test_catalog_mailbox_and_utility_writers_publish_their_topics(private_app_pg):
    """TASK-1184: the three producers that replaced dashboard reconcile timers."""
    from datetime import datetime, timezone

    from llm_bawt.playground.store import PlaygroundStore
    from llm_bawt.service.usage import utility_usage

    ops = OpsStore(private_app_pg)
    engine = ops.engine
    playground = PlaygroundStore(engine)
    watcher = StateWatcher(SimpleNamespace(_redis_subscriber=_Subscriber()), engine)
    watcher._last = watcher._read()
    for topic in ("ops_catalog", "playground", "utility_usage"):
        assert topic in watcher._last, topic

    def check():
        return asyncio.run(watcher.check())

    slug = f"test.state-{uuid.uuid4().hex[:8]}"
    assert _notifies(engine, lambda: ops.create_operation(dict(
        slug=slug, title="t", description="d", enabled=True, target_host="",
        command_script='{"action":"restart","container_name":"test"}',
        args_schema_json='{"type":"object","additionalProperties":false,"properties":{}}',
        args_defaults_json="{}", timeout_seconds=60, start_delay_seconds=0, risk_level="low",
        category="restart")))
    assert check() == {"ops_catalog"}
    assert _notifies(engine, lambda: ops.update_operation(slug, {"enabled": False}))
    assert check() == {"ops_catalog"}

    artifact = f"pg-{uuid.uuid4().hex[:12]}"
    assert _notifies(engine, lambda: playground.insert({
        "id": artifact, "user_id": "u", "sender_bot_id": "b", "title": "t", "kind": "text",
        "mime": "text/plain", "size_bytes": 1, "inline_content": "x"}))
    assert check() == {"playground"}
    assert _notifies(engine, lambda: playground.revise(artifact, user_id="u", bot_id="b", values={
        "title": "t", "note": None, "kind": "text", "mime": "text/plain", "filename": None,
        "size_bytes": 1, "blob_key": None, "inline_content": "y"}))
    assert check() == {"playground"}
    for action in ("read", "archive", "trash", "restore"):
        assert _notifies(engine, lambda action=action: playground.set_state(artifact, "u", action))
        assert check() == {"playground"}, action
    assert _notifies(engine, lambda: playground.mark_expired(artifact, "u"))
    assert check() == {"playground"}

    row = utility_usage.build_row(caller="prompt_expansion", bot_id=None, model="m", box={},
                                  estimate={"input_tokens": 1}, elapsed_ms=1, outcome="ok")
    row["created_at"] = datetime.now(timezone.utc)
    assert _notifies(engine, lambda: utility_usage.record(row, engine=engine))
    assert check() == {"utility_usage"}
    assert check() == set()
