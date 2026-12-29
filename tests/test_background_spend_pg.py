"""TASK-1733 PostgreSQL contract: background (maintenance) calls move the balance.

A priced background call charges its provider's counter once; replaying the same
response charges nothing; a recount neither drops nor double-counts it; an
unpriced one makes the balance unknown; per-day spend splits chat from
maintenance.
"""
from __future__ import annotations

import asyncio
import base64
import threading
import uuid
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from types import SimpleNamespace

import httpx
import pytest
from sqlalchemy import text

from llm_bawt.media.clients.grok_media import GrokMediaClient
from llm_bawt.media.clients.openai_images import OpenAIImageClient
from llm_bawt.ops.reconciler import JobCreatedWaiter
from llm_bawt.utils.commit_wake import WAKE_CHANNEL
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.service.usage.background_spend import BackgroundSpendRecorder
from llm_bawt.service.usage.balance import ApiBalanceStore, anchored_balance
from tests.pg_isolation import require_test_db_config
from tests.support.terminal_turns import end_turn

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

PROVIDER = "xai"
PATH = {"key": "xai-chat", "vendor": "xai", "protocol": "chat-completions",
        "auth_mechanism": "api-key", "engine_kind": None}


@pytest.fixture
def rig(monkeypatch):
    # These cases exercise manual-anchor accounting, not management reporting.
    from llm_bawt.service.usage.adapters.xai import XaiUsageAdapter

    monkeypatch.setattr(XaiUsageAdapter, "_management_connection", lambda _self: None)
    store = TurnLogStore(require_test_db_config())
    bot = f"testbgs{uuid.uuid4().hex[:12]}"

    def wipe():
        with store.engine.begin() as conn:
            conn.execute(text("DELETE FROM api_balance_ledger"))
            conn.execute(text("DELETE FROM api_balances"))
            conn.execute(text("DELETE FROM turn_logs WHERE bot_id=:bot"), {"bot": bot})

    wipe()
    try:
        yield store, ApiBalanceStore(store.engine), bot
    finally:
        wipe()


def _recorder(rig, pricing=None):
    return BackgroundSpendRecorder({"access_path": "xai-chat", "model_key": "grok-4.3", "pricing": pricing},
                                   engine_getter=lambda: rig[0].engine)


def _response(ticks=None, rid=None):
    usage = {"prompt_tokens": 1000, "completion_tokens": 100}
    if ticks is not None:
        usage["cost_in_usd_ticks"] = ticks
    return {"id": rid or f"resp-{uuid.uuid4().hex}", "usage": usage}


def _chat_turn(rig, cost):
    store, _balances, bot = rig
    turn_id = f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt)
            VALUES (:id, :created, '/test', false, :bot, 'bg-user', 'streaming', 'test')
        """), {"id": turn_id, "bot": bot, "created": datetime.now(timezone.utc)})
    end_turn(store, turn_id, status="ok", end_reason="stop",
                      token_usage={"input_tokens": 1, "output_tokens": 1, "access_path": PATH,
                                   "total_cost_usd": cost})


def _counter(rig):
    row = rig[1].read(PROVIDER)
    return row.spent_usd, row.unpriced_turns


def test_background_call_moves_remaining_and_replay_charges_nothing(rig):
    rig[1].set_anchor(PROVIDER, Decimal("50"))
    response = _response(ticks=2_500_000_000)  # $0.25
    _recorder(rig)(response)
    assert _counter(rig) == (Decimal("0.25"), 0)
    _recorder(rig)(response)  # same provider response id
    assert _counter(rig) == (Decimal("0.25"), 0)
    balance, reason = anchored_balance(rig[1].read(PROVIDER), None)
    assert reason is None and balance.remaining_usd == pytest.approx(49.75)
    with rig[0].engine.connect() as conn:
        row = conn.execute(text("SELECT source, access_path_key, usage_json FROM api_balance_ledger")).one()
    assert row.source == "maintenance" and row.access_path_key == "xai-chat"
    assert '"reasoning_tokens"' in row.usage_json and '"provider_reported"' in row.usage_json


def test_catalog_pricing_prices_a_call_without_reported_cost(rig):
    rig[1].set_anchor(PROVIDER, Decimal("50"))
    _recorder(rig, pricing={"input": 1.25, "output": 2.5})(_response())
    assert _counter(rig) == (Decimal("0.00150000"), 0)


def test_recount_keeps_background_entries_without_double_counting(rig):
    rig[1].set_anchor(PROVIDER, Decimal("50"))
    _recorder(rig)(_response(ticks=10_000_000_000))  # $1
    _chat_turn(rig, 0.5)
    assert _counter(rig) == (Decimal("1.5"), 0)
    with rig[0].engine.begin() as conn:
        conn.execute(text("UPDATE api_balances SET spent_usd=999"))
    assert rig[1].recount(PROVIDER).spent_usd == Decimal("1.5")
    assert rig[1].recount(PROVIDER).spent_usd == Decimal("1.5")


def test_unpriced_background_call_is_counted_as_uncounted_not_free(rig):
    rig[1].set_anchor(PROVIDER, Decimal("50"))
    _recorder(rig)(_response())
    assert _counter(rig) == (Decimal(0), 1)
    balance, reason = anchored_balance(rig[1].read(PROVIDER), None)
    assert reason is None and (balance.remaining_usd, balance.unpriced_turns) == (50.0, 1)


def test_daily_spend_splits_chat_from_maintenance(rig):
    since = datetime.now(timezone.utc) - timedelta(days=1)
    _recorder(rig)(_response(ticks=10_000_000_000))
    _recorder(rig)(_response())
    _chat_turn(rig, 0.5)
    today = datetime.now(timezone.utc).replace(hour=0, minute=0, second=0, microsecond=0)
    days = rig[1].daily_spend(PROVIDER, since=since, start=today)
    assert len(days) == 1
    assert (days[0].chat_usd, days[0].maintenance_usd, days[0].unpriced_calls) == (0.5, 1.0, 1)
    assert days[0].date == today.strftime("%Y-%m-%d")


# -- pictures and videos (TASK-4128) -------------------------------------------

PNG = base64.b64encode(b"png").decode()
# Usage as OpenAI returned it for gpt-image-2 on 2026-12-25.
PLAIN = {"input_tokens": 13, "input_tokens_details": {"image_tokens": 0, "text_tokens": 13},
         "output_tokens": 196, "output_tokens_details": {"image_tokens": 196, "text_tokens": 0}}
WITH_PHOTO = {**PLAIN, "input_tokens": 1037, "input_tokens_details": {"image_tokens": 1024, "text_tokens": 13}}


@pytest.fixture
def no_service(private_app_pg, monkeypatch):
    """The MCP process, where a bot's pictures are made: no app service exists."""
    monkeypatch.setattr("llm_bawt.service.dependencies._service", None)
    monkeypatch.setattr("llm_bawt.utils.config.Config", lambda: private_app_pg)
    monkeypatch.setattr("llm_bawt.media.models.Config", lambda: private_app_pg)


def _openai_picture(body, *, status=200, model="gpt-image-2", source=None):
    async def run():
        client = OpenAIImageClient(api_key="test", base_url="https://openai.test/v1")
        client._client._transport = httpx.MockTransport(lambda _r: httpx.Response(status, json=body))
        try:
            return await client.generate("a dog", "image", model, source_image=source)
        finally:
            await client.close()

    return asyncio.run(run())


def _openai_counter(rig):
    row = rig[1].read("openai_api")
    return row.spent_usd, row.unpriced_turns


@pytest.mark.parametrize("usage,source,cost", [
    (PLAIN, None, "0.005945"),  # 13 x $5 + 196 x $30, per million
    (WITH_PHOTO, f"data:image/png;base64,{PNG}", "0.014137"),  # plus 1024 x $8
])
def test_each_openai_picture_charges_its_cost_once(rig, no_service, usage, source, cost):
    rig[1].set_anchor("openai_api", Decimal("50"))
    body = {"data": [{"b64_json": PNG}], "usage": usage}
    _openai_picture(body, source=source)
    assert _openai_counter(rig) == (Decimal(cost), 0)
    _openai_picture(body, source=source)  # identical answer, but a second picture
    assert _openai_counter(rig) == (Decimal(cost) * 2, 0)


@pytest.mark.parametrize("body,model", [
    ({"data": [{"b64_json": PNG}]}, "gpt-image-2"),  # no usage
    ({"data": [{"b64_json": PNG}], "usage": PLAIN}, "gpt-image-unknown"),  # no known price
    ({"data": [{"b64_json": PNG}], "usage": {
        **PLAIN, "output_tokens": 206, "output_tokens_details": {"image_tokens": 196, "text_tokens": 10}}},
     "gpt-image-2"),  # text output has no published rate
])
def test_a_picture_without_a_known_price_is_unpriced_not_free(rig, no_service, body, model):
    rig[1].set_anchor("openai_api", Decimal("50"))
    _openai_picture(body, model=model)
    assert _openai_counter(rig) == (Decimal(0), 1)


def test_a_failed_picture_is_charged_only_when_openai_reports_usage(rig, no_service):
    rig[1].set_anchor("openai_api", Decimal("50"))
    with pytest.raises(httpx.HTTPStatusError):
        _openai_picture({"error": {"message": "refused"}}, status=400)
    assert _openai_picture({"data": []}).status == "failed"
    assert _openai_counter(rig) == (Decimal(0), 0)
    assert _openai_picture({"data": [], "usage": PLAIN}).status == "failed"
    assert _openai_counter(rig) == (Decimal("0.005945"), 0)


def test_grok_pictures_and_videos_charge_the_cost_xai_reports(rig, no_service):
    rig[1].set_anchor(PROVIDER, Decimal("50"))
    cost = {"usage": {"cost_in_usd_ticks": 500_000_000}}  # $0.05

    def answer(request):
        if request.method == "GET":
            return httpx.Response(200, json={"status": "done", "video": {"url": "https://x.test/v.mp4"}, **cost})
        return httpx.Response(200, json={"data": [{"url": "https://x.test/1.jpg"}], **cost})

    async def run():
        client = GrokMediaClient(api_key="test", base_url="https://xai.test/v1")
        client._client._transport = httpx.MockTransport(answer)
        try:
            await client.generate("a dog", "image", "grok-imagine-image-2.0", resolution="1k")
            await client.poll_status("job-1")
            await client.poll_status("job-1")  # a repeated check of one finished video
        finally:
            await client.close()

    asyncio.run(run())
    assert _counter(rig) == (Decimal("0.1"), 0)


def test_a_picture_made_outside_the_app_process_pushes_the_new_balance(rig, no_service, monkeypatch):
    from llm_bawt.service.state_events import StateWatcher
    from llm_bawt.service.usage import usage_push

    pushed = []
    monkeypatch.setattr(usage_push, "request_usage_push", pushed.append)
    rig[1].set_anchor("openai_api", Decimal("50"))
    watcher = StateWatcher(SimpleNamespace(), rig[0].engine)
    watcher._last = watcher._read()
    waiter = JobCreatedWaiter(rig[0].engine, channel=WAKE_CHANNEL)
    stop = threading.Event()
    try:
        waiter.wait(stop, 0.05)  # connect and LISTEN
        _openai_picture({"data": [{"b64_json": PNG}], "usage": PLAIN})
        assert waiter.wait(stop, 2)
    finally:
        waiter.close()
    assert asyncio.run(watcher.check()) == set()  # not a browser topic
    assert pushed == ["openai-api"]
    asyncio.run(watcher.check())
    assert pushed == ["openai-api"]  # once per charge


def test_a_charge_keeps_the_bot_and_the_job_its_call_was_made_for(rig):
    """The Usage page hides a private bot's charge by this name, and lists background work by job."""
    from llm_bawt.service.usage import utility_usage

    with utility_usage.capture("robin", "title"):
        _recorder(rig)(_response(ticks=1, rid="for-robin"))
    _recorder(rig)(_response(ticks=1, rid="for-nobody"))

    with rig[0].engine.connect() as conn:
        rows = conn.execute(text("SELECT usage_json::jsonb ->> 'bot_id', usage_json::jsonb ->> 'job'"
                                 " FROM api_balance_ledger")).all()
    assert sorted(map(tuple, rows), key=str) == [("robin", "title"), (None, None)]
