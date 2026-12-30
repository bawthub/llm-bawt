"""TASK-4436: what this install spent over a period, chat and background together."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import text

from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.service.usage import get_adapter, spending
from llm_bawt.service.usage.balance import SOURCE_MAINTENANCE, charge_ledger_entry
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

NOW = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
TABLES = ("api_balance_ledger", "utility_usage", "turn_logs")


@pytest.fixture
def conn():
    engine = TurnLogStore(require_test_db_config()).engine
    with engine.connect() as connection:
        for table in TABLES:
            connection.execute(text(f"DELETE FROM {table}"))
        yield connection
        connection.rollback()


def _charge(conn, entry, cost, *, at=NOW, model=None):
    charge_ledger_entry(
        conn, entry_id=entry, adapter=get_adapter("openrouter"), path="openrouter-chat", created_at=at,
        cost=None if cost is None else Decimal(cost), source=SOURCE_MAINTENANCE if model else "chat",
        usage_json=f'{{"model": "{model}"}}' if model else None)


def _turn(conn, turn_id, model):
    conn.execute(text("INSERT INTO turn_logs (id, created_at, path, stream, status, model, bot_id)"
                      " VALUES (:id, :at, '/', false, 'ok', :model, 'private-bot')"),
                 {"id": turn_id, "at": NOW, "model": model})


def _job(conn, caller, model, cost, outcome="ok"):
    conn.execute(text("INSERT INTO utility_usage (created_at, caller, model, estimated, elapsed_ms, outcome, cost_usd)"
                      " VALUES (:at, :caller, :model, false, 1, :outcome, :cost)"),
                 {"at": NOW, "caller": caller, "model": model, "cost": cost, "outcome": outcome})


def test_chat_and_background_add_up_and_unknown_prices_are_counted(conn):
    _turn(conn, "kept", "m1@openrouter-chat")
    _turn(conn, "custom", "mine@openai-compatible")
    _charge(conn, "kept", "0.03")
    _charge(conn, "deleted", "0.01")
    _charge(conn, "cut-off", None)
    _charge(conn, "bg", "0.002", model="m2")
    _charge(conn, "earlier", "5", at=NOW - timedelta(days=2))
    _job(conn, "title", "m2@openrouter-chat", 0.002)
    _job(conn, "recall", "m2@openrouter-chat", None, "timeout")
    _job(conn, "private-bot", "m2@openrouter-chat", 0.001)
    _job(conn, "secret-project", "m2@openrouter-chat", 0.0005)
    _job(conn, "recall", "sub@openai-oauth", 9)  # what a subscription call would have cost: not spent

    found = spending.spending(conn, start=NOW - timedelta(hours=1), end=NOW + timedelta(hours=1),
                              unknown_refs=["mine@openai-compatible"], paths=["openrouter-chat"])

    assert found["recorded_total_usd"] == 0.042 and found["by_provider"] == {"openrouter": 0.042}
    assert found["chat"] == {"cost_usd": 0.04, "replies": 4, "without_a_known_price": 2}
    assert found["background"] == {"cost_usd": 0.002, "calls": 2, "without_a_known_price": 1}
    assert [(m["model"], m["kind"], m["cost_usd"]) for m in found["by_model"]] == [
        ("m1", "chat", 0.03), (spending.DELETED_CHAT_MODEL, "chat", 0.01), ("m2", "background", 0.002)]
    assert found["background_jobs"] == [
        {"job": "chat titles", "calls": 1, "cost_usd": 0.002},
        {"job": spending.OTHER_JOBS, "calls": 2, "cost_usd": 0.0015}]
    assert "private-bot" not in str(found) and "secret" not in str(found)


def test_a_reply_paid_on_two_accounts_is_one_reply_under_both_models(conn):
    _turn(conn, "moved", "m2@openrouter-chat")
    _charge(conn, "moved", "0.03")
    charge_ledger_entry(
        conn, entry_id="moved#earlier", adapter=get_adapter("openrouter"), path="openrouter-chat",
        created_at=NOW, cost=Decimal("0.01"), usage_json='{"model": "m1"}')

    found = spending.spending(conn, start=NOW - timedelta(hours=1), end=NOW + timedelta(hours=1),
                              unknown_refs=[], paths=[])

    assert found["chat"] == {"cost_usd": 0.04, "replies": 1, "without_a_known_price": 0}
    assert [(m["model"], m["cost_usd"]) for m in found["by_model"]] == [("m2", 0.03), ("m1", 0.01)]


@pytest.mark.parametrize("late, early", [(None, None), (None, "0.01"), ("0.03", None)])
def test_a_reply_missing_a_price_on_either_account_is_one_reply_without_a_price(conn, late, early):
    _turn(conn, "moved", "m2@openrouter-chat")
    _charge(conn, "moved", late)
    charge_ledger_entry(
        conn, entry_id="moved#earlier", adapter=get_adapter("openrouter"), path="openrouter-chat",
        created_at=NOW, cost=early and Decimal(early), usage_json='{"model": "m1"}')

    found = spending.spending(conn, start=NOW - timedelta(hours=1), end=NOW + timedelta(hours=1),
                              unknown_refs=[], paths=[])

    assert (found["chat"]["replies"], found["chat"]["without_a_known_price"]) == (1, 1)
    assert {m["model"]: m["without_a_known_price"] for m in found["by_model"]} == {
        "m2": int(late is None), "m1": int(early is None)}


def test_nothing_spent_is_zero(conn):
    found = spending.spending(conn, start=NOW - timedelta(hours=1), end=NOW, unknown_refs=[], paths=[])
    assert found["recorded_total_usd"] == 0 and found["chat"]["replies"] == 0 and found["by_model"] == []
