"""TASK-4556: background and deleted-chat charges, by the key that paid and the bot that asked."""
from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal

import pytest
from sqlalchemy import text

from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.service.usage import get_adapter
from llm_bawt.service.usage.balance import SOURCE_CHAT, SOURCE_MAINTENANCE, charge_ledger_entry
from llm_bawt.service.usage.charges import charges
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

NOW = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
START, END = NOW - timedelta(days=3), NOW + timedelta(hours=1)


@pytest.fixture
def conn():
    engine = TurnLogStore(require_test_db_config()).engine
    with engine.connect() as connection:
        for table in ("api_balance_ledger", "utility_usage", "turn_logs"):
            connection.execute(text(f"DELETE FROM {table}"))
        connection.execute(text("DELETE FROM runtime_settings WHERE key LIKE 'provider_connection:%'"))
        connection.execute(text("DELETE FROM access_paths"))
        for key, vendor, auth in (("openrouter-chat", "openrouter", "api-key"), ("ollama", "local", "none"),
                                  ("anthropic-oauth", "anthropic", "oauth")):
            connection.execute(text("INSERT INTO access_paths (key, vendor, protocol, auth_mechanism)"
                                    " VALUES (:key, :vendor, 'chat-completions', :auth)"),
                               {"key": key, "vendor": vendor, "auth": auth})
        yield connection
        connection.rollback()


def _charge(conn, entry, cost, *, model=None, at=NOW, bot=None):
    charge_ledger_entry(
        conn, entry_id=entry, adapter=get_adapter("openrouter"), path="openrouter-chat", created_at=at,
        cost=None if cost is None else Decimal(cost), source=SOURCE_MAINTENANCE if model else SOURCE_CHAT,
        usage_json=json.dumps({"model": model, **({"bot_id": bot} if bot else {})}) if model else None)


def _call(conn, bot, cost, *, model="m@openrouter-chat", at=NOW, outcome="ok"):
    conn.execute(text("INSERT INTO utility_usage (created_at, caller, bot_id, model, estimated, elapsed_ms, outcome,"
                      " cost_usd) VALUES (:at, 'title', :bot, :model, :failed, 1, :outcome, :cost)"),
                 {"at": at, "bot": bot, "model": model, "cost": cost, "outcome": outcome,
                  "failed": outcome != "ok"})


def _key(conn, provider, **value):
    conn.execute(text("INSERT INTO runtime_settings (scope_type, scope_id, key, value_json, updated_at)"
                      " VALUES ('global', '*', :key, :value, now())"),
                 {"key": f"provider_connection:{provider}", "value": json.dumps({"status": "connected", **value})})


def _read(conn):
    found = charges(conn, start=START, end=END)
    return found, {(r["model"], r["bot_id"]): (r["calls"], r["unpriced"], r["cost_usd"] and float(r["cost_usd"]))
                   for r in found["background"]}


def test_a_call_in_both_records_counts_once_whichever_bot_made_it(conn):
    for entry, bot, cost in (("a", "robin", "0.02"), ("b", None, "0.01")):
        _charge(conn, entry, cost, model="m", bot=bot)
        _call(conn, bot, cost)
    _charge(conn, "private", "0.5", model="m", bot="private", at=END - timedelta(seconds=1))
    _call(conn, "private", "0.5", at=END + timedelta(seconds=1))  # its two records fall either side of the end
    _charge(conn, "picture", "0.07", model="painter")
    _charge(conn, "unmeasured", None, model="m")
    _charge(conn, "outside", "9", model="m", at=START - timedelta(seconds=1))

    found, rows = _read(conn)

    assert rows == {("m", "robin"): (1, 0, 0.02), ("m", None): (2, 1, 0.01), ("painter", None): (1, 0, 0.07),
                    ("m", "private"): (1, 0, 0.5)}


def test_a_path_without_a_ledger_is_read_from_the_call_records(conn):
    _call(conn, "robin", 0, model="mine@ollama")
    _call(conn, "private", 0, model="mine@ollama")
    _call(conn, None, None, model="s@anthropic-oauth")
    _call(conn, None, None, model="s@anthropic-oauth", outcome="error")  # nothing came back: nothing to price

    found, rows = _read(conn)

    assert rows == {("mine", "robin"): (1, 0, 0.0), ("s", None): (1, 1, None), ("mine", "private"): (1, 0, 0.0)}


def test_only_deleted_chats_are_added_to_the_kept_ones(conn):
    conn.execute(text("INSERT INTO turn_logs (id, created_at, path, stream, status, model, bot_id)"
                      " VALUES ('kept', :at, '/', false, 'ok', 'm@openrouter-chat', 'robin')"), {"at": NOW})
    _charge(conn, "kept", "3")
    _charge(conn, "gone", "0.04")
    _charge(conn, "gone-unpriced", None)

    found, rows = _read(conn)

    assert rows == {}
    assert [(r["path"], r["calls"], r["unpriced"], float(r["cost_usd"])) for r in found["deleted"]] == [
        ("openrouter-chat", 2, 1, 0.04)]


def test_a_charge_from_before_the_key_was_connected_belongs_to_an_earlier_key(conn):
    since = NOW - timedelta(days=1)
    _key(conn, "openrouter", connected_at=since.isoformat())
    _charge(conn, "old", "1", model="m", at=since - timedelta(minutes=1))
    _charge(conn, "new", "2", model="m", at=since)

    found, _ = _read(conn)

    assert {r["earlier_key"]: float(r["cost_usd"]) for r in found["background"]} == {True: 1.0, False: 2.0}
    path = found["paths"]["openrouter-chat"]
    assert (path["kind"], path["key_name"]) == ("api", None)  # one unnamed key needs no name


def test_two_keys_of_a_provider_have_names_and_a_removed_one_keeps_its_own(conn):
    _key(conn, "openrouter")
    _key(conn, "openrouter-2", meta={"name": "Work", "removed": True})

    paths = _read(conn)[0]["paths"]

    assert paths["openrouter-chat"]["key_name"] == "Account 1"
    assert paths["openrouter-chat-2"] == {"kind": "api", "vendor": "openrouter", "key_name": "Work", "connected_at": None}
    assert paths["anthropic-oauth"]["kind"] == "subscription"
    assert paths["ollama"]["kind"] == "local"


def _bot(conn, slug):
    conn.execute(text("INSERT INTO bot_profiles (slug, name, description, system_prompt, requires_memory, voice_optimized,"
                      " uses_tools, uses_search, uses_home_assistant, created_at, updated_at)"
                      " VALUES (:slug, :slug, '', '', false, false, false, false, false, now(), now())"), {"slug": slug})


def test_a_recorded_bot_id_is_its_bot_now_after_a_rename_and_deleted_only_when_none_is_left(conn):
    for slug in ("here", "second-name", "adopter"):
        _bot(conn, slug)
    conn.execute(text("INSERT INTO bot_slug_aliases (old_slug, bot_slug, renamed_from) VALUES"
                      " ('firstname', 'second-name', 'first-name'), ('retired', 'adopter', NULL)"))
    for old, new, status in (("oldest", "first-name", "done"), ("here", "elsewhere", "pending"),
                             ("gone-too", "gone-later", "done")):
        conn.execute(text("INSERT INTO bot_renames (old_slug, new_slug, old_name, new_name, status, requested_by)"
                          " VALUES (:old, :new, :old, :new, :status, 'person')"), {"old": old, "new": new, "status": status})
    for bot in ("here", "first-name", "oldest", "retired", "gone-too", "gone", None):
        _charge(conn, f"c-{bot}", "0.01", model="m", bot=bot)
    conn.execute(text("INSERT INTO turn_logs (id, created_at, path, stream, status, model, bot_id) VALUES"
                      " ('t1', :at, '/', false, 'ok', 'm@ollama', 'gone-chat'),"
                      " ('t2', :old, '/', false, 'ok', 'm@ollama', 'gone-before')"), {"at": NOW, "old": START - timedelta(1)})

    found, rows = _read(conn)

    assert found["bots"] == {
        "renamed": {"first-name": "second-name", "oldest": "second-name", "retired": "adopter"},
        "deleted": ["gone", "gone-chat", "gone-too"]}
    assert sum(cost for _, _, cost in rows.values()) == pytest.approx(0.07)  # naming a bot drops no charge
