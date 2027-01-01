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
from llm_bawt.service.usage.spending import job_name
from tests.pg_isolation import require_test_db_config

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]

NOW = datetime(2026, 11, 8, 12, tzinfo=timezone.utc)
START, END = NOW - timedelta(days=3), NOW + timedelta(hours=1)


@pytest.fixture
def conn():
    engine = TurnLogStore(require_test_db_config()).engine
    with engine.connect() as connection:
        for table in ("api_balance_ledger", "utility_usage", "turn_logs", "media_models"):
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


def test_background_work_is_listed_by_job_and_still_adds_up(conn):
    def charge(entry, cost, model="m", **facts):
        charge_ledger_entry(conn, entry_id=entry, adapter=get_adapter("openrouter"), path="openrouter-chat",
                            created_at=NOW, cost=Decimal(cost), source=SOURCE_MAINTENANCE,
                            usage_json=json.dumps({"model": model, **facts}))

    def used(caller, tokens, *, late=0, estimated=False):
        conn.execute(text("INSERT INTO utility_usage (created_at, caller, model, input_tokens, output_tokens, estimated,"
                          " elapsed_ms, outcome) VALUES (:at, :caller, 'm@openrouter-chat', :tokens, 7, :estimated, 1, 'ok')"),
                     {"at": NOW + timedelta(seconds=late), "caller": caller, "tokens": tokens, "estimated": estimated})

    def tokens(n):
        return {"input_tokens": n, "cache_read_tokens": 0, "output_tokens": 7}

    conn.execute(text("INSERT INTO media_models (kind, provider, model_id, display_name) VALUES ('image', 'p', 'painter', 'P')"))
    charge("named", "0.01", job="recall", **tokens(1))  # its own name wins over any look-alike
    charge("matched", "0.02", **tokens(1))
    charge("script", "0.04", **tokens(2))
    charge("call", "0.08", kind="live_voice")
    charge("picture", "0.16", model="painter")
    charge("too-late", "0.32", **tokens(3))
    charge("guessed", "0.64", **tokens(4))
    used("title", 1, late=1)
    used("title", 1, late=4)
    used("robin-4435-trial", 2)
    used("title", 3, late=60)
    used("title", 4, estimated=True)

    by_job: dict = {}
    for row in charges(conn, start=START, end=END)["background"]:
        by_job[row["job"]] = by_job.get(row["job"], 0) + Decimal(row["cost_usd"])

    assert {job: float(cost) for job, cost in by_job.items()} == {
        "looking up past chats": 0.01, "chat titles": 0.02, "bot test scripts": 0.04, "live calls": 0.08,
        "pictures": 0.16, None: 0.96}


def test_tokens_add_up_with_cache_writes_as_fresh_input_and_unmeasured_ones_stay_unknown(conn):
    def charge(entry, model, **facts):
        charge_ledger_entry(conn, entry_id=entry, adapter=get_adapter("openrouter"), path="openrouter-chat",
                            created_at=NOW, cost=Decimal("0.01"), source=SOURCE_MAINTENANCE,
                            usage_json=json.dumps({"model": model, "job": "title", **facts}))

    def used(model, estimated, *counts):
        conn.execute(text("INSERT INTO utility_usage (created_at, caller, model, input_tokens, cache_read_tokens,"
                          " cache_write_tokens, output_tokens, estimated, elapsed_ms, outcome)"
                          " VALUES (:at, 'title', :model, :i, :r, :w, :o, :estimated, 1, 'ok')"),
                     {"at": NOW, "model": model, "estimated": estimated, **dict(zip("irwo", counts))})

    charge("a", "m", input_tokens=4, cache_read_tokens=100, cache_write_tokens=20, output_tokens=3)
    charge("b", "m", input_tokens=1, cache_read_tokens=0, output_tokens=2)
    charge("c", "m")
    charge("call", "voice", kind="live_voice")
    _charge(conn, "gone", "0.04")
    used("mine@ollama", False, 5, 50, 10, 1)
    used("mine@ollama", True, 900, 0, 0, 900)
    used("blank@ollama", False, 0, 0, 0, 0)

    found = charges(conn, start=START, end=END)

    def counts(row):
        return tuple(row[key] for key in ("fresh_input_tokens", "cache_read_tokens", "cache_write_tokens",
                                          "output_tokens", "uncounted"))
    unknown = (None, None, None, None, 1)
    assert {row["model"]: counts(row) for row in found["background"]} == {
        "m": (25, 100, 20, 5, 1), "voice": unknown, "mine": (15, 50, 10, 1, 1), "blank": unknown}
    assert [counts(row) for row in found["deleted"]] == [unknown]


def test_edges_split_the_charges_by_time_and_still_add_up(conn):
    middle = NOW - timedelta(days=1)
    for entry, at in (("a", START), ("b", middle - timedelta(microseconds=1)), ("c", middle), ("d", NOW)):
        _charge(conn, entry, "0.01", model="m", at=at)
    _call(conn, None, 0, model="mine@ollama", at=middle)

    def slots(edges):
        found = charges(conn, start=START, end=END, edges=edges)["background"]
        return sorted((row["model"], row["slot"], row["calls"]) for row in found)

    assert slots([START, middle]) == [("m", 0, 2), ("m", 1, 2), ("mine", 1, 1)]
    assert slots(None) == [("m", 0, 4), ("mine", 0, 1)]


def test_an_older_charge_that_could_be_two_jobs_names_none(conn):
    def pair(entry, tokens, at):
        charge_ledger_entry(conn, entry_id=entry, adapter=get_adapter("openrouter"), path="openrouter-chat",
                            created_at=at, cost=Decimal("0.01"), source=SOURCE_MAINTENANCE,
                            usage_json=json.dumps({"model": "m", "input_tokens": tokens, "cache_read_tokens": 0,
                                                   "output_tokens": 7}))

    def used(caller, tokens, at):
        conn.execute(text("INSERT INTO utility_usage (created_at, caller, model, input_tokens, output_tokens, estimated,"
                          " elapsed_ms, outcome) VALUES (:at, :caller, 'm@openrouter-chat', :tokens, 7, false, 1, 'ok')"),
                     {"at": at, "caller": caller, "tokens": tokens})

    soon, late = NOW + timedelta(seconds=2), NOW + timedelta(seconds=40)
    pair("either-job", 1, NOW)  # two jobs' calls look the same
    used("title", 1, NOW)
    used("dreams", 1, soon)
    pair("first", 2, NOW)  # the second charge's own call was recorded too late to be seen
    pair("second", 2, soon)
    used("title", 2, soon)
    used("dreams", 2, late)
    pair("sees-one", 4, NOW)  # its only call is also the nearest of a charge that could be two jobs
    pair("sees-both", 4, NOW + timedelta(seconds=4))
    used("title", 4, NOW + timedelta(seconds=3))
    used("dreams", 4, NOW + timedelta(seconds=12))
    pair("sure", 3, NOW)
    used("recall", 3, soon)

    calls = {row["job"]: row["calls"] for row in charges(conn, start=START, end=END)["background"]}

    assert calls == {None: 5, "looking up past chats": 1}


@pytest.mark.parametrize("second", range(12))
def test_an_older_charge_finds_its_call_at_any_moment_of_the_clock(conn, second):
    """The call may be written 2 s before to 10 s after its charge, both included."""
    at = NOW.replace(second=0, microsecond=0) + timedelta(seconds=second)
    offsets = [-2.001, -2, 0, 10, 10.001]
    for tokens, offset in enumerate(offsets):
        charge_ledger_entry(conn, entry_id=f"charge-{tokens}", adapter=get_adapter("openrouter"), path="openrouter-chat",
                            created_at=at, cost=Decimal("0.01"), source=SOURCE_MAINTENANCE,
                            usage_json=json.dumps({"model": "m", "input_tokens": tokens, "cache_read_tokens": 0,
                                                   "output_tokens": 7}))
        conn.execute(text("INSERT INTO utility_usage (created_at, caller, model, input_tokens, output_tokens, estimated,"
                          " elapsed_ms, outcome) VALUES (:at, 'recall', 'm@openrouter-chat', :tokens, 7, false, 1, 'ok')"),
                     {"at": at + timedelta(seconds=offset), "tokens": tokens})

    calls = {row["job"]: row["calls"] for row in charges(conn, start=START, end=END)["background"]}

    assert calls == {"looking up past chats": 3, None: 2}


@pytest.mark.parametrize("caller, name", [
    ("task2305_probe", "bot test scripts"), ("task-3470-check", "bot test scripts"), ("robin-4342", "bot test scripts"),
    ("someones-app", "other background work"), ("llm_complete", None), (None, None)])
def test_only_a_known_job_is_shown_by_its_own_name(caller, name):
    assert job_name(caller) == name


def test_only_deleted_chats_are_added_to_the_kept_ones(conn):
    conn.execute(text("INSERT INTO turn_logs (id, created_at, path, stream, status, model, bot_id)"
                      " VALUES ('kept', :at, '/', false, 'ok', 'm@openrouter-chat', 'robin')"), {"at": NOW})
    _charge(conn, "kept", "3")
    _charge(conn, "kept#earlier", "2")  # the same turn, before it moved to the fallback account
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
