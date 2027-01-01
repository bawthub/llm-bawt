"""TASK-3918: a message starts fresh once the session's prompt cache expired, whoever sent it."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.session_lifecycle import auto_new, cache_expiry as expiry_module
from llm_bawt.service.session_lifecycle.auto_new import (
    AutoNewDecision, auto_new_source_allowed, cache_expired_due, fresh_session_due,
)
from llm_bawt.service.session_lifecycle.cache_expiry import CacheExpiry, cache_expiry
from llm_bawt.setting_definitions import SETTING_DEFINITIONS

LAST_USE = 1_000_000.0
KEY = "agent_auto_new_cache_expired"
MIN_KEY = "agent_auto_new_cache_min_tokens"


def turn(turn_id="t1", *, ended=LAST_USE + 40, observed=LAST_USE, record=True, **fields):
    cache = {"route": "native", "sdk_ttl": "5m", **fields}
    if observed is not None:
        cache["observed_at_ms"] = int(observed * 1000)
    return {"id": turn_id, "ended_at": datetime.fromtimestamp(ended, timezone.utc),
            "token_usage_json": json.dumps({"prompt_cache": cache}) if record else None}


def expires(turns, *, configured=None, native=True):
    found = cache_expiry(turns, configured_ttl=configured, native_model=native)
    return found.expires_at if found else None


def test_the_setting_is_a_per_bot_switch_that_ships_off():
    switch = SETTING_DEFINITIONS[KEY]
    assert (switch.type, switch.default, switch.applies_to) == ("bool", False, ("agent",))


@pytest.mark.parametrize(("fields", "seconds"), [
    ({"sdk_ttl": "5m"}, 300), ({"sdk_ttl": "1h"}, 3600),
    # The provider's own report wins over the TTL we asked for.
    ({"sdk_ttl": "1h", "written_ttl": "5m"}, 300), ({"sdk_ttl": "unset", "written_ttl": "1h"}, 3600),
])
def test_expiry_counts_from_the_last_cache_use(fields, seconds):
    # The configured TTL never overrides what the turn ran with.
    assert expires([turn(**fields)], configured="1h") == LAST_USE + seconds


@pytest.mark.parametrize("turns", [
    [], [turn(sdk_ttl="unset")], [turn(route="proxy", sdk_ttl="not_applicable")],
    [turn("failed", record=False), turn(route="proxy", sdk_ttl="not_applicable")],
])
def test_unknown_expiry_is_not_guessed(turns):
    assert expires(turns, configured="5m") is None


def test_a_later_turn_without_a_record_only_extends_the_expiry():
    later = turn("failed", ended=LAST_USE + 900, record=False)
    assert expires([later, turn()]) == LAST_USE + 900 + 300
    assert expires([turn(observed=None)]) == LAST_USE + 40 + 300


def used_at(offset, turn_id="t", **fields):
    at = LAST_USE + offset
    return turn(turn_id, ended=at + 5, observed=at, started_at_ms=int((at - 10) * 1000), **fields)


@pytest.mark.parametrize("hour_turn", [
    {"sdk_ttl": "1h"}, {"sdk_ttl": "1h", "written_ttl": "1h"}, {"sdk_ttl": "unset"},
])
@pytest.mark.parametrize("later", [{}, {"written_ttl": "5m"}])
def test_a_5m_turn_keeps_a_live_one_hour_prefix(hour_turn, later):
    # The read renews the hour, and so does a chain of them.
    first = used_at(0, **hour_turn)
    assert expires([used_at(60, **later), first]) == LAST_USE + 60 + 3600
    chain = [used_at(6000, **later), used_at(3000, **later), first]
    assert expires(chain) == LAST_USE + 6000 + 3600
    # No record: it only extends.
    assert expires([turn("failed", ended=LAST_USE + 90, record=False),
                    used_at(60, **later), first]) == LAST_USE + 90 + 3600


def test_an_expired_or_foreign_one_hour_prefix_does_not_count():
    assert expires([used_at(3700), used_at(0, sdk_ttl="1h")]) == LAST_USE + 3700 + 300
    assert expires([used_at(60), used_at(0, route="proxy", sdk_ttl="not_applicable")]) == LAST_USE + 360
    # Asked for an hour, but the provider wrote five minutes.
    assert expires([used_at(60), used_at(0, sdk_ttl="1h", written_ttl="5m")]) == LAST_USE + 360


def test_no_record_at_all_uses_the_resolved_ttl_for_a_native_model():
    bare = [turn(record=False)]
    assert expires(bare, configured="1h") == LAST_USE + 40 + 3600
    assert expires(bare, configured=None) is None
    assert expires(bare, configured="1h", native=False) is None


@pytest.fixture
def rows(monkeypatch):
    stored: dict = {}

    class Store:
        def __init__(self, config):
            self.engine = object()

        def get_scope_settings(self, scope_type, scope_id):
            return dict(stored.get((scope_type, scope_id), {}))

        def get_value(self, scope_type, scope_id, key):
            return self.get_scope_settings(scope_type, scope_id).get(key)

    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsStore", Store)
    monkeypatch.setattr(expiry_module, "session_cache_expiry",
                        lambda *_a, **_kw: CacheExpiry(LAST_USE, 300, "t1"))
    session_size(monkeypatch, 250_000)
    return stored


def session_size(monkeypatch, resident, *, session="s1", error=None):
    health = Mock(return_value={"session_id": session, "resident_prompt_tokens": resident},
                  side_effect=error)
    monkeypatch.setattr("llm_bawt.agent_context.AgentContextStore",
                        lambda _config: SimpleNamespace(health=health))


def due(now=LAST_USE + 300, *, backend="claude-code", binding=None):
    llm = SimpleNamespace(client=SimpleNamespace(_bot_config={"model": "claude-fixture"}))
    return cache_expired_due(
        SimpleNamespace(config=SimpleNamespace()), llm, bot_id="sample", user_id="u",
        backend_name=backend, thread_binding=binding or {"thread_session_id": "s1"}, now=now)


@pytest.mark.parametrize(("global_value", "bot_value", "rotates"), [
    (None, None, False), (True, None, True), (True, False, False), (False, True, True),
])
def test_global_value_with_a_bot_override_both_ways(rows, global_value, bot_value, rotates):
    if global_value is not None:
        rows[("global", "*")] = {KEY: global_value}
    if bot_value is not None:
        rows[("bot", "sample")] = {KEY: bot_value}
    assert (due() is not None) is rotates


def test_rotates_only_from_the_moment_of_expiry(rows):
    rows[("global", "*")] = {KEY: True}
    assert due(LAST_USE + 299.9) is None
    decision = due(LAST_USE + 300)
    assert (decision.reason, decision.usage_turn_id, decision.idle_seconds) == ("cache_expired", "t1", 300)


def test_threads_other_backends_and_failed_reads_keep_the_session(rows, monkeypatch):
    rows[("global", "*")] = {KEY: True}
    assert due(binding={"thread_session_id": "s1", "explicit_thread": True}) is None
    assert due(backend="codex") is None
    monkeypatch.setattr(expiry_module, "session_cache_expiry", Mock(side_effect=RuntimeError("db")))
    assert due() is None


@pytest.mark.parametrize(("minimum", "resident", "rotates"), [
    (None, 99_999, False), (None, 100_000, False), (None, 100_001, True),
    (40_000, 54_000, True), (0, 10, True), (0, None, True), (None, None, False),
])
def test_only_a_session_over_the_minimum_size_starts_fresh(rows, monkeypatch, minimum, resident, rotates):
    rows[("global", "*")] = {KEY: True}
    if minimum is not None:
        rows[("global", "*")][MIN_KEY] = minimum
    session_size(monkeypatch, resident)
    assert (due() is not None) is rotates


def test_the_decision_carries_the_size_and_an_unreadable_one_keeps_the_session(rows, monkeypatch):
    rows[("global", "*")] = {KEY: True}
    assert due().resident_tokens == 250_000
    session_size(monkeypatch, 250_000, session="another")
    assert due() is None
    session_size(monkeypatch, 250_000, error=RuntimeError("db"))
    assert due() is None


def test_the_minimum_size_is_global_only():
    size = SETTING_DEFINITIONS[MIN_KEY]
    assert (size.type, size.default, size.applies_to) == ("int", 100_000, ())


def _service(producer, author="user"):
    record = SimpleNamespace(metadata={"_request_identity_producer": producer},
                             author=SimpleNamespace(entity_type=author))
    return SimpleNamespace(dispatcher=SimpleNamespace(
        store=SimpleNamespace(get=lambda _id: record)))


@pytest.mark.parametrize(("producer", "author", "allowed"), [
    ("ordinary", "user", True), ("ordinary", "bot", True), ("bot", "bot", True),
    ("bot", "user", True), ("schedule", "bot", True), ("retry", "user", False),
    ("retry", "bot", False), ("setup", "bot", False), ("maintenance", "user", False),
])
def test_what_a_turn_resumes_decides_not_who_sent_it(producer, author, allowed):
    request = SimpleNamespace(inter_bot_delivery_id="d1")
    assert auto_new_source_allowed(_service(producer, author), request) is allowed


def test_a_turn_only_its_session_can_make_sense_of_keeps_it():
    assert auto_new_source_allowed(None, SimpleNamespace())
    # A native tool approval; an MCP result carries its payload and its session.
    assert not auto_new_source_allowed(None, SimpleNamespace(_internal_approval_claim=("r", "t")))
    assert auto_new_source_allowed(None, SimpleNamespace(
        _internal_approval_claim=("r", "t"), continuation_payload=object()))
    answer = SimpleNamespace(answered_question_id="q1", inter_bot_delivery_id="d1")
    assert not auto_new_source_allowed(_service("ordinary"), answer)


def test_the_shared_decision_includes_an_expired_cache(monkeypatch):
    expired = AutoNewDecision(0, 0, 0, 0, "t1", reason="cache_expired")
    monkeypatch.setattr(auto_new, "idle_gap_due", lambda *_a, **_kw: None)
    monkeypatch.setattr(auto_new, "idle_gap_hours", lambda *_a, **_kw: 0)
    monkeypatch.setattr(auto_new, "auto_new_due", lambda *_a, **_kw: None)
    monkeypatch.setattr(auto_new, "cache_expired_due", lambda *_a, **_kw: expired)
    decision = fresh_session_due(None, None, bot_id="b", user_id="u", backend_name="claude-code",
                                 thread_binding=None, is_agent=True)
    assert decision is expired
