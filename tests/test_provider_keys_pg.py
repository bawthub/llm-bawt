"""TASK-4548: a provider's further API keys, each with its own name, endpoints, balance and cost."""

from __future__ import annotations

import uuid
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.memory import model_catalog_migration as catalog
from llm_bawt.model_catalog import ModelCatalogStore
from llm_bawt.providers import key_accounts
from llm_bawt.providers.api_key import ApiKeyAdapter, key_provider_for, resolve_api_key
from llm_bawt.providers.claude_account_admin import add_claude_account
from llm_bawt.providers.registry import access_path_connections, all_adapters, get_adapter
from llm_bawt.runtime_settings import BotProfileStore
from llm_bawt.service import dependencies, model_catalog_reload, usage as usage_registry
from llm_bawt.service.routes import model_catalog as catalog_routes
from llm_bawt.service.routes import provider_keys, providers, usage
from llm_bawt.service.routes.service_auth import require_service_token
from llm_bawt.service.usage.balance import ApiBalanceStore, record_turn_charge
from llm_bawt.service.usage.spending import ledgered_paths, spending
from llm_bawt.utils import config as config_module

pytestmark = pytest.mark.integration
MODEL, BOT = "fixture-key-model", "fixture-key-bot"
FIRST, SECOND = "sk-fixture-first-key-1111", "sk-fixture-second-key-2222"
KEYED = [("anthropic-api", "anthropic_api"), ("openai-api", "openai_api")]


def _wipe(engine):
    with engine.begin() as conn:
        conn.execute(text("DELETE FROM bot_profiles WHERE slug LIKE :b"), {"b": f"{BOT}%"})
        conn.execute(text("DELETE FROM runtime_settings WHERE key LIKE 'provider_connection:%'"
                          " OR key = 'maintenance_model'"))
        conn.execute(text("DELETE FROM model_endpoints WHERE access_path_id IN"
                          " (SELECT id FROM access_paths WHERE key ~ '-[0-9]+$')"))
        conn.execute(text("DELETE FROM access_paths WHERE key ~ '-[0-9]+$'"))
        conn.execute(text("DELETE FROM models WHERE key = :m"), {"m": MODEL})
        conn.execute(text("DELETE FROM api_balances"))
        conn.execute(text("DELETE FROM api_balance_ledger"))


@pytest.fixture
def rig(private_app_pg, monkeypatch):
    engine = BotProfileStore(private_app_pg).engine
    catalog.ensure_model_catalog(engine)
    _wipe(engine)
    with engine.begin() as conn:
        conn.execute(text("INSERT INTO models (key, vendor, display_name, default_context_window)"
                          " VALUES (:key, 'test', 'Fixture', 1000)"), {"key": MODEL})
    service = SimpleNamespace(
        config=private_app_pg, _load_available_models=Mock(), invalidate_model_catalog=Mock(return_value=0),
        _available_models=[], _default_model=None, _turn_log_store=SimpleNamespace(engine=engine),
        _redis_subscriber=SimpleNamespace(publish_global_config_event=AsyncMock(return_value=1)))
    for module in (dependencies, providers, provider_keys, model_catalog_reload):
        monkeypatch.setattr(module, "get_service", lambda: service)
    monkeypatch.setattr(model_catalog_reload, "get_model_catalog_engine", lambda _config: engine)
    monkeypatch.setattr(catalog_routes, "_engine", lambda: engine)
    monkeypatch.setattr(config_module, "Config", lambda: private_app_pg)
    for module in (provider_keys, providers):
        monkeypatch.setattr(module, "_background_model_after_connect", lambda: None)
    monkeypatch.setattr(ApiKeyAdapter, "_relist_tools", lambda self: None)
    probed = []

    def probe(self, key):
        probed.append(key)
        return (None, "The provider refused this key.", {}) if "bad" in key else ("account", None, {})

    for adapter in all_adapters(private_app_pg):
        if isinstance(adapter, ApiKeyAdapter):
            monkeypatch.setattr(type(adapter), "_probe_with_metadata", probe)
    for path in ("anthropic-api", "openai-api"):
        catalog_routes.put_endpoint(MODEL, path, catalog_routes.EndpointWrite(upstream_model_id="served"))
    app = FastAPI()
    for router in (provider_keys.router, providers.router, usage.router):
        app.include_router(router)
    app.dependency_overrides[require_service_token] = lambda: None
    yield SimpleNamespace(api=TestClient(app), engine=engine, config=private_app_pg, probed=probed)
    _wipe(engine)


def _add(rig, base, name, key, **more):
    return rig.api.post(f"/v1/providers/{base}/keys", json={"name": name, "api_key": key, **more})


def _paths(rig):
    with rig.engine.connect() as conn:
        return set(conn.execute(text("""
            SELECT a.key FROM model_endpoints e JOIN access_paths a ON a.id = e.access_path_id
            JOIN models m ON m.id = e.model_id WHERE m.key = :m"""), {"m": MODEL}).scalars())


def _in(days):
    return int((datetime.now(timezone.utc) + timedelta(days=days)).timestamp())


@pytest.mark.parametrize("base, reported", KEYED)
def test_two_keys_keep_their_own_name_endpoints_and_balance(rig, base, reported):
    first = _add(rig, base, "Everyday", FIRST)
    assert first.status_code == 200, first.text
    assert first.json()["provider_id"] == base and first.headers["cache-control"] == "no-store"
    end = _in(20)
    second = _add(rig, base, "  Second   one ", SECOND, credits=[{"amount_usd": 40, "expires_at": end}])
    assert second.json()["key"] == {"id": f"{base}-2", "provider": base, "number": 2,
                                    "name": "Second one", "last4": "2222"}
    assert SECOND not in second.text
    assert {base, f"{base}-2"} <= _paths(rig)  # the same model through either key

    reports = {n: rig.api.get(f"/v1/usage?provider={n}").json() for n in (reported, f"{reported}-2")}
    assert reports[reported]["balance"] is None and reports[reported]["key"]["name"] == "Everyday"
    mine = reports[f"{reported}-2"]
    assert mine["balance"]["remaining_usd"] == 40 and mine["balance"]["credits"][0]["expires_at"] == end
    assert mine["key"]["name"] == "Second one"

    # Each request asks for its own key.
    assert resolve_api_key(rig.config, key_provider_for({"access_path": base}, base)) == FIRST
    assert resolve_api_key(rig.config, key_provider_for({"access_path": f"{base}-2"}, base)) == SECOND
    labels = access_path_connections(rig.config, [base, f"{base}-2"])
    assert labels[base]["label"].endswith("· Everyday") and labels[f"{base}-2"]["label"].endswith("· Second one")


def test_health_lists_an_account_another_process_added(rig):
    """TASK-4682: a complete report may delete checks, so it can't rest on this process's older catalog."""
    catalog_routes.put_endpoint(MODEL, "anthropic-oauth", catalog_routes.EndpointWrite(upstream_model_id="served"))
    rig.config.install_model_catalog(ModelCatalogStore(rig.engine).load())
    number = add_claude_account(rig.engine)  # no reload here: another process did it
    assert f"claude-{number}" not in {a.id for a in all_adapters(rig.config)}
    report = rig.api.get("/v1/providers/health").json()
    ids = {p["id"] for p in report["providers"]}
    assert report["complete"] is True and f"claude-{number}" in ids and "claude" in ids


def test_a_model_added_later_is_offered_on_every_key(rig):
    _add(rig, "openai-api", "One", FIRST)
    _add(rig, "openai-api", "Two", SECOND)
    assert "openai-responses-2" not in _paths(rig)
    catalog_routes.put_endpoint(MODEL, "openai-responses", catalog_routes.EndpointWrite(upstream_model_id="served"))
    assert {"openai-responses", "openai-responses-2"} <= _paths(rig)


def test_refused_details_save_nothing_and_never_echo_the_key(rig):
    base = "anthropic-api"
    _add(rig, base, "Everyday", FIRST)
    rig.probed.clear()
    for name, key, said in [("", SECOND, "Enter a name."), ("x" * 51, SECOND, "Use 50 characters or fewer."),
                            ("everyday", SECOND, "Choose another name for this key.")]:
        refused = _add(rig, base, name, key)
        assert (refused.status_code, refused.json()["detail"]) == (400, said)
    assert rig.probed == []  # the name is checked before the provider is asked
    same = _add(rig, base, "Copy", FIRST)
    assert same.json()["detail"] == "This key is already added as Everyday."
    assert _add(rig, base, "Bad", "sk-bad-key-000000000").json()["detail"] == "The provider refused this key."
    odd = rig.api.post(f"/v1/providers/{base}/keys", json={"name": "Odd", "api_key": SECOND, "extra": 1})
    assert odd.status_code == 400 and SECOND not in odd.text
    undated = _add(rig, base, "Dated", SECOND, credits=[{"expires_at": _in(3)}])
    assert undated.status_code == 400
    assert key_accounts.extra_key_ids(rig.config) == []


@pytest.mark.parametrize("base", ["anthropic-api", "openai-api", "xai", "openrouter", "moonshot"])
def test_a_failed_key_check_never_repeats_the_key(rig, base):
    """httpx puts a header it refuses, the key included, in its error."""
    adapter = get_adapter(rig.config, base)
    secret = "sk-fixture-broken\nsecret"
    account, said = adapter._probe(secret)
    assert account is None and "secret" not in said and "broken" not in said
    refused = _add(rig, base, "Broken", secret)
    assert refused.status_code == 400 and "secret" not in refused.text and rig.probed == []


def test_credit_too_large_in_total_adds_nothing(rig):
    credits = [{"amount_usd": 600_000_000, "expires_at": None}, {"amount_usd": 600_000_000, "expires_at": _in(3)}]
    assert _add(rig, "anthropic-api", "Large", FIRST, credits=credits).status_code == 400
    assert get_adapter(rig.config, "anthropic-api").api_key() is None
    credits[0]["amount_usd"] = 6
    assert _add(rig, "anthropic-api", "Large", FIRST, credits=credits).status_code == 200


def test_a_balance_that_cannot_be_stored_adds_no_key(rig, monkeypatch):
    monkeypatch.setattr(ApiBalanceStore, "set_anchor", Mock(side_effect=RuntimeError("down")))
    _add(rig, "anthropic-api", "Everyday", FIRST)
    failed = _add(rig, "anthropic-api", "Trial", SECOND, credits=[{"amount_usd": 5, "expires_at": None}])
    assert failed.status_code == 502
    assert key_accounts.extra_key_ids(rig.config) == [] and "anthropic-api-2" not in _paths(rig)


def test_a_replacement_checked_while_its_key_is_removed_is_refused(rig, monkeypatch):
    base, second = "anthropic-api", "anthropic-api-2"
    _add(rig, base, "Everyday", FIRST)
    _add(rig, base, "Trial", SECOND)

    def remove_meanwhile(self, key):
        assert rig.api.delete(f"/v1/providers/{second}").json()["removed"]
        return "account", None, {}

    monkeypatch.setattr(type(get_adapter(rig.config, base)), "_probe_with_metadata", remove_meanwhile)
    late = rig.api.post(f"/v1/providers/{second}/connect/api-key", json={"api_key": "sk-fixture-third-key-3333"})
    assert (late.status_code, late.json()["detail"]) == (400, "This key was removed. Add it again as a new key.")
    assert key_accounts.extra_key_ids(rig.config) == [] and second not in _paths(rig)


def test_a_rename_during_a_replacement_is_kept(rig, monkeypatch):
    base = "anthropic-api"
    _add(rig, base, "Everyday", FIRST)

    def rename_meanwhile(self, key):
        assert rig.api.patch(f"/v1/providers/{base}/key", json={"name": "Renamed"}).status_code == 200
        return "account", None, {}

    monkeypatch.setattr(type(get_adapter(rig.config, base)), "_probe_with_metadata", rename_meanwhile)
    assert rig.api.post(f"/v1/providers/{base}/connect/api-key", json={"api_key": SECOND}).status_code == 200
    adapter = get_adapter(rig.config, base)
    assert (adapter.api_key(), adapter.descriptor()["key"]["name"]) == (SECOND, "Renamed")


@pytest.mark.parametrize("base, var", [("zai", "Z_AI_API_KEY"), ("kimi-coding", "KIMI_CODING_API_KEY"),
                                       ("moonshot", "MOONSHOT_API_KEY")])
def test_a_key_added_beside_an_environment_key_gets_its_own_place(rig, monkeypatch, base, var):
    monkeypatch.setenv(var, FIRST)
    assert _add(rig, base, "Other", SECOND).json()["provider_id"] == f"{base}-2"
    assert get_adapter(rig.config, base).api_key() is None  # nothing stored: still the environment's
    assert _add(rig, base, "Same", FIRST).json()["provider_id"] == base


def test_a_bot_on_an_account_with_nothing_stored_is_not_moved(rig, monkeypatch):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.delenv("Z_AI_API_KEY", raising=False)
    monkeypatch.setattr(provider_keys, "_in_use", lambda conn, paths: "bot 'x'")
    assert _add(rig, "zai", "Other", SECOND).json()["provider_id"] == "zai-2"


def _started_from(rig):
    return rig.api.get("/v1/usage?provider=anthropic_api").json()["balance"]["version"]


def test_two_amount_edits_in_one_second_do_not_overwrite_each_other(rig, monkeypatch):
    class Clock(datetime):
        micro = 0

        @classmethod
        def now(cls, tz=None):
            cls.micro += 1
            return start.replace(microsecond=cls.micro)

    start = datetime.now(timezone.utc) + timedelta(seconds=10)  # after the key connects
    monkeypatch.setattr("llm_bawt.service.usage.balance.datetime", Clock)
    url, end = "/v1/usage/anthropic_api/balance", _in(5)
    _add(rig, "anthropic-api", "Everyday", FIRST, credits=[{"amount_usd": 10, "expires_at": end}])
    seen = _started_from(rig)

    def save(amount):
        return rig.api.put(url, json={"credits": [{"amount_usd": amount, "expires_at": end}], "expected": seen}).status_code

    assert (save(20), save(30)) == (200, 409)
    assert rig.api.get("/v1/usage?provider=anthropic_api").json()["balance"]["amount_usd"] == 20


def test_an_edit_from_an_old_view_is_refused(rig):
    url, one, two, new = "/v1/usage/anthropic_api/balance", _in(5), _in(6), _in(9)
    _add(rig, "anthropic-api", "Everyday", FIRST, credits=[
        {"amount_usd": 10, "expires_at": one}, {"amount_usd": 20, "expires_at": two}])
    seen = _started_from(rig)
    first = rig.api.put(url, json={"credits": [{"expires_at": one}, {"expires_at": new}], "expected": seen})
    assert first.status_code == 200, first.text
    for stale in ([{"expires_at": new}, {"expires_at": two}],
                  [{"amount_usd": 9, "expires_at": one}, {"amount_usd": 20, "expires_at": two}]):
        assert rig.api.put(url, json={"credits": stale, "expected": seen}).status_code == 409
    held = rig.api.get("/v1/usage?provider=anthropic_api").json()["balance"]
    assert [c["expires_at"] for c in held["credits"]] == [one, new]
    assert rig.api.put(url, json={"credits": [{"expires_at": one}, {"expires_at": two}]}).status_code == 400
    # Spending counted meanwhile doesn't get in the way.
    seen = _started_from(rig)
    _charge(rig, "anthropic-api", "1")
    assert rig.api.put(url, json={"credits": [{"expires_at": new}, {"expires_at": new}],
                                  "expected": seen}).status_code == 200


def test_only_a_date_changes_without_touching_what_was_counted(rig):
    _add(rig, "anthropic-api", "Everyday", FIRST, credits=[{"amount_usd": 50, "expires_at": None}])
    _charge(rig, "anthropic-api", "1.25")
    before = ApiBalanceStore(rig.engine).read("anthropic_api")
    end = _in(9)
    saved = rig.api.put("/v1/usage/anthropic_api/balance", json={"credits": [{"expires_at": end}],
        "expected": _started_from(rig)}).json()["balance"]
    after = ApiBalanceStore(rig.engine).read("anthropic_api")
    assert (after.anchor_at, after.spent_usd) == (before.anchor_at, before.spent_usd)
    assert saved["remaining_usd"] == 48.75 and saved["credits"][0]["expires_at"] == end
    two = rig.api.put("/v1/usage/anthropic_api/balance", json={"credits": [{"expires_at": end}, {"expires_at": None}],
        "expected": _started_from(rig)})
    assert two.status_code == 409


def test_a_balance_set_before_dates_existed_takes_one(rig):
    _add(rig, "anthropic-api", "Everyday", FIRST)
    rig.api.put("/v1/usage/anthropic_api/balance", json={"amount_usd": 20})
    end = _in(1)
    saved = rig.api.put("/v1/usage/anthropic_api/balance", json={"credits": [{"expires_at": end}],
        "expected": _started_from(rig)}).json()["balance"]
    assert (saved["remaining_usd"], saved["credits"][0]["expires_at"]) == (20, end)


def test_what_an_expired_credit_left_no_longer_counts(rig):
    store = ApiBalanceStore(rig.engine)
    _add(rig, "anthropic-api", "Everyday", FIRST)
    ended = _in(-1)
    rig.api.put("/v1/usage/anthropic_api/balance", json={"credits": [
        {"amount_usd": 30, "expires_at": ended}, {"amount_usd": 100, "expires_at": _in(30)}]})
    with rig.engine.begin() as conn:  # set three days ago
        conn.execute(text("UPDATE api_balances SET anchor_at = now() - interval '3 days'"))
    _charge(rig, "anthropic-api", "12", at=datetime.now(timezone.utc) - timedelta(days=2))
    _charge(rig, "anthropic-api", "5", at=datetime.now(timezone.utc) - timedelta(hours=1))
    from llm_bawt.service.usage.balance import anchored_balance

    balance, _ = anchored_balance(store.read("anthropic_api"), None)
    assert balance.remaining_usd == 95 and [c.remaining_usd for c in balance.credits] == [0, 95]


def _charge(rig, path, cost, at=None):
    turn = f"turn-{uuid.uuid4().hex}"
    with rig.engine.begin() as conn:
        record_turn_charge(conn, turn_id=turn, created_at=at or datetime.now(timezone.utc),
                           token_usage_json={"access_path": {"key": path}, "total_cost_usd": cost})
    return turn


def test_cost_stays_with_the_key_that_paid_through_a_rename_and_a_removal(rig):
    base = "anthropic-api"
    _add(rig, base, "Everyday", FIRST)
    _add(rig, base, "Trial", SECOND)
    _charge(rig, base, "2")
    _charge(rig, f"{base}-2", "3")
    renamed = rig.api.patch(f"/v1/providers/{base}-2/key", json={"name": "Trial credit"})
    assert renamed.json()["key"]["name"] == "Trial credit"
    taken = rig.api.patch(f"/v1/providers/{base}-2/key", json={"name": "EVERYDAY"})
    assert taken.json()["detail"] == "Choose another name for this key."
    _charge(rig, f"{base}-2", "4")

    def by_key():
        now = datetime.now(timezone.utc)
        with rig.engine.connect() as conn:
            found = spending(conn, start=now - timedelta(days=1), end=now + timedelta(minutes=1),
                             unknown_refs=[], paths=ledgered_paths())
        return {row["key_id"]: (row["name"], row["cost_usd"]) for row in found["by_key"]}

    expected = {base: ("Everyday", 2.0), f"{base}-2": ("Trial credit", 7.0)}
    assert by_key() == expected
    gone = rig.api.delete(f"/v1/providers/{base}-2").json()
    assert gone["removed"] and get_adapter(rig.config, f"{base}-2") is None
    assert f"{base}-2" not in _paths(rig) and base in _paths(rig)
    # A restarted app knows only the first keys until it meets the others.
    usage_registry._REGISTRY.pop("anthropic_api-2")
    usage_registry._ACCESS_PATH_ADAPTERS.pop(f"{base}-2")
    assert by_key() == expected
    # The number is spent: the next key must not inherit this cost.
    assert _add(rig, base, "Later", SECOND).json()["provider_id"] == f"{base}-3"


def test_a_key_a_bot_uses_is_disconnected_but_keeps_its_place(rig):
    base = "anthropic-api"
    _add(rig, base, "Everyday", FIRST)
    _add(rig, base, "Trial", SECOND)
    with rig.engine.begin() as conn:
        endpoint = conn.execute(text("""
            SELECT e.id FROM model_endpoints e JOIN access_paths a ON a.id = e.access_path_id
            JOIN models m ON m.id = e.model_id WHERE a.key = :p AND m.key = :m"""),
            {"p": f"{base}-2", "m": MODEL}).scalar_one()
    _pin(rig, endpoint)
    kept = rig.api.delete(f"/v1/providers/{base}-2").json()
    assert kept == {"disconnected": True, "removed": False, "used_by": f"bot '{BOT}'"}
    # The warning names everything to move, not just the first.
    _pin(rig, endpoint, f"{BOT}-b")
    assert rig.api.delete(f"/v1/providers/{base}-2").json()["used_by"] == f"bot '{BOT}' and bot '{BOT}-b'"
    adapter = get_adapter(rig.config, f"{base}-2")
    assert adapter.api_key() is None and adapter.descriptor()["key"]["name"] == "Trial"
    assert f"{base}-2" in _paths(rig)
    # The same slot takes a key again, and the first key was never touched.
    again = rig.api.post(f"/v1/providers/{base}-2/connect/api-key", json={"api_key": SECOND})
    assert again.status_code == 200 and get_adapter(rig.config, f"{base}-2").descriptor()["key"]["name"] == "Trial"
    assert get_adapter(rig.config, base).api_key() == FIRST
    _pin(rig, None)
    freed = rig.api.delete(f"/v1/providers/{base}-2").json()
    assert freed == {"disconnected": True, "removed": True, "used_by": None}


def _pin(rig, endpoint, bot=BOT):
    from llm_bawt.runtime_settings import BotProfile

    with rig.engine.begin() as conn:
        if endpoint is None:
            conn.execute(text("UPDATE bot_profiles SET endpoint_id = NULL WHERE slug LIKE :b"), {"b": f"{BOT}%"})
            return
        conn.execute(BotProfile.__table__.insert().values(slug=bot, name="Fixture", system_prompt="", endpoint_id=endpoint,
            created_at=datetime.now(timezone.utc), updated_at=datetime.now(timezone.utc)))
