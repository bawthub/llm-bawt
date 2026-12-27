"""Z.AI, Kimi For Coding and Moonshot keys come from the encrypted store (TASK-1476).

The ``provider_connection:<id>`` record wins everywhere a key is read: the
app's usage cards and Kimi discovery (via ``resolve_stored_api_key``) and the
bridge proxy (via the app broker). Legacy env keys apply only while no record
exists, and a disconnect leaves a marker record so they can't come back.
"""

from __future__ import annotations

import asyncio
import logging
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from claude_code_bridge import provider_key_broker
from claude_code_bridge.provider_key_broker import BrokerKeyError, BrokerKeyNotInstalled
from claude_code_bridge.proxy.adapters.kimi_coding import KimiCodingAdapter
from claude_code_bridge.proxy.adapters.moonshot import MoonshotAdapter
from claude_code_bridge.proxy.adapters.zai import ZaiAdapter
from llm_bawt.providers.connection_secrets import ConnectionUnavailable
from llm_bawt.providers import api_key as api_key_module
from llm_bawt.providers.api_key import resolve_stored_api_key
from llm_bawt.providers.base import ConnectionRecord
from llm_bawt.providers.bridge_keys import (
    KimiCodingKeyAdapter,
    MoonshotKeyAdapter,
    ZaiKeyAdapter,
)
from llm_bawt.providers.registry import _ACCESS_PATH_OWNERS, _ADAPTER_CLASSES
from llm_bawt.service.routes import providers as provider_routes
from llm_bawt.service.usage.adapters import zai as zai_usage
from llm_bawt.service.usage.adapters.kimi_coding import KimiCodingUsageAdapter
from llm_bawt.service.usage.adapters.moonshot import MoonshotUsageAdapter
from llm_bawt.service.usage.adapters.zai import ZaiUsageAdapter
from tests.stored_provider_keys import real_credential_store, stub_stored_keys

ADAPTERS = (ZaiKeyAdapter, KimiCodingKeyAdapter, MoonshotKeyAdapter)


class FakeStore:
    def __init__(self, record: ConnectionRecord | None = None) -> None:
        self.record = record
        self.deleted = False

    def load(self, provider: str) -> ConnectionRecord | None:
        return self.record if self.record and self.record.provider == provider else None

    def save(self, record: ConnectionRecord) -> None:
        self.record = record

    def delete(self, provider: str) -> bool:
        self.deleted = True
        self.record = None
        return True


def _adapter(cls, record: ConnectionRecord | None = None):
    adapter = object.__new__(cls)
    adapter.config = SimpleNamespace()
    adapter.store = FakeStore(record)
    return adapter


# --- app: registry, disconnect marker, strict resolver -----------------------


def test_each_provider_is_registered_and_owns_its_access_path():
    owned = {"zai": "zai-anthropic", "kimi-coding": "kimi-coding-chat", "moonshot": "moonshot-anthropic"}
    for provider_id, path in owned.items():
        assert _ADAPTER_CLASSES[provider_id].keeps_disconnected_record is True
        assert _ACCESS_PATH_OWNERS[path].id == provider_id


@pytest.mark.parametrize("cls", ADAPTERS)
def test_disconnect_leaves_a_key_free_marker_record(cls):
    adapter = _adapter(cls, ConnectionRecord(
        provider=cls.id, status="connected", secret={"api_key": "stored-key"},
    ))

    assert adapter.disconnect() is True
    assert adapter.store.deleted is False
    assert adapter.store.record.status == "disconnected"
    assert not adapter.store.record.secret
    assert adapter.disconnect() is False  # already disconnected
    assert _adapter(cls).disconnect() is False  # nothing stored


def test_resolver_prefers_the_record_over_env(monkeypatch):
    monkeypatch.setenv("ZAI_API_KEY", "env-key")
    stub_stored_keys(monkeypatch, {"zai": "stored-key"})

    assert resolve_stored_api_key(SimpleNamespace(), "zai", ZaiKeyAdapter.env_vars) == "stored-key"


def test_resolver_uses_env_only_without_a_record_and_warns_once(monkeypatch, caplog):
    monkeypatch.delenv("ZAI_API_KEY", raising=False)
    monkeypatch.setenv("Z_AI_API_KEY", "env-secret-value")
    monkeypatch.setattr(api_key_module, "_env_fallback_warned", set())
    stub_stored_keys(monkeypatch, {})

    with caplog.at_level(logging.WARNING, logger=api_key_module.logger.name):
        first = resolve_stored_api_key(SimpleNamespace(), "zai", ZaiKeyAdapter.env_vars)
        second = resolve_stored_api_key(SimpleNamespace(), "zai", ZaiKeyAdapter.env_vars)

    assert first == second == "env-secret-value"
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert len(warnings) == 1
    assert "Z_AI_API_KEY" in warnings[0] and "env-secret-value" not in warnings[0]


@pytest.mark.parametrize("code", ["not_connected", "unreadable", "store_unavailable"])
def test_resolver_never_falls_back_to_env_past_an_unusable_record(monkeypatch, code):
    monkeypatch.setenv("ZAI_API_KEY", "env-key")
    stub_stored_keys(monkeypatch, {"zai": ConnectionUnavailable(code)})

    with pytest.raises(ConnectionUnavailable) as exc:
        resolve_stored_api_key(SimpleNamespace(), "zai", ZaiKeyAdapter.env_vars)
    assert exc.value.code == code


# --- app: health decides route eligibility -----------------------------------


@pytest.fixture
def real_store(monkeypatch):
    """A real CredentialStore over SQLite with a swappable Fernet key."""
    with real_credential_store(monkeypatch) as handles:
        yield handles


def _route(cls):
    from llm_bawt.providers.registry import access_path_connections, route_eligibility

    path = cls.access_path_keys[0]
    connection = access_path_connections(SimpleNamespace(), [path])[path]
    return connection, route_eligibility(path, "api-key", connection)


@pytest.mark.parametrize("cls", ADAPTERS)
def test_a_readable_stored_key_makes_the_route_assignable(real_store, cls):
    store, _rotate = real_store
    store.save(ConnectionRecord(provider=cls.id, status="connected", auth_method="api_key",
                                secret={"api_key": "synthetic-key"}))

    connection, eligibility = _route(cls)

    assert connection["state"] == "ok"
    assert eligibility["eligible"] is True


@pytest.mark.parametrize("cls", ADAPTERS)
def test_an_undecryptable_key_blocks_new_assignment(real_store, cls):
    store, rotate_root = real_store
    store.save(ConnectionRecord(provider=cls.id, status="connected", auth_method="api_key",
                                secret={"api_key": "synthetic-key"}))
    rotate_root()

    connection, eligibility = _route(cls)

    assert connection["state"] == "broken"
    assert eligibility["eligible"] is False
    assert "synthetic-key" not in str(connection)


@pytest.mark.parametrize("cls", ADAPTERS)
def test_a_disconnect_marker_or_no_record_is_not_assignable(real_store, cls):
    store, _rotate = real_store
    assert _route(cls)[0]["state"] == "unconfigured"
    store.save(ConnectionRecord(provider=cls.id, status="connected", auth_method="api_key",
                                secret={"api_key": "synthetic-key"}))
    assert cls(SimpleNamespace()).disconnect() is True

    connection, eligibility = _route(cls)

    assert connection["state"] == "unconfigured"
    assert eligibility["eligible"] is False


def test_an_unavailable_store_is_unknown_not_connected(monkeypatch):
    stub_stored_keys(monkeypatch, {"zai": ConnectionUnavailable("store_unavailable")})

    assert _adapter(ZaiKeyAdapter).health()["state"] == "unknown"


# --- app: the broker route --------------------------------------------------


def _broker_get(monkeypatch, provider_id: str):
    monkeypatch.setenv("BRIDGE_GATE_DEFAULT_ENFORCED", "0")  # route test, gate opted out (TASK-2369)
    adapter = _adapter(_ADAPTER_CLASSES[provider_id])
    monkeypatch.delenv("BRIDGE_CLAUDE_TOKEN_SECRET", raising=False)
    monkeypatch.setattr(provider_routes, "_adapter_or_404", lambda _id: adapter)
    app = FastAPI()
    app.include_router(provider_routes.router)
    return TestClient(app).get(f"/v1/providers/{provider_id}/token")


@pytest.mark.parametrize(
    ("outcome", "status"),
    [
        (None, 503),  # no record: the one answer that allows the bridge's env key
        (ConnectionUnavailable("not_connected"), 409),
        (ConnectionUnavailable("unreadable"), 409),
        (ConnectionUnavailable("store_unavailable"), 500),
    ],
)
def test_broker_answers_503_only_when_no_record_exists(monkeypatch, outcome, status):
    stub_stored_keys(monkeypatch, {"moonshot": outcome})

    response = _broker_get(monkeypatch, "moonshot")

    assert response.status_code == status
    assert "env-key" not in response.text


def test_broker_serves_the_stored_key(monkeypatch):
    stub_stored_keys(monkeypatch, {"kimi-coding": "stored-key"})

    response = _broker_get(monkeypatch, "kimi-coding")

    assert response.status_code == 200
    assert response.json() == {"access_token": "stored-key", "expires_at": None, "state": "ok"}


# --- app: usage cards --------------------------------------------------------


def test_zai_usage_authenticates_with_the_stored_key(monkeypatch):
    sent: list[str] = []

    class _Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def get(self, _url, *, headers):
            sent.append(headers["x-api-key"])
            return SimpleNamespace(status_code=401, json=lambda: {}, text="")

    monkeypatch.setenv("ZAI_API_KEY", "env-key")
    stub_stored_keys(monkeypatch, {"zai": "stored-key"})
    monkeypatch.setattr(zai_usage.httpx, "AsyncClient", _Client)

    snap = asyncio.run(ZaiUsageAdapter().fetch())

    assert sent == ["stored-key"]
    assert snap.status == "unauthorized"  # what the fake upstream answered


# z.ai answers a bad key with HTTP 200 and the failure in the body (TASK-1560).
_ZAI_REJECTED = {"code": 401, "msg": "token expired or incorrect", "success": False}
_ZAI_PLAN = {"code": 200, "msg": "Operation successful", "success": True,
             "data": {"level": "pro", "limits": [
                 {"type": "TOKENS_LIMIT", "unit": 3, "number": 5, "percentage": 12,
                  "nextResetTime": 1_900_000_000_000}]}}
_ZAI_PAYG = {"code": 200, "msg": "Operation successful", "success": True, "data": {"limits": []}}
# Live answer for a valid key with no GLM Coding Plan ("current user has no coding plan").
_ZAI_NO_PLAN = {"code": 500, "msg": "当前用户不存在coding plan", "success": False}


def _zai_response(payload):
    return SimpleNamespace(status_code=200, is_error=False, json=lambda: payload,
                           text=str(payload))


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        (_ZAI_REJECTED, "Z.AI rejected the API key"),
        ({"code": 403, "msg": "forbidden", "success": False}, "Z.AI rejected the API key"),
        ({"code": 500, "msg": "busy", "success": False}, "Z.AI key check failed with code 500"),
        ({"code": 1001, "msg": "?"}, "Z.AI key check failed with code 1001"),
        (_ZAI_NO_PLAN, None),  # valid key without a Coding Plan is a plan state, not a bad key
        ({**_ZAI_NO_PLAN, "code": 401}, "Z.AI rejected the API key"),
        ({**_ZAI_NO_PLAN, "data": None}, "Z.AI key check failed with code 500"),
        ({**_ZAI_NO_PLAN, "msg": " 当前用户不存在CODING PLAN"}, "Z.AI key check failed with code 500"),
        (_ZAI_PLAN, None),
        (_ZAI_PAYG, None),
    ],
)
def test_zai_key_check_reads_the_body_of_a_200(monkeypatch, payload, error):
    from llm_bawt.providers import bridge_keys

    monkeypatch.setattr(bridge_keys.httpx, "get", lambda *_a, **_k: _zai_response(payload))

    assert ZaiKeyAdapter._probe("candidate") == ((None, error) if error else ("Z.AI", None))


@pytest.mark.parametrize(
    ("payload", "status"),
    [
        (_ZAI_REJECTED, "unauthorized"),
        ({"code": 500, "msg": "busy", "success": False}, "error"),
        (_ZAI_NO_PLAN, "ok"),
        (_ZAI_PLAN, "ok"),
        (_ZAI_PAYG, "ok"),
    ],
)
def test_zai_usage_reads_the_body_of_a_200(monkeypatch, payload, status):
    class _Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def get(self, _url, *, headers):
            return _zai_response(payload)

    stub_stored_keys(monkeypatch, {"zai": "stored-key"})
    monkeypatch.setattr(zai_usage.httpx, "AsyncClient", _Client)

    snap = asyncio.run(ZaiUsageAdapter().fetch())

    assert snap.status == status
    assert snap.available is (payload is _ZAI_PLAN)


_ECHO_BAIT = "synthetic-key-must-not-echo"


@pytest.mark.parametrize(
    ("code", "described"),
    [
        (_ECHO_BAIT, "an unrecognized code"),
        ({"detail": _ECHO_BAIT}, "an unrecognized code"),
        ([_ECHO_BAIT], "an unrecognized code"),
        (10**30, "an unrecognized code"),
        (-1, "an unrecognized code"),
        (True, "an unrecognized code"),
        (1.5, "an unrecognized code"),
        (None, "an unrecognized code"),
        (1113, "code 1113"),
    ],
)
def test_zai_failure_messages_never_echo_a_non_numeric_code(monkeypatch, code, described):
    """Only a bounded int from the body reaches the connect detail or usage.error."""
    from llm_bawt.providers import bridge_keys

    payload = {"code": code, "success": False}

    class _Client:
        def __init__(self, **_kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_exc):
            return False

        async def get(self, _url, *, headers):
            return _zai_response(payload)

    monkeypatch.setattr(bridge_keys.httpx, "get", lambda *_a, **_k: _zai_response(payload))
    stub_stored_keys(monkeypatch, {"zai": "stored-key"})
    monkeypatch.setattr(zai_usage.httpx, "AsyncClient", _Client)

    assert ZaiKeyAdapter._probe("candidate") == (None, f"Z.AI key check failed with {described}")
    snap = asyncio.run(ZaiUsageAdapter().fetch())
    assert snap.status == "error"
    assert snap.error == f"z.ai usage endpoint failed with {described}."


def test_moonshot_usage_registers_without_an_env_key_and_shows_only_with_a_model():
    # TASK-1552: a store-only key must still get a card, so registration can't
    # depend on import-time env; the catalog decides which cards are listed.
    from llm_bawt.service import usage

    assert usage.has_provider("moonshot")

    def catalog(*paths):
        endpoints = [SimpleNamespace(access_path=SimpleNamespace(key=p)) for p in paths]
        return SimpleNamespace(endpoints=lambda: endpoints)

    assert "moonshot" not in usage.providers_with_models(catalog("kimi-coding-chat"))
    assert "moonshot" in usage.providers_with_models(catalog("moonshot-anthropic"))


@pytest.mark.parametrize(
    ("adapter_cls", "provider_id", "env"),
    [
        (ZaiUsageAdapter, "zai", "ZAI_API_KEY"),
        (KimiCodingUsageAdapter, "kimi-coding", "KIMI_CODING_API_KEY"),
        (MoonshotUsageAdapter, "moonshot", "MOONSHOT_API_KEY"),
    ],
)
@pytest.mark.parametrize(
    ("code", "status"),
    [("not_connected", "unauthorized"), ("unreadable", "unauthorized"), ("store_unavailable", "error")],
)
def test_usage_cards_fail_closed_on_an_unusable_record(monkeypatch, adapter_cls, provider_id, env, code, status):
    def no_network(*_args, **_kwargs):
        raise AssertionError("no request may be sent")

    monkeypatch.setenv(env, "env-key")
    reads = stub_stored_keys(monkeypatch, {provider_id: ConnectionUnavailable(code)})
    monkeypatch.setattr("httpx.AsyncClient", no_network)

    snap = asyncio.run(adapter_cls().fetch())

    assert reads == [provider_id]
    assert snap.available is False and snap.status == status
    assert "env-key" not in (snap.error or "")


# --- bridge: broker-first proxy adapters -------------------------------------


def _broker(monkeypatch, outcome):
    asked: list[str] = []

    def fake_fetch(provider_id):
        asked.append(provider_id)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(provider_key_broker, "fetch_provider_api_key", fake_fetch)
    return asked


BRIDGE_CASES = [
    (ZaiAdapter, "zai", "ZAI_API_KEY"),
    (MoonshotAdapter, "moonshot", "MOONSHOT_API_KEY"),
    (KimiCodingAdapter, "kimi-coding", "KIMI_CODING_API_KEY"),
]


@pytest.mark.parametrize(("cls", "provider_id", "env"), BRIDGE_CASES)
def test_bridge_prefers_the_broker_key_over_env(monkeypatch, cls, provider_id, env):
    monkeypatch.setenv(env, "env-key")
    asked = _broker(monkeypatch, "stored-key")

    assert cls()._api_key() == "stored-key"
    assert asked == [provider_id]


@pytest.mark.parametrize(("cls", "provider_id", "env"), BRIDGE_CASES)
def test_bridge_uses_env_only_when_the_broker_has_no_key(monkeypatch, cls, provider_id, env):
    monkeypatch.setenv(env, "env-key")
    _broker(monkeypatch, BrokerKeyNotInstalled("503"))

    assert cls()._api_key() == "env-key"


@pytest.mark.parametrize(("cls", "provider_id", "env"), BRIDGE_CASES)
def test_bridge_never_masks_a_broker_failure_with_env(monkeypatch, cls, provider_id, env):
    monkeypatch.setenv(env, "env-key")
    _broker(monkeypatch, BrokerKeyError(f"{provider_id} API-key broker returned 409"))

    with pytest.raises(RuntimeError, match="409"):
        cls()._api_key()


@pytest.mark.parametrize(("cls", "provider_id", "env"), BRIDGE_CASES)
def test_bridge_reads_the_key_off_the_event_loop(monkeypatch, cls, provider_id, env):
    threads: list[int] = []

    def fake_fetch(_provider_id):
        threads.append(threading.get_ident())
        return "stored-key"

    monkeypatch.setattr(provider_key_broker, "fetch_provider_api_key", fake_fetch)

    async def run():
        key, _base_url = await cls().authorize()
        return key, threading.get_ident()

    key, loop_thread = asyncio.run(run())

    assert key == "stored-key"
    assert threads and threads[0] != loop_thread


class _UsageClient:
    """An httpx.AsyncClient stand-in that answers every GET with ``payload``."""

    payload: object = None

    def __init__(self, **_kwargs):
        pass

    async def __aenter__(self):
        return self

    async def __aexit__(self, *_exc):
        return False

    async def get(self, _url, *, headers):
        return _zai_response(self.payload)


def _zai_usage(monkeypatch, payload):
    stub_stored_keys(monkeypatch, {"zai": "stored-key"})
    monkeypatch.setattr(zai_usage.httpx, "AsyncClient",
                        type("_C", (_UsageClient,), {"payload": payload}))
    return asyncio.run(ZaiUsageAdapter().fetch())


def test_zai_usage_reports_no_coding_plan_as_a_plan_state(monkeypatch):
    """TASK-1571: z.ai's no-plan envelope is the pay-as-you-go note, not an outage."""
    snap = _zai_usage(monkeypatch, dict(_ZAI_NO_PLAN))
    assert (snap.status, snap.available) == ("ok", False)
    assert snap.error == "No GLM Coding Plan limits on this key (pay-as-you-go)."
    assert "当前" not in snap.error


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"code": 500, "msg": "system busy", "success": False}, id="other-500"),
        # Codex r1 Blocker: naming the coding plan is not enough.
        pytest.param({"code": 500, "msg": "coding plan service unavailable", "success": False},
                     id="coding-plan-outage"),
        pytest.param({"code": 500, "msg": "coding plan 查询失败", "success": False},
                     id="coding-plan-lookup-failed"),
        pytest.param({"code": 1001, "msg": "no coding plan", "success": False}, id="other-code"),
        pytest.param({"code": 500, "success": False}, id="no-msg"),
        pytest.param({"code": 500, "msg": ["coding plan"], "success": False}, id="msg-not-text"),
        pytest.param({"code": "500", "msg": "coding plan", "success": False}, id="string-code"),
        pytest.param({"code": 500, "msg": "coding plan", "success": True}, id="not-failed"),
        pytest.param({"code": 500, "msg": "coding plan", "success": False, "data": {}}, id="has-data"),
    ],
)
def test_zai_usage_other_envelope_failures_stay_errors(monkeypatch, payload):
    snap = _zai_usage(monkeypatch, payload)
    assert snap.status == "error"
    assert snap.available is False
    assert "coding plan" not in (snap.error or "")


def _kimi_usage(monkeypatch, payload):
    from llm_bawt.service.usage.adapters import kimi_coding as kimi_usage

    stub_stored_keys(monkeypatch, {"kimi-coding": "stored-key"})
    monkeypatch.setattr(kimi_usage.httpx, "AsyncClient",
                        type("_C", (_UsageClient,), {"payload": payload}))
    return asyncio.run(KimiCodingUsageAdapter().fetch())


def test_kimi_usage_reports_an_empty_object_as_no_coding_plan(monkeypatch):
    """TASK-1571: Kimi answers a key with no coding subscription with ``{}``."""
    snap = _kimi_usage(monkeypatch, {})
    assert (snap.status, snap.available) == ("ok", False)
    assert snap.error == "No Kimi coding plan limits on this key."


@pytest.mark.parametrize(
    "payload",
    [
        pytest.param({"limits": []}, id="empty-limits"),
        pytest.param({"usage": "x"}, id="unparseable"),
    ],
)
def test_kimi_usage_without_parseable_limits_stays_an_error(monkeypatch, payload):
    snap = _kimi_usage(monkeypatch, payload)
    assert snap.status == "error"


# ── a provider's further keys (TASK-4548) ─────────────────────────────


@pytest.mark.parametrize("path, asked", [
    (None, "openai-api"),
    ("openai-responses", "openai-api"),
    ("openai-responses-2", "openai-api-2"),
    ("openai-api-12", "openai-api-12"),
    # A subagent on this provider while its turn is on another one.
    ("anthropic-api-2", "openai-api"),
    ("claude-code-2", "openai-api"),
])
def test_a_request_uses_the_key_its_path_names(monkeypatch, path, asked):
    seen = []
    monkeypatch.setattr(provider_key_broker, "fetch_provider_api_key",
                        lambda provider: seen.append(provider) or "sk-fixture")
    provider_key_broker.provider_api_key("openai-api", "OpenAI", access_path=path)
    assert seen == [asked]


def test_an_environment_key_never_pays_for_a_further_key(monkeypatch):
    def nothing(provider):
        raise BrokerKeyNotInstalled("none")

    monkeypatch.setattr(provider_key_broker, "fetch_provider_api_key", nothing)
    monkeypatch.setenv("FIXTURE_KEY", "sk-from-env")
    read = lambda path: provider_key_broker.provider_api_key(  # noqa: E731
        "openai-api", "OpenAI", legacy_envs=("FIXTURE_KEY",), access_path=path)
    assert read("openai-responses") == "sk-from-env"
    with pytest.raises(BrokerKeyNotInstalled):
        read("openai-responses-2")
