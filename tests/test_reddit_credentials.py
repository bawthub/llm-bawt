"""Reddit credentials are record-first and fail-closed (TASK-1476).

They live in an ``integration_connection:reddit`` record written by the
Integrations credentials form. The legacy settings apply only while no record
exists, with one warning naming the settings and never a value. A record that
exists but can't be used never falls back to them.
"""

from __future__ import annotations

import logging
from types import SimpleNamespace

import pytest

from llm_bawt.search.base import SearchProvider
from llm_bawt.providers import connection_secrets
from llm_bawt.providers.connection_secrets import ConnectionSecret, ConnectionUnavailable
from tests.stored_provider_keys import real_credential_store

CLIENT_SECRET = "reddit-secret-do-not-echo"
STORED_REDDIT = {"client_id": "stored-id", "client_secret": CLIENT_SECRET}
CODES = ["not_connected", "unreadable", "store_unavailable"]


@pytest.fixture(autouse=True)
def _clean(monkeypatch):
    if hasattr(connection_secrets, "_legacy_warned"):
        monkeypatch.setattr(connection_secrets, "_legacy_warned", set())
    from llm_bawt.search import credentials
    monkeypatch.setattr(credentials, "_legacy_warned", set())


def _config(**fields):
    """A config with database credentials, so the record is consulted."""
    base = {"POSTGRES_PASSWORD": "synthetic", "BRAVE_API_KEY": "", "TAVILY_API_KEY": "",
            "SEARCH_MAX_RESULTS": 5,
            "SEARCH_TIMEOUT": 10, "SEARCH_INCLUDE_ANSWER": False, "SEARCH_DEPTH": "basic",
            "BRAVE_SAFESEARCH": "moderate", "REDDIT_CLIENT_ID": "", "REDDIT_CLIENT_SECRET": "",
            "REDDIT_USER_AGENT": "llm-bawt-test/1.0"}
    return SimpleNamespace(**{**base, **fields})


def stub_integrations(monkeypatch, outcomes: dict[str, object]) -> list[str]:
    """Stub the strict reader for ``integration`` records and the provider keys.

    ``outcomes`` maps an id to its stored fields, ``None`` (no record) or a
    :class:`ConnectionUnavailable` to raise. Returns the integration ids read.
    """
    reads: list[str] = []

    def fake_read(_config, kind, connection_id, spec, **_kwargs):
        if kind == "provider":
            return None  # no Brave/Tavily key: Reddit is the only keyed search
        reads.append(connection_id)
        outcome = outcomes.get(connection_id)
        if isinstance(outcome, Exception):
            raise outcome
        if outcome is None:
            return None
        return ConnectionSecret(
            kind=kind, id=connection_id,
            meta={n: outcome[n] for n in (*spec.meta, *spec.meta_optional) if n in outcome},
            secret={n: outcome[n] for n in spec.secret},
        )

    monkeypatch.setattr("llm_bawt.providers.connection_secrets.read_connection", fake_read)
    return reads


def _warnings(caplog) -> list[str]:
    return [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]


def _every_search_available(monkeypatch):
    from llm_bawt.search import factory, multi

    monkeypatch.setattr(multi, "is_search_available", lambda provider=None: True)
    monkeypatch.setattr(factory, "is_search_available", lambda provider=None: True)


# --- definitions ------------------------------------------------------------------


def test_reddit_is_a_credential_integration_llm_bawt_reads_in_process_only():
    from llm_bawt.integrations.credential_integrations import CREDENTIAL_INTEGRATIONS
    from llm_bawt.providers.connection_secrets import BAWTHUB_READABLE, FieldSpec, integration_spec

    definition = CREDENTIAL_INTEGRATIONS["reddit"]
    assert definition.bawthub_readable is False
    assert ("integration", "reddit") not in BAWTHUB_READABLE
    # Legacy env applies while no record exists, so disconnect must leave one.
    assert definition.keeps_disconnected_record is True
    assert integration_spec("reddit") == FieldSpec(secret=("client_secret",), meta=("client_id",))


# --- Reddit -----------------------------------------------------------------------


def test_reddit_record_wins_over_the_legacy_settings(monkeypatch):
    from llm_bawt.search.credentials import reddit_credentials

    stub_integrations(monkeypatch, {"reddit": STORED_REDDIT})
    creds = reddit_credentials(_config(REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET="legacy-secret"))

    assert (creds.client_id, creds.client_secret, creds.problem) == ("stored-id", CLIENT_SECRET, None)
    assert CLIENT_SECRET not in repr(creds)


def test_reddit_legacy_settings_apply_only_without_a_record_and_warn_once(monkeypatch, caplog):
    from llm_bawt.search.credentials import reddit_credentials

    reads = stub_integrations(monkeypatch, {})
    config = _config(REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET=f" {CLIENT_SECRET} ")

    with caplog.at_level(logging.WARNING):
        first = reddit_credentials(config)
        second = reddit_credentials(config)

    assert (first.client_id, first.client_secret) == ("legacy-id", CLIENT_SECRET)
    assert first == second
    assert reads == ["reddit", "reddit"]
    warnings = _warnings(caplog)
    assert len(warnings) == 1
    assert "LLM_BAWT_REDDIT_CLIENT_SECRET" in warnings[0]
    assert CLIENT_SECRET not in warnings[0] and "legacy-id" not in warnings[0]


def test_reddit_half_configured_legacy_settings_are_not_credentials(monkeypatch):
    from llm_bawt.search.credentials import reddit_credentials

    stub_integrations(monkeypatch, {})

    assert not reddit_credentials(_config(REDDIT_CLIENT_ID="legacy-id"))


@pytest.mark.parametrize("code", CODES)
def test_an_unusable_reddit_record_never_falls_back_to_legacy(monkeypatch, caplog, code):
    from llm_bawt.search.credentials import reddit_credentials

    stub_integrations(monkeypatch, {"reddit": ConnectionUnavailable(code)})
    config = _config(REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET="legacy-secret")

    with caplog.at_level(logging.WARNING):
        first = reddit_credentials(config)
        second = reddit_credentials(config)

    assert not first and first.problem == second.problem == code
    assert first.client_secret is None
    assert len(_warnings(caplog)) == 1


def test_reddit_without_database_credentials_reads_only_legacy(monkeypatch):
    from llm_bawt.search.credentials import reddit_credentials

    reads = stub_integrations(monkeypatch, {"reddit": STORED_REDDIT})
    no_db = _config(POSTGRES_PASSWORD="", REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET="legacy-secret")
    duck_typed = SimpleNamespace(REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET="legacy-secret")

    assert reddit_credentials(no_db).client_id == "legacy-id"
    assert reddit_credentials(duck_typed).client_id == "legacy-id"
    assert reads == []


def test_search_uses_a_stored_reddit_record(monkeypatch):
    from llm_bawt.search import factory
    from llm_bawt.search.reddit_client import RedditSearchClient

    _every_search_available(monkeypatch)
    stub_integrations(monkeypatch, {"reddit": STORED_REDDIT})
    config = _config()

    explicit = factory.get_search_client(config, provider=SearchProvider.REDDIT, fallback=False)

    assert isinstance(explicit, RedditSearchClient)
    assert (explicit._client_id, explicit._client_secret) == ("stored-id", CLIENT_SECRET)
    assert SearchProvider.REDDIT in factory.general_providers(config)


@pytest.mark.parametrize("code", CODES)
def test_search_skips_reddit_whose_record_is_unusable(monkeypatch, code):
    from llm_bawt.search import factory

    _every_search_available(monkeypatch)
    stub_integrations(monkeypatch, {"reddit": ConnectionUnavailable(code)})
    config = _config(REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET="legacy-secret")

    explicit = factory.get_search_client(config, provider=SearchProvider.REDDIT, fallback=False)
    reason = factory.get_search_unavailable_reason(config, provider=SearchProvider.REDDIT)

    assert explicit is None and "reddit" not in factory.connected_sources(config)
    assert SearchProvider.REDDIT not in factory.general_providers(config)
    assert "Settings → Integrations" in reason or "credential store" in reason
    assert "legacy-secret" not in reason


def test_the_sources_offered_follow_the_key_and_the_switch(monkeypatch):
    from llm_bawt.search import factory
    from llm_bawt.search.settings import SearchSettings

    _every_search_available(monkeypatch)
    outcomes: dict[str, object] = {}
    stub_integrations(monkeypatch, outcomes)
    off: set[str] = set()
    monkeypatch.setattr(factory, "search_settings", lambda config: SearchSettings(off=frozenset(off)))

    def offered() -> bool:
        return "reddit" in factory.connected_sources(_config())

    assert not offered()
    outcomes["reddit"] = STORED_REDDIT
    assert offered()
    off.add("reddit")
    assert not offered()
    off.clear()
    outcomes["reddit"] = ConnectionUnavailable("not_connected")
    assert not offered()


def test_a_real_reddit_record_is_read_and_a_disconnect_turns_it_off(monkeypatch):
    from llm_bawt.integrations.credential_integrations import CredentialIntegrations
    from llm_bawt.search.credentials import reddit_credentials

    config = _config(REDDIT_CLIENT_ID="legacy-id", REDDIT_CLIENT_SECRET="legacy-secret")
    with real_credential_store(monkeypatch) as (_store, rotate_root):
        manager = CredentialIntegrations(SimpleNamespace())
        manager.configure("reddit", STORED_REDDIT)
        assert reddit_credentials(config).client_secret == CLIENT_SECRET

        assert manager.disconnect("reddit") is True
        assert reddit_credentials(config).problem == "not_connected"

        manager.configure("reddit", STORED_REDDIT)
        rotate_root()
        assert reddit_credentials(config).problem == "unreadable"


# --- source (TASK-1613) -----------------------------------------------------------


def test_resolved_credentials_report_their_source(monkeypatch):
    legacy = {"client_id": "legacy-id", "client_secret": "legacy-secret"}
    names = ("LLM_BAWT_REDDIT_CLIENT_ID", "LLM_BAWT_REDDIT_CLIENT_SECRET")

    stub_integrations(monkeypatch, {"reddit": STORED_REDDIT})
    stored = connection_secrets.resolve_integration(_config(), "reddit", legacy, legacy_names=names)
    assert (stored.source, stored.meta["client_id"]) == ("record", "stored-id")

    stub_integrations(monkeypatch, {})
    fallback = connection_secrets.resolve_integration(_config(), "reddit", legacy, legacy_names=names)
    assert (fallback.source, fallback.meta["client_id"]) == ("legacy", "legacy-id")
