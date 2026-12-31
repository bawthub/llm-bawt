"""TASK-1476: integrations configured by entering credentials.

The credentials form writes the same ``integration_connection:<id>`` row that
``GET /v1/internal/connections/integration/<id>`` reads. Secrets are
write-only: descriptors and save responses never echo them.
"""

from __future__ import annotations

import json

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import text

from llm_bawt.integrations.connections import IntegrationError, IntegrationStore
from llm_bawt.integrations.credential_integrations import (
    AUTH_METHOD,
    CREDENTIAL_INTEGRATIONS,
    CredentialIntegrations,
)
from llm_bawt.providers.connection_secrets import BAWTHUB_READABLE, FieldSpec, read_connection
from llm_bawt.providers import crypto
from llm_bawt.providers.base import ConnectionRecord, STATUS_CONNECTED
from llm_bawt.service.routes import integrations as routes
from llm_bawt.service.routes.service_auth import require_service_token
from tests.support.stores import settings_store

SECRET = "fixture-secret-do-not-echo"
SONARR_SPEC = FieldSpec(secret=("api_key",), meta=("url",))
VALID = {
    "sonarr": {"url": "https://sonarr.example", "api_key": SECRET},
    "object-store": {
        "endpoint": "https://s3.example", "region": "garage", "bucket": "blobs",
        "access_key_id": "fixture-access-id", "secret_access_key": SECRET,
    },
    "azure-speech": {"region": "eastus", "key": SECRET},
    "home-assistant": {"url": "https://ha.example", "token": SECRET},
    "moshi": {"url": "http://gpu.example:8089", "api_key": SECRET},
}


@pytest.fixture
def store(monkeypatch):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    runtime = settings_store()
    made = object.__new__(IntegrationStore)
    made._store = runtime
    return made


@pytest.fixture
def manager(store):
    return CredentialIntegrations(None, store=store)


def _raw_row(store, integration_id):
    return store._store.get_scope_settings("global", "*")[store._key(integration_id)]


# --- contract -----------------------------------------------------------------

def test_read_contract_field_names_are_frozen():
    # BawtHub's consumer depends on these exact names; the reader derives them
    # from the writer's definitions, so a rename must fail here first.
    assert {k: v for k, v in BAWTHUB_READABLE.items() if k[0] == "integration"} == {
        ("integration", "object-store"): FieldSpec(
            secret=("access_key_id", "secret_access_key"), meta=("endpoint", "region", "bucket"),
        ),
        ("integration", "azure-speech"): FieldSpec(
            secret=("key",), meta_any=("region", "endpoint"), meta_optional=("region", "endpoint"),
        ),
        ("integration", "moshi"): FieldSpec(secret=(), meta=("url",), secret_optional=("api_key",)),
    }


def test_only_bawthub_readable_integrations_are_on_the_bawthub_allowlist():
    assert {("integration", i) for i, d in CREDENTIAL_INTEGRATIONS.items() if d.bawthub_readable} == {
        k for k in BAWTHUB_READABLE if k[0] == "integration"
    }
    # The media stack's, Reddit's, Home Assistant's and the mailbox's credentials
    # are read in-process by llm-bawt only.
    assert {i for i, d in CREDENTIAL_INTEGRATIONS.items() if not d.bawthub_readable} == {
        "sonarr", "radarr", "sabnzbd", "reddit", "email", "calendar", "home-assistant",
    }


# --- save and read back ---------------------------------------------------------

def test_an_optional_secret_left_blank_still_reads_back(manager, store):
    # TASK-3023: a Moshi server without an API key is a complete record.
    descriptor = manager.configure("moshi", {"url": "http://gpu.example:8089", "api_key": ""})
    assert descriptor["connection"]["connected"] is True
    result = read_connection(None, "integration", "moshi", BAWTHUB_READABLE[("integration", "moshi")], store=store)
    assert result is not None and result.meta == {"url": "http://gpu.example:8089"} and result.secret == {}


def test_saving_again_keeps_an_optional_secret_the_server_cannot_read(manager, store, monkeypatch):
    """TASK-4167: a blank box keeps the stored key, readable or not."""
    manager.configure("moshi", VALID["moshi"])
    right = crypto._get_fernet
    monkeypatch.setattr(crypto, "_get_fernet", lambda: Fernet(Fernet.generate_key()))
    manager.configure("moshi", {"url": VALID["moshi"]["url"], "api_key": ""})
    monkeypatch.setattr(crypto, "_get_fernet", right)
    assert store.load("moshi").secret == {"api_key": SECRET}


@pytest.mark.parametrize("integration_id", [i for i in VALID if ("integration", i) in BAWTHUB_READABLE])
def test_saved_credentials_read_back_through_the_internal_contract(manager, store, integration_id):
    descriptor = manager.configure(integration_id, VALID[integration_id])
    assert descriptor["connection"]["connected"] is True
    result = read_connection(None, "integration", integration_id,
                             BAWTHUB_READABLE[("integration", integration_id)], store=store)
    assert result is not None
    assert {**result.meta, **result.secret} == VALID[integration_id]


@pytest.mark.parametrize("integration_id", list(VALID))
def test_secrets_are_encrypted_at_rest_and_never_echoed(manager, store, integration_id):
    descriptor = manager.configure(integration_id, VALID[integration_id])
    assert SECRET not in json.dumps(descriptor)
    assert SECRET not in json.dumps(manager.descriptor(integration_id))
    raw = _raw_row(store, integration_id)
    assert SECRET not in json.dumps({k: v for k, v in raw.items() if k != "secret_enc"})
    assert raw["status"] == STATUS_CONNECTED and raw["auth_method"] == AUTH_METHOD
    secret_fields = [f for f in descriptor["fields"] if f["kind"] == "secret"]
    assert secret_fields and all(f["set"] is True and "value" not in f for f in secret_fields)


def test_descriptor_before_save_reports_nothing_set(manager):
    descriptor = manager.descriptor("sonarr")
    assert descriptor["configured"] is False
    assert descriptor["connection"]["connected"] is False
    assert {f["name"]: f.get("set", f.get("value")) for f in descriptor["fields"]} == {"url": "", "api_key": False}


def test_blank_secret_keeps_the_stored_one(manager, store):
    manager.configure("sonarr", VALID["sonarr"])
    manager.configure("sonarr", {"url": "https://sonarr.example", "api_key": "  "})
    result = read_connection(None, "integration", "sonarr", SONARR_SPEC, store=store)
    assert result.meta == {"url": "https://sonarr.example"}
    assert result.secret == {"api_key": SECRET}


@pytest.mark.parametrize("integration_id, url_field", [
    ("sonarr", "url"), ("home-assistant", "url"), ("object-store", "endpoint")])
def test_new_address_never_inherits_the_stored_secret(manager, store, integration_id, url_field):
    # TASK-2370: a blank secret with a changed URL would send the stored token
    # to the new server, so the save is refused and nothing changes.
    manager.configure(integration_id, VALID[integration_id])
    before = store.load(integration_id)
    blanks = {f.name: "" for f in CREDENTIAL_INTEGRATIONS[integration_id].fields if f.secret}
    with pytest.raises(IntegrationError, match="secret_reentry_required"):
        manager.configure(integration_id, {url_field: "https://attacker.example", **blanks})
    after = store.load(integration_id)
    assert (after.meta, after.secret) == (before.meta, before.secret)


def test_new_address_with_every_secret_reentered_saves(manager, store):
    manager.configure("sonarr", VALID["sonarr"])
    manager.configure("sonarr", {"url": "https://sonarr2.example", "api_key": "fresh-key"})
    result = store.load("sonarr")
    assert result.meta == {"url": "https://sonarr2.example"} and result.secret == {"api_key": "fresh-key"}


def test_new_address_with_one_secret_left_blank_is_refused(manager, store):
    manager.configure("object-store", VALID["object-store"])
    with pytest.raises(IntegrationError, match="secret_reentry_required"):
        manager.configure("object-store", {"endpoint": "https://s3b.example", "access_key_id": "id2",
                                           "secret_access_key": ""})
    assert store.load("object-store").secret["access_key_id"] == "fixture-access-id"


@pytest.mark.parametrize("start, edit", [
    # A region is part of the hostname (https://{region}.tts.speech.microsoft.com).
    ({"region": "eastus", "key": SECRET}, {"region": "westus", "key": ""}),
    # Clearing the endpoint sends the key to the region's server instead.
    ({"region": "eastus", "endpoint": "https://speech.example", "key": SECRET}, {"endpoint": ""}),
    ({"endpoint": "https://speech.example", "key": SECRET}, {"region": "westus", "endpoint": ""}),
])
def test_any_change_to_the_effective_address_needs_the_key_again(manager, store, start, edit):
    manager.configure("azure-speech", start)
    before = store.load("azure-speech")
    with pytest.raises(IntegrationError, match="secret_reentry_required"):
        manager.configure("azure-speech", edit)
    after = store.load("azure-speech")
    assert (after.meta, after.secret) == (before.meta, before.secret)
    manager.configure("azure-speech", {**edit, "key": "fresh-key"})
    assert store.load("azure-speech").secret == {"key": "fresh-key"}


def test_object_store_region_change_needs_the_keys_again(manager, store):
    manager.configure("object-store", VALID["object-store"])
    with pytest.raises(IntegrationError, match="secret_reentry_required"):
        manager.configure("object-store", {"region": "eu-west-1"})


def test_unchanged_address_keeps_secrets_on_other_edits(manager, store):
    manager.configure("azure-speech", VALID["azure-speech"])
    manager.configure("azure-speech", {"region": "eastus", "endpoint": "", "key": ""})
    assert store.load("azure-speech").secret == {"key": SECRET}


@pytest.mark.parametrize("region", ["receiver.example/", "receiver.example", "east us", "-eastus", "x" * 64, "a/b"])
def test_region_must_be_one_hostname_label(manager, store, region):
    manager.configure("azure-speech", VALID["azure-speech"])
    with pytest.raises(IntegrationError, match="invalid_region"):
        manager.configure("azure-speech", {"region": region, "key": "fresh-key"})
    assert store.load("azure-speech").meta == {"region": "eastus"}


def test_new_secret_replaces_the_stored_one(manager, store):
    manager.configure("sonarr", VALID["sonarr"])
    manager.configure("sonarr", {"api_key": "rotated-key"})
    result = read_connection(None, "integration", "sonarr", SONARR_SPEC, store=store)
    assert result.secret == {"api_key": "rotated-key"}
    assert result.meta == {"url": "https://sonarr.example"}


def test_reconfigure_keeps_original_connected_at(manager, store):
    manager.configure("sonarr", VALID["sonarr"])
    first = _raw_row(store, "sonarr")["connected_at"]
    manager.configure("sonarr", {"url": "https://other.example", "api_key": SECRET})
    assert _raw_row(store, "sonarr")["connected_at"] == first


# --- validation -------------------------------------------------------------------

@pytest.mark.parametrize("values", [
    {"url": "https://sonarr.example"},                    # no key yet
    {"api_key": SECRET},                                  # no url
    {"url": "https://sonarr.example", "api_key": ""},
])
def test_missing_required_field_saves_nothing(manager, store, values):
    with pytest.raises(IntegrationError, match="missing_required_field"):
        manager.configure("sonarr", values)
    assert store.load("sonarr") is None


def test_azure_needs_region_or_endpoint(manager, store):
    with pytest.raises(IntegrationError, match="missing_required_field"):
        manager.configure("azure-speech", {"key": SECRET})
    manager.configure("azure-speech", {"endpoint": "https://speech.example", "key": SECRET})
    with pytest.raises(IntegrationError, match="missing_required_field"):
        manager.configure("azure-speech", {"endpoint": ""})
    assert store.load("azure-speech").meta == {"endpoint": "https://speech.example"}


@pytest.mark.parametrize("url", ["ftp://sonarr.example", "sonarr.example", "https://", "https://user:pw@sonarr.example"])
def test_url_fields_must_be_http_urls_without_userinfo(manager, url):
    with pytest.raises(IntegrationError, match="invalid_url"):
        manager.configure("sonarr", {"url": url, "api_key": SECRET})


def test_unknown_field_is_refused(manager, store):
    with pytest.raises(IntegrationError, match="invalid_field"):
        manager.configure("sonarr", {**VALID["sonarr"], "extra": "x"})
    assert store.load("sonarr") is None


def test_overlong_value_is_refused(manager):
    with pytest.raises(IntegrationError, match="field_too_long"):
        manager.configure("sonarr", {"url": "https://sonarr.example", "api_key": "x" * 5000})


def test_unknown_integration_is_refused(manager):
    with pytest.raises(IntegrationError, match="unknown_integration"):
        manager.configure("google-keep", {})


def test_store_unavailable_is_refused(manager, store):
    store._store.engine = None
    with pytest.raises(IntegrationError, match="storage_unavailable"):
        manager.configure("sonarr", VALID["sonarr"])


def _plant_foreign(store, integration_id="sonarr", value=None):
    """Write a row this form didn't create; returns its exact stored bytes."""
    if value is None:
        store.save(ConnectionRecord(provider=integration_id, status=STATUS_CONNECTED, auth_method="imported",
                                    meta={"url": "https://old.example"}, secret={"api_key": "old"}))
    else:
        store._store.set_value("global", "*", store._key(integration_id), value)
    return store.snapshot(integration_id).raw


@pytest.mark.parametrize("value", [None, "not-an-object", ["list"]])
def test_foreign_or_unreadable_row_is_reported_and_never_overwritten(manager, store, value):
    before = _plant_foreign(store, value=value)
    descriptor = manager.descriptor("sonarr")
    assert descriptor["configured"] is False and descriptor["managed_elsewhere"] is True
    with pytest.raises(IntegrationError, match="managed_elsewhere"):
        manager.configure("sonarr", VALID["sonarr"])
    assert store.snapshot("sonarr").raw == before


@pytest.mark.parametrize("value", [None, "not-an-object"])
def test_foreign_or_unreadable_row_is_never_disconnected(manager, store, value):
    before = _plant_foreign(store, value=value)
    with pytest.raises(IntegrationError, match="managed_elsewhere"):
        manager.disconnect("sonarr")
    assert store.snapshot("sonarr").raw == before


def test_own_row_reports_not_managed_elsewhere(manager):
    assert manager.descriptor("sonarr")["managed_elsewhere"] is False
    assert manager.configure("sonarr", VALID["sonarr"])["managed_elsewhere"] is False


def test_disconnect_removes_the_record(manager, store):
    manager.configure("moshi", VALID["moshi"])
    assert manager.disconnect("moshi") is True
    assert store.load("moshi") is None
    assert manager.disconnect("moshi") is False


# --- concurrent writers -----------------------------------------------------------

def _interleave(monkeypatch, store, write):
    """Run ``write`` once, right after the next snapshot read (a racing writer)."""
    real = store.snapshot
    pending = [write]

    def snapshot(provider):
        result = real(provider)
        if pending:
            pending.pop()()
        return result

    monkeypatch.setattr(store, "snapshot", snapshot)


def test_blank_secret_save_racing_a_rotation_keeps_the_new_key(manager, store, monkeypatch):
    manager.configure("sonarr", {"url": "https://sonarr.example", "api_key": "K0"})
    other = CredentialIntegrations(None, store=store)
    _interleave(monkeypatch, store, lambda: other.configure("sonarr", {"api_key": "K1"}))
    manager.configure("sonarr", {"url": "https://sonarr.example", "api_key": ""})
    result = store.load("sonarr")
    assert result.secret == {"api_key": "K1"}
    assert result.meta == {"url": "https://sonarr.example"}


def test_first_save_racing_another_first_save_retries_onto_its_row(manager, store, monkeypatch):
    # Both see no row; the loser's insert hits the unique index and re-merges.
    other = CredentialIntegrations(None, store=store)
    _interleave(monkeypatch, store, lambda: other.configure(
        "object-store", {**VALID["object-store"], "region": "a", "access_key_id": "first-id"}))
    manager.configure("object-store", {**VALID["object-store"], "access_key_id": "second-id"})
    result = store.load("object-store")
    assert result.meta["region"] == "garage" and result.secret["access_key_id"] == "second-id"
    with store._store.engine.connect() as conn:
        assert conn.execute(text("SELECT count(*) FROM runtime_settings")).scalar() == 1


def test_save_racing_a_foreign_writer_does_not_overwrite_it(manager, store, monkeypatch):
    manager.configure("sonarr", VALID["sonarr"])
    _interleave(monkeypatch, store, lambda: _plant_foreign(store))
    with pytest.raises(IntegrationError, match="managed_elsewhere"):
        manager.configure("sonarr", {"url": "https://sonarr2.example", "api_key": SECRET})
    assert store.load("sonarr").auth_method == "imported"


def test_disconnect_racing_a_foreign_writer_does_not_delete_it(manager, store, monkeypatch):
    manager.configure("sonarr", VALID["sonarr"])
    _interleave(monkeypatch, store, lambda: _plant_foreign(store))
    with pytest.raises(IntegrationError, match="managed_elsewhere"):
        manager.disconnect("sonarr")
    assert store.load("sonarr").auth_method == "imported"


def test_save_that_keeps_losing_the_race_reports_conflict(manager, store, monkeypatch):
    manager.configure("sonarr", VALID["sonarr"])
    monkeypatch.setattr(store, "replace", lambda *_args: False)
    with pytest.raises(IntegrationError, match="conflict"):
        manager.configure("sonarr", {"url": "https://sonarr2.example", "api_key": SECRET})
    assert store.load("sonarr").meta == {"url": "https://sonarr.example"}


# --- routes -----------------------------------------------------------------------

@pytest.fixture
def client(manager, monkeypatch):
    monkeypatch.setattr(routes, "get_service", lambda: type("Service", (), {"config": None})())
    monkeypatch.setattr(routes, "CredentialIntegrations", lambda _config: manager)
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[require_service_token] = lambda: None
    return TestClient(app)


def test_put_credentials_saves_and_never_echoes_secret(client, store):
    response = client.put("/v1/integrations/sonarr/credentials", json={"values": VALID["sonarr"]})
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert SECRET not in response.text
    assert response.json()["connection"]["connected"] is True
    assert store.load("sonarr").secret == {"api_key": SECRET}


def test_put_credentials_validation_error_is_400(client, store):
    response = client.put("/v1/integrations/sonarr/credentials", json={"values": {"url": "nope", "api_key": SECRET}})
    assert response.status_code == 400
    assert response.json()["detail"] == "invalid_url"
    assert SECRET not in response.text


@pytest.mark.parametrize("body", [
    {"values": {f"f{i}": SECRET for i in range(17)}},          # too many values
    {"values": {"url": "https://sonarr.example", "api_key": [SECRET]}},  # nested type error
    {"values": {"api_key": {"nested": SECRET}}},
    {"values": {"api_key": 7}, "extra": SECRET},
    {"values": [SECRET]},
    [SECRET],
    SECRET,
])
def test_put_credentials_malformed_body_never_echoes_input(client, store, body):
    response = client.put("/v1/integrations/sonarr/credentials", json=body)
    assert response.status_code == 400
    assert response.json() == {"detail": "invalid_field"}
    assert SECRET not in response.text
    assert store.load("sonarr") is None


def test_put_credentials_invalid_json_never_echoes_input(client):
    response = client.put("/v1/integrations/sonarr/credentials", content=f'{{"values": "{SECRET}',
                          headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert SECRET not in response.text


def test_put_and_delete_refuse_a_foreign_row(client, store):
    before = _plant_foreign(store)
    put = client.put("/v1/integrations/sonarr/credentials", json={"values": VALID["sonarr"]})
    assert put.status_code == 400 and put.json()["detail"] == "managed_elsewhere"
    assert SECRET not in put.text
    delete = client.delete("/v1/integrations/sonarr")
    assert delete.status_code == 400 and delete.json()["detail"] == "managed_elsewhere"
    assert store.snapshot("sonarr").raw == before


def test_put_credentials_unknown_integration_is_404():
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[require_service_token] = lambda: None
    response = TestClient(app).put("/v1/integrations/google-keep/credentials", json={"values": {}})
    assert response.status_code == 404


def test_delete_routes_credential_integrations_to_their_manager(client, store):
    client.put("/v1/integrations/moshi/credentials", json={"values": VALID["moshi"]})
    response = client.delete("/v1/integrations/moshi")
    assert response.status_code == 200 and response.json() == {"disconnected": True}
    assert store.load("moshi") is None


# --- checked before saving (TASK-4795) ------------------------------------------

MAILBOX = {"address": "assistant@mail.example", "imap_url": "imaps://imap.mail.example:993",
           "smtp_url": "smtps://smtp.mail.example:465", "username": "", "password": SECRET}


@pytest.fixture
def mail_server(monkeypatch):
    """A mail server that accepts only ``SECRET``; returns the accounts that signed in."""
    seen = []

    def check(account):
        seen.append(account)
        if account.password != SECRET:
            raise routes.email_account.EmailError("imap_login_failed")
        return {"ok": True}

    monkeypatch.setattr(routes.email_account, "check", check)
    monkeypatch.setattr(routes, "sources_changed", lambda *_args: None)
    return seen


def test_a_checked_save_signs_in_with_exactly_what_it_saves(client, store, mail_server):
    response = client.put("/v1/integrations/email/credentials?check=true", json={"values": MAILBOX})
    assert response.status_code == 200 and SECRET not in response.text
    account = mail_server[0]
    assert (account.address, account.imap_host, account.smtp_host, account.username) == (
        "assistant@mail.example", "imap.mail.example", "smtp.mail.example", "assistant@mail.example")
    assert store.load("email").secret == {"password": SECRET}


def test_a_refused_password_leaves_the_working_mailbox_alone(client, store, mail_server):
    client.put("/v1/integrations/email/credentials?check=true", json={"values": MAILBOX})
    before = store.snapshot("email").raw
    wrong = {**MAILBOX, "address": "other@mail.example", "password": "mistyped-password"}
    response = client.put("/v1/integrations/email/credentials?check=true", json={"values": wrong})
    assert response.status_code == 400
    assert response.json() == {"code": "imap_login_failed", "error": (
        "The mail server refused the sign-in. Check the address and use an app password.")}
    assert store.snapshot("email").raw == before


def test_a_checked_save_counts_as_a_new_connection(client, store, mail_server, monkeypatch):
    client.put("/v1/integrations/email/credentials?check=true", json={"values": MAILBOX})
    first = store.load("email").connected_at
    monkeypatch.setattr("llm_bawt.providers.base._now", lambda: "2099-01-01T00:00:00+00:00")
    client.put("/v1/integrations/email/credentials?check=true", json={"values": MAILBOX})
    assert store.load("email").connected_at == "2099-01-01T00:00:00+00:00" != first


def test_only_email_can_be_checked_before_saving(client, store):
    response = client.put("/v1/integrations/sonarr/credentials?check=true", json={"values": VALID["sonarr"]})
    assert response.status_code == 400 and store.load("sonarr") is None
