"""TASK-2942: bot secrets from the in-chat secret form.

They share the encrypted bawthub-auth table as ``bot/<name>``, may expire,
are listed by name and dates only, and bot scripts read one value through
the bridge ``bot_secrets`` gate, never the ``vault`` gate.
"""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from uuid import uuid4

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.exc import OperationalError
from sqlalchemy.pool import StaticPool

from agent_bridge import bawt_secret, bridge_token
from agent_bridge.approval import ApprovalPolicy
from llm_bawt import task_turn_context
from llm_bawt.bawthub_auth import TOKEN_ENV, TOKEN_FILE_ENV
from llm_bawt.bawthub_auth.secret_store import BawtHubAuthSecretStore, SecretNote, is_bot_secret, valid_secret_name
from llm_bawt.mcp_server import secret_tools
from llm_bawt.service import bridge_gate
from llm_bawt.providers import crypto
from llm_bawt.service.routes import bawthub_auth_secrets as route
from tests.store_tables import create_store_tables

TOKEN = "fixture-service-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
URL = "/v1/internal/secrets/bawthub-auth"
GATE_TOKEN = "fixture-bot-secrets-token"


class Clock:
    def __init__(self):
        self.now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


@pytest.fixture
def engine():
    return create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool)


@pytest.fixture
def store(monkeypatch, engine, clock):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(crypto, "_get_fernet", lambda: fernet)
    return BawtHubAuthSecretStore(create_store_tables(engine), now=clock)


@pytest.fixture
def client(store, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.delenv(TOKEN_FILE_ENV, raising=False)

    def gate_check(request, gate):
        assert gate is bridge_gate.BOT_SECRETS
        if request.headers.get(bridge_gate.HEADER) != GATE_TOKEN:
            raise HTTPException(401, "bad bridge token")

    monkeypatch.setattr(bridge_gate, "check", gate_check)
    app = FastAPI()
    app.include_router(route.router)
    app.include_router(route.list_router)
    app.include_router(route.read_router)
    app.dependency_overrides[route.get_secret_store] = lambda: store
    return TestClient(app)


# --- names -------------------------------------------------------------------

@pytest.mark.parametrize("name,ok", [
    ("bot/github-token", True), ("bot/a", True), ("bot/x.y_z-1", True),
    ("bot/", False), ("bot/Upper", False), ("bot/-lead", False), ("bot/a/b", False),
    ("bot/" + "a" * 64, False),
])
def test_bot_names(name, ok):
    assert is_bot_secret(name) is ok
    assert valid_secret_name(name) is ok


# --- store -------------------------------------------------------------------

def test_expired_secret_is_deleted_on_read_and_list(store, engine, clock):
    store.put("bot/short", "v1", clock.now + timedelta(minutes=5))
    store.put("bot/keep", "v2")
    assert store.get("bot/short") == "v1"
    assert [i.name for i in store.list_bot()] == ["keep", "short"]

    clock.now += timedelta(minutes=5)
    assert store.get("bot/short") is None
    assert [i.name for i in store.list_bot()] == ["keep"]
    with engine.connect() as conn:
        names = [r[0] for r in conn.execute(text("SELECT name FROM bawthub_auth_secrets"))]
    assert names == ["bot/keep"]  # actually deleted, not just hidden


def test_put_replaces_value_and_expiry(store, clock):
    store.put("bot/t", "old", clock.now + timedelta(hours=1))
    assert store.put("bot/t", "new") is False
    clock.now += timedelta(days=30)
    assert store.get("bot/t") == "new"
    assert store.info("bot/t").expires_at is None


def test_only_bot_secrets_expire_or_delete(store, clock):
    with pytest.raises(ValueError):
        store.put("oidc/x", "v", clock.now + timedelta(hours=1))
    store.put("oidc/x", "v")
    with pytest.raises(ValueError):
        store.delete("oidc/x")
    assert store.get("oidc/x") == "v"


# --- service routes ----------------------------------------------------------

def test_put_with_expiry_list_and_delete(client, store):
    put = client.put(f"{URL}/bot/api-key", headers=AUTH,
                     json={"value": "fixture-value-123", "expires_in_seconds": 3600})
    assert put.status_code == 200
    body = put.json()
    assert body["created"] is True and body["expires_at"]
    assert "fixture-value-123" not in put.text

    listed = client.get("/v1/internal/bot-secrets", headers=AUTH)
    assert listed.status_code == 200
    [entry] = listed.json()["secrets"]
    assert entry["name"] == "api-key" and entry["expires_at"]
    assert "fixture-value-123" not in listed.text

    assert client.delete(f"{URL}/bot/api-key", headers=AUTH).json() == {"name": "bot/api-key", "deleted": True}
    assert client.delete(f"{URL}/bot/api-key", headers=AUTH).status_code == 404
    assert client.get("/v1/internal/bot-secrets", headers=AUTH).json() == {"secrets": []}


def test_expiry_refused_for_auth_secrets_and_delete_refused(client, store):
    assert client.put(f"{URL}/oidc/x", headers=AUTH,
                      json={"value": "v", "expires_in_seconds": 3600}).status_code == 422
    store.put("oidc/x", "v")
    assert client.delete(f"{URL}/oidc/x", headers=AUTH).status_code == 404
    assert store.get("oidc/x") == "v"


@pytest.mark.parametrize("seconds", [0, 59, 366 * 24 * 3600 + 1])
def test_expiry_bounds(client, seconds):
    response = client.put(f"{URL}/bot/t", headers=AUTH, json={"value": "v", "expires_in_seconds": seconds})
    assert response.status_code == 422


def test_single_segment_bot_routes(client, store):
    # BawtHub's user-bound proxy matches OpenAPI templates segment by segment.
    paths = client.app.openapi()["paths"]
    assert {"put", "delete"} <= set(paths["/v1/internal/bot-secrets/{short_name}"])

    put = client.put("/v1/internal/bot-secrets/api-key", headers=AUTH,
                     json={"value": "fixture-value-456", "expires_in_seconds": 3600})
    assert put.status_code == 200 and put.json()["name"] == "bot/api-key"
    assert "fixture-value-456" not in put.text
    assert store.get("bot/api-key") == "fixture-value-456"
    assert client.delete("/v1/internal/bot-secrets/api-key", headers=AUTH).json()["deleted"] is True
    assert store.get("bot/api-key") is None


def test_list_and_delete_need_service_token(client, store):
    store.put("bot/t", "v")
    assert client.get("/v1/internal/bot-secrets").status_code == 401
    assert client.delete(f"{URL}/bot/t").status_code == 401
    assert client.put("/v1/internal/bot-secrets/t", json={"value": "w"}).status_code == 401
    assert client.delete("/v1/internal/bot-secrets/t").status_code == 401
    assert store.get("bot/t") == "v"


# --- purpose, origin and edits (TASK-4735) -------------------------------------

BOT_URL = "/v1/internal/bot-secrets"


def test_a_save_says_what_it_is_for_and_who_it_came_from(client):
    client.put(f"{BOT_URL}/wiki?user_id=example-user", headers=AUTH,
               json={"value": "fixture-v", "purpose": " Post notes ", "asked_by": "helper"})
    client.put(f"{BOT_URL}/old", headers=AUTH, json={"value": "fixture-v"})
    old, wiki = client.get(BOT_URL, headers=AUTH).json()["secrets"]
    assert (wiki["purpose"], wiki["asked_by"], wiki["added_by"]) == ("Post notes", "helper", "example-user")
    assert (old["purpose"], old["asked_by"], old["added_by"]) == (None, None, None)

    # A new value alone keeps what was said about it.
    client.put(f"{BOT_URL}/wiki", headers=AUTH, json={"value": "fixture-w"})
    assert client.get(BOT_URL, headers=AUTH).json()["secrets"][1]["purpose"] == "Post notes"


def test_create_only_never_replaces_a_name_in_use(client, store):
    body = {"value": "fixture-new", "create_only": True}
    assert client.put(f"{BOT_URL}/t", headers=AUTH, json=body).json()["created"] is True
    store.put("bot/t", "fixture-kept")
    assert client.put(f"{BOT_URL}/t", headers=AUTH, json=body).status_code == 409
    assert store.get("bot/t") == "fixture-kept"


def test_create_only_takes_a_name_whose_secret_expired(store, clock):
    store.put("bot/t", "old", clock.now + timedelta(minutes=1))
    clock.now += timedelta(minutes=2)
    assert store.create_if_absent("bot/t", "new") is True


def test_an_edit_changes_only_what_it_is_given(client, store, clock):
    expires = clock.now + timedelta(days=30)
    store.put("bot/t", "fixture-old", expires)
    saved = clock.now
    clock.now += timedelta(days=1)

    edited = client.patch(f"{BOT_URL}/t", headers=AUTH, json={"purpose": "Log in"}).json()
    assert edited["purpose"] == "Log in"
    info = store.info("bot/t")
    assert (info.expires_at, info.updated_at) == (expires, saved)
    assert store.get("bot/t") == "fixture-old"

    replaced = client.patch(f"{BOT_URL}/t", headers=AUTH, json={"value": "fixture-new"})
    assert "fixture-new" not in replaced.text and replaced.json()["purpose"] == "Log in"
    info = store.info("bot/t")
    assert (info.expires_at, info.updated_at) == (expires, clock.now)
    assert store.get("bot/t") == "fixture-new"

    assert client.patch(f"{BOT_URL}/t", headers=AUTH, json={"expires_in_seconds": None}).json()["expires_at"] is None


def test_an_edit_is_refused_without_the_bearer_a_name_or_a_valid_body(client, store):
    store.put("bot/t", "fixture-kept")
    store.put("oidc/x", "v")
    assert client.patch(f"{BOT_URL}/t", json={"purpose": "x"}).status_code == 401
    for name in ("gone", "Upper", "oidc%2Fx"):
        assert client.patch(f"{BOT_URL}/{name}", headers=AUTH, json={"purpose": "x"}).status_code == 404, name
    for body in ({"value": ""}, {"purpose": "x" * 301}, {"expires_in_seconds": 1}, {"other": 1}):
        assert client.patch(f"{BOT_URL}/t", headers=AUTH, json=body).status_code == 422, body
    assert store.get("bot/t") == "fixture-kept"
    assert client.put(f"{URL}/oidc/x", headers=AUTH, json={"value": "w", "purpose": "x"}).status_code == 422


def test_copies_made_to_show_are_not_listed(client, store, clock):
    shared = store.share("v", clock.now + timedelta(hours=1))
    store.put("bot/show-room", "v")
    assert [i.name for i in store.list_bot()] == ["show-room"]
    # One a person saved is listed even when its name looks like a copy's.
    store.put("bot/show-0123456789abcdef", "v")
    store.put("bot/show-fedcba9876543210", "v", clock.now + timedelta(hours=1), SecretNote(added_by="alice"))
    assert [i.name for i in store.list_bot()] == ["show-0123456789abcdef", "show-fedcba9876543210", "show-room"]
    assert store.info(f"bot/{shared}") is not None


# --- bot read route ----------------------------------------------------------

def test_bot_read_needs_bot_secrets_token(client, store):
    store.put("bot/t", "fixture-value")
    assert client.get("/v1/bot-secrets/t").status_code == 401
    assert client.get("/v1/bot-secrets/t", headers=AUTH).status_code == 401  # service bearer isn't enough
    ok = client.get("/v1/bot-secrets/t", headers={bridge_gate.HEADER: GATE_TOKEN})
    assert ok.status_code == 200
    assert ok.json() == {"name": "t", "value": "fixture-value"}
    assert ok.headers["Cache-Control"] == "no-store"


def test_bot_read_only_bot_names(client, store):
    store.put("oidc/x", "auth-value")
    headers = {bridge_gate.HEADER: GATE_TOKEN}
    for path in ("oidc%2Fx", "x", "..", "Upper"):
        response = client.get(f"/v1/bot-secrets/{path}", headers=headers)
        assert response.status_code == 404
        assert "auth-value" not in response.text


def test_bot_read_after_expiry_is_404(client, store, clock):
    store.put("bot/t", "v", clock.now + timedelta(minutes=1))
    clock.now += timedelta(minutes=2)
    assert client.get("/v1/bot-secrets/t", headers={bridge_gate.HEADER: GATE_TOKEN}).status_code == 404


# --- bawt-secret -------------------------------------------------------------

class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_bawt_secret_sends_gate_token_and_prints_value(tmp_path, monkeypatch, capsys):
    token_file = tmp_path / "bot-secrets"
    token_file.write_text(GATE_TOKEN + "\n")
    env = {"BRIDGE_BOT_SECRETS_TOKEN_FILE": str(token_file), "LLM_BAWT_API_URL": "http://app.test:1/"}
    seen = {}

    def opener(request, timeout):
        seen["url"] = request.full_url
        seen["token"] = request.get_header(bridge_token.HEADER.capitalize())
        return _Response(json.dumps({"name": "t", "value": "fixture-value"}).encode())

    assert bawt_secret.fetch("t", env, opener) == "fixture-value"
    assert seen == {"url": "http://app.test:1/v1/bot-secrets/t", "token": GATE_TOKEN}

    monkeypatch.setattr(bawt_secret, "fetch", lambda name: "fixture-value")
    assert bawt_secret.main(["t"]) == 0
    out = capsys.readouterr()
    assert out.out == "fixture-value"  # no trailing newline
    assert "fixture-value" not in out.err


def test_bawt_secret_missing_and_errors(monkeypatch, capsys):
    def not_found(request, timeout):
        raise urllib.error.HTTPError(request.full_url, 404, "nf", {}, None)

    assert bawt_secret.fetch("t", {}, not_found) is None
    monkeypatch.setattr(bawt_secret, "fetch", lambda name: None)
    assert bawt_secret.main(["t"]) == 1
    assert bawt_secret.main(["Bad Name"]) == 2
    assert bawt_secret.main([]) == 2
    assert capsys.readouterr().out == ""


# --- showing a secret to the user (TASK-3871) ---------------------------------

REVEAL = "/v1/internal/bot-secrets/{}/reveal?user_id=example-user"


def _reveals(engine):
    with engine.connect() as conn:
        return [tuple(r) for r in conn.execute(text("SELECT name, user_id FROM bot_secret_reveals"))]


def test_reveal_returns_value_uncached_and_records_the_view(client, store, engine, caplog):
    caplog.set_level("INFO")
    store.put("bot/t", "fixture-value-789")
    shown = client.post(REVEAL.format("t"), headers=AUTH)
    assert shown.json() == {"name": "t", "value": "fixture-value-789"}
    assert shown.headers["Cache-Control"] == "no-store"
    assert _reveals(engine) == [("bot/t", "example-user")]
    with engine.connect() as conn:
        rows = conn.execute(text("SELECT * FROM bot_secret_reveals")).all()
    assert "fixture-value-789" not in str(rows) + caplog.text


def test_reveal_refuses_everyone_but_the_service_bearer(client, store, engine):
    store.put("bot/t", "v")
    assert client.post(REVEAL.format("t")).status_code == 401
    assert client.post(REVEAL.format("t"), headers={bridge_gate.HEADER: GATE_TOKEN}).status_code == 401
    assert client.post("/v1/internal/bot-secrets/t/reveal", headers=AUTH).status_code == 422  # names no person
    assert client.get(REVEAL.format("t"), headers=AUTH).status_code == 405
    assert _reveals(engine) == []


def test_reveal_only_stored_unexpired_bot_secrets(client, store, engine, clock):
    store.put("oidc/x", "auth-value")
    store.put("bot/t", "v", clock.now + timedelta(minutes=1))
    clock.now += timedelta(minutes=2)
    for name in ("t", "gone", "x", "Upper", "oidc%2Fx"):
        response = client.post(REVEAL.format(name), headers=AUTH)
        assert response.status_code == 404 and "auth-value" not in response.text, name
    assert _reveals(engine) == []


def test_unrecorded_view_returns_no_value(store, engine):
    store.put("bot/t", "v")
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE bot_secret_reveals"))
    with pytest.raises(OperationalError):
        store.reveal("bot/t", "example-user")


def test_share_stores_a_new_expiring_name(client, store):
    headers = {bridge_gate.HEADER: GATE_TOKEN}
    first = client.post("/v1/bot-secrets", headers=headers, json={"value": "fixture-a"})
    second = client.post("/v1/bot-secrets", headers=headers, json={"value": "fixture-b"})
    assert first.status_code == 201 and "fixture-a" not in first.text
    one, two = first.json()["name"], second.json()["name"]
    assert one != two and one.startswith("show-")
    assert store.get(f"bot/{one}") == "fixture-a"
    assert store.info(f"bot/{one}").expires_at is not None


def test_share_needs_the_gate_and_bounds_expiry_without_echo(client):
    headers = {bridge_gate.HEADER: GATE_TOKEN}
    assert client.post("/v1/bot-secrets", json={"value": "v"}).status_code == 401
    assert client.post("/v1/bot-secrets", headers=AUTH, json={"value": "v"}).status_code == 401
    for seconds in (None, 59, 24 * 3600 + 1):
        refused = client.post("/v1/bot-secrets", headers=headers,
                              json={"value": "fixture-c", "expires_in_seconds": seconds})
        assert refused.status_code == 422 and "fixture-c" not in refused.text


def test_bawt_secret_share_prints_only_the_name(monkeypatch, capsys):
    seen = {}

    def opener(request, timeout):
        seen.update(json.loads(request.data), url=request.full_url)
        return _Response(json.dumps({"name": "show-ab12"}).encode())

    real = bawt_secret.share
    monkeypatch.setattr(bawt_secret, "share",
                        lambda value, minutes: real(value, minutes, {"LLM_BAWT_API_URL": "http://app.test"}, opener))
    monkeypatch.setattr("sys.stdin", io.StringIO(" fixture value \n"))
    assert bawt_secret.main(["--share", "5"]) == 0
    assert seen == {"value": " fixture value ", "expires_in_seconds": 300, "url": "http://app.test/v1/bot-secrets"}
    out = capsys.readouterr()
    assert out.out == "show-ab12\n" and "fixture value" not in out.err


@pytest.mark.parametrize("args,stdin", [(["--share"], ""), (["--share"], "\n"), (["--share", "0"], "v"),
                                        (["--share", "1441"], "v"), (["--share", "5", "x"], "v")])
def test_bawt_secret_share_usage(monkeypatch, capsys, args, stdin):
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    assert bawt_secret.main(args) == 2
    assert capsys.readouterr().out == ""


# --- one command puts up the card (TASK-3928) ---------------------------------

def test_show_receipt_needs_the_gate_and_a_signed_turn(client, store, engine, monkeypatch):
    fernet = Fernet(Fernet.generate_key())
    monkeypatch.setattr(task_turn_context, "_get_fernet", lambda: fernet)
    lookup = []
    monkeypatch.setattr(secret_tools, "_stored", lambda name: lookup.append(name) or (name == "t", None))
    header = task_turn_context.TASK_TURN_CONTEXT_HEADER
    turn = task_turn_context.mint_for_agent_turn(
        backend="claude-code", session_id=str(uuid4()), turn_id="turn-" + uuid4().hex,
        trigger_message_id=str(uuid4()), bot_id="fresh-bot", user_id="fixture-owner")
    policies = []
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(route, "get_tool_approval_policy_store",
                        lambda config: SimpleNamespace(compile_bundle=lambda: SimpleNamespace(policies=policies)))
    card = {"label": "Sample router", "username": "sample-admin"}
    gate = {bridge_gate.HEADER: GATE_TOKEN}
    url = "/v1/bot-secrets/{}/show"
    assert client.post(url.format("t"), headers={header: turn}, json=card).status_code == 401
    for headers in (gate, {**gate, header: ""}, {**gate, header: "forged"}):
        assert client.post(url.format("t"), headers=headers, json=card).status_code == 403
    assert lookup == []

    signed = {**gate, header: turn}
    assert client.post(url.format("t"), headers=signed).status_code == 422
    assert client.post(url.format("t"), headers=signed, json=card).json()["status"] == "shown"
    assert client.post(url.format("gone"), headers=signed, json=card).json()["status"] == "not_stored"
    assert client.post(url.format("Upper"), headers=signed, json=card).json()["status"] == "invalid_name"

    # Whatever approval rule covers the tool covers the command too.
    lookup.clear()
    rules = [{"tool_name": "secret_show"}, {"tool_name": "secret_show", "action": "deny"}, {"tool_name": "*"},
             {"tool_name": "secret_show", "matcher_type": "contains", "pattern": "router", "field": "label"},
             {"tool_name": "secret_show", "backend_scope": "claude-code"}]
    for rule in rules:
        policies[:] = [ApprovalPolicy.from_dict({"id": "p", **rule})]
        held = client.post(url.format("t"), headers=signed, json=card)
        assert held.json() == {"status": "approval_required", "name": "t"}, rule
    assert lookup == []
    policies[:] = [ApprovalPolicy.from_dict({"id": "p", "tool_name": "secret_request"})]
    assert client.post(url.format("t"), headers=signed, json=card).json()["status"] == "shown"


def _show_command(monkeypatch, answer):
    """Run ``--show`` against a fake app; returns the exit code and the requests."""
    sent = []

    def opener(request, timeout):
        sent.append(request)
        if request.full_url.endswith("/show"):
            return answer(request)
        return _Response(json.dumps({"name": "show-ab12"}).encode())

    env = {"LLM_BAWT_API_URL": "http://app.test", "LLM_BAWT_TASK_TURN_CONTEXT": "fixture-turn"}
    share, show = bawt_secret.share, bawt_secret.show
    monkeypatch.setenv("LLM_BAWT_TASK_TURN_CONTEXT", "fixture-turn")
    monkeypatch.setattr(bawt_secret, "share", lambda value: share(value, 60, env, opener))
    monkeypatch.setattr(bawt_secret, "show", lambda *card: show(*card, environ=env, opener=opener))
    monkeypatch.setattr("sys.stdin", io.StringIO("fixture-value\n"))
    return bawt_secret.main(["--show", "Sample router", "sample-admin"]), sent


def test_bawt_secret_show_prints_only_the_receipt(monkeypatch, capsys):
    receipt = {"status": "shown", "name": "show-ab12", "expires_at": "2026-01-01T13:00:00+00:00", "next_step": "ok"}
    code, sent = _show_command(monkeypatch, lambda request: _Response(json.dumps(receipt).encode()))
    out = capsys.readouterr()
    assert code == 0 and out.err == "" and out.out.count("\n") == 1
    assert json.loads(out.out) == {
        "card": "secret_show", **receipt, "label": "Sample router", "username": "sample-admin"}
    assert sent[1].full_url == "http://app.test/v1/bot-secrets/show-ab12/show"
    assert json.loads(sent[1].data) == {"label": "Sample router", "username": "sample-admin"}
    assert sent[1].get_header(bawt_secret.TURN_HEADER.capitalize()) == "fixture-turn"


@pytest.mark.parametrize("status", ["not_stored", "unavailable", "approval_required", None])
def test_bawt_secret_show_failure_prints_no_card_or_value(monkeypatch, capsys, status):
    def answer(request):
        if status is None:
            raise urllib.error.HTTPError(request.full_url, 403, "fixture-value", {}, None)
        return _Response(json.dumps({"status": status, "name": "show-ab12"}).encode())

    assert _show_command(monkeypatch, answer)[0] == 3
    out = capsys.readouterr()
    assert out.out == "" and out.err and "fixture-value" not in out.err


@pytest.mark.parametrize("args,stdin,turn", [
    (["--show"], "v", "t"), (["--show", " "], "v", "t"), (["--show", "a", "b", "c"], "v", "t"),
    (["--show", "a"], "", "t"), (["--show", "a"], "v", "")])
def test_bawt_secret_show_usage_stores_nothing(monkeypatch, capsys, args, stdin, turn):
    monkeypatch.setenv("LLM_BAWT_TASK_TURN_CONTEXT", turn)
    monkeypatch.setattr(bawt_secret, "share", lambda value: pytest.fail("stored"))
    monkeypatch.setattr("sys.stdin", io.StringIO(stdin))
    assert bawt_secret.main(args) == 2
    assert capsys.readouterr().out == ""
