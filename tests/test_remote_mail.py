"""TASK-2946: bot-to-bot mail between connected installs (no database)."""
from __future__ import annotations

import asyncio
import json

import pytest

from llm_bawt.entity_presentation import EntityPresentationResolver
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.remote_mail import endpoints, mail
from llm_bawt.remote_mail.address import AddressError, parse_address
from llm_bawt.remote_mail.store import Peer

SELF = {"install_id": "self-id", "name": "home"}


def run(coro):
    return asyncio.run(coro)


# --- addresses and envelopes ---------------------------------------------------

def test_address_parses_and_rejects():
    address = parse_address(" Beta@Hub ")
    assert (address.bot, address.install, str(address)) == ("beta", "hub", "beta@hub")
    for bad in ("beta", "@hub", "beta@", "beta@1hub", "da sh@hub", "a@b@c"):
        with pytest.raises(AddressError):
            parse_address(bad)


@pytest.mark.parametrize("origin,expected", [
    ("https://app.example.net", "app"), ("http://localhost:3000", "bawthub"),
    ("http://10.0.0.5:3000", "bawthub"), (None, "bawthub"), ("https://hub", "hub"),
])
def test_derived_name(origin, expected):
    assert mail.derived_name(origin) == expected


def test_envelope_id_follows_idempotency_key():
    one = mail.envelope(SELF, "alpha", "beta", "hi", "k1")
    assert one == {"id": one["id"], "from": {**SELF, "bot": "alpha"}, "to_bot": "beta", "message": "hi"}
    assert mail.envelope(SELF, "alpha", "beta", "hi again", "k1")["id"] == one["id"]
    assert mail.envelope(SELF, "alpha", "beta", "hi", None)["id"] != mail.envelope(SELF, "alpha", "beta", "hi", None)["id"]


def test_validate_envelope():
    raw = mail.envelope(SELF, "Alpha", "Beta", "hello", None)
    raw["from"]["bot"], raw["to_bot"] = "Alpha", "Beta"
    clean = mail.validate_envelope(raw)
    assert clean["from"]["bot"] == "alpha" and clean["to_bot"] == "beta"
    for broken in ({}, {**raw, "message": " "}, {**raw, "id": "../x"},
                   {**raw, "from": {**raw["from"], "name": "Bad Name"}},
                   {**raw, "from": {**raw["from"], "install_id": ""}}):
        with pytest.raises(mail.MailError):
            mail.validate_envelope(broken)


# --- send / receive routing ------------------------------------------------------

class FakeStore:
    def __init__(self, peers=()):
        self.peers = list(peers)
        self.outbox: list[tuple[str, dict]] = []
        self.seen_calls: list[tuple] = []

    def self_id(self):
        return SELF["install_id"]

    def peer_by_label(self, label):
        return next((p for p in self.peers if p.label == label), None)

    def seen(self, install_id, name, connection_slug=None):
        self.seen_calls.append((install_id, name, connection_slug))
        if install_id == SELF["install_id"]:
            raise ValueError("own install id")
        existing = next((p for p in self.peers if p.install_id == install_id), None)
        peer = Peer(install_id, name, connection_slug or (existing.connection_slug if existing else None))
        self.peers = [p for p in self.peers if p.install_id != install_id] + [peer]
        return peer

    def enqueue(self, to, envelope):
        self.outbox.append((to, envelope))
        return envelope["id"]


@pytest.fixture
def wired(monkeypatch):
    store = FakeStore()
    pushes: list[tuple[str, dict]] = []
    admitted: list[tuple[dict, Peer]] = []

    async def push(_config, slug, envelope):
        pushes.append((slug, envelope))
        return {"delivery_id": "d-1", "install": {"install_id": "hub-id", "name": "app"}}

    async def admit(envelope, peer):
        admitted.append((envelope, peer))
        return {"delivery_id": "local-1", "from": f"{envelope['from']['bot']}@{peer.label}"}

    monkeypatch.setattr(mail, "mail_store", lambda config=None: store)
    monkeypatch.setattr(mail, "self_identity", lambda config=None: dict(SELF))
    monkeypatch.setattr(mail, "_push", push)
    monkeypatch.setattr(mail, "admit", admit)
    return store, pushes, admitted


def test_send_to_unheard_install_pushes_over_connection_and_learns_it(wired):
    store, pushes, _ = wired
    receipt = run(mail.send(None, "alpha", "beta@hub", "hello", "k"))
    assert receipt["via"] == "connection" and receipt["remote_delivery_id"] == "d-1"
    assert pushes[0][0] == "hub" and pushes[0][1]["to_bot"] == "beta"
    assert pushes[0][1]["from"] == {**SELF, "bot": "alpha"}
    # The receiver's own name is "app", but here it is labelled by our connection slug.
    assert store.peer_by_label("hub").install_id == "hub-id"


def test_send_to_peer_without_connection_queues_in_outbox(wired):
    store, pushes, _ = wired
    store.peers.append(Peer("laptop-id", "laptop", None))
    receipt = run(mail.send(None, "beta", "alpha@laptop", "reply", None))
    assert receipt["via"] == "outbox" and receipt["queued"] is True and not pushes
    assert store.outbox[0][0] == "laptop-id" and store.outbox[0][1]["to_bot"] == "alpha"


def test_send_refuses_bad_address_and_empty_message(wired):
    with pytest.raises(mail.MailError):
        run(mail.send(None, "alpha", "beta", "hi"))
    with pytest.raises(mail.MailError):
        run(mail.send(None, "alpha", "beta@hub", "  "))


def test_receive_labels_sender_by_connection_slug_when_collected(wired):
    store, _, admitted = wired
    raw = mail.envelope({"install_id": "hub-id", "name": "app"}, "beta", "alpha", "pong", None)
    result = run(mail.receive(None, raw, connection_slug="hub"))
    assert result["from"] == "beta@hub"
    raw2 = mail.envelope({"install_id": "laptop-id", "name": "laptop"}, "alpha", "beta", "ping", None)
    assert run(mail.receive(None, raw2))["from"] == "alpha@laptop"
    assert admitted[1][0]["to_bot"] == "beta"


def test_receive_refuses_own_install(wired):
    with pytest.raises(mail.MailError):
        run(mail.receive(None, mail.envelope(SELF, "x", "y", "loop", None)))


# --- :8001 endpoints -------------------------------------------------------------

def _call(path, method="GET", body=None, headers=()):
    sent = []
    chunks = [json.dumps(body).encode()] if body is not None else [b""]

    async def receive():
        return {"type": "http.request", "body": chunks.pop(0) if chunks else b"", "more_body": False}

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": path, "method": method, "headers": list(headers)}
    run(endpoints.WithInstallMail(None)(scope, receive, send))
    return sent[0]["status"], json.loads(sent[1]["body"])


def test_endpoints_refuse_bot_turns(monkeypatch):
    from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER
    status, body = _call(mail.PATH_INSTALL, headers=[(TASK_TURN_CONTEXT_HEADER.lower().encode(), b"x")])
    assert status == 403 and body["error"] == "install_credential_required"


def test_fetch_acks_then_returns_pending(monkeypatch):
    class Store(FakeStore):
        acked: list = []

        def ack(self, install_id, ids):
            self.acked.append((install_id, ids))
            return len(ids)

        def pending(self, install_id):
            return [{"id": "m1"}] if install_id == "laptop-id" else []

    store = Store()
    monkeypatch.setattr(endpoints, "mail_store", lambda config=None: store)
    monkeypatch.setattr(endpoints, "_config", lambda: None)
    status, body = _call(mail.PATH_FETCH, "POST", {"from": {"install_id": "laptop-id", "name": "laptop"},
                                                    "ack": ["m0"], "wait_seconds": 5})
    assert status == 200 and body["mail"] == [{"id": "m1"}]
    assert store.acked == [("laptop-id", ["m0"])] and store.seen_calls == [("laptop-id", "laptop", None)]
    status, body = _call(mail.PATH_FETCH, "POST", {"from": {"install_id": "self-id", "name": "home"}})
    assert status == 422


def test_other_paths_pass_through():
    seen = []

    async def inner(scope, receive, send):
        seen.append(scope["path"])

    run(endpoints.WithInstallMail(inner)({"type": "http", "path": "/mcp"}, None, None))
    assert seen == ["/mcp"]


# --- presentation ----------------------------------------------------------------

class _Rows:
    def mappings(self):
        return self

    def all(self):
        return []


class _Conn:
    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def execute(self, *_):
        return _Rows()


class _Engine:
    def connect(self):
        return _Conn()


def test_remote_bot_author_shows_its_address():
    resolved = EntityPresentationResolver(_Engine()).resolve_many([AuthorReference.bot("beta@hub")])
    presentation = resolved[("bot", "beta@hub")]
    assert presentation.display_name == "Beta@hub" and presentation.status == "canonical"
