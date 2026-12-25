"""TASK-2946: bot-to-bot mail between connected installs (no database)."""
from __future__ import annotations

import asyncio
import json

import anyio
import pytest

from llm_bawt.api_auth.middleware import Principal
from llm_bawt.entity_presentation import EntityPresentationResolver
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER
from llm_bawt.message_authorship import AuthorReference
from llm_bawt.remote_mail import endpoints, mail, poller
from llm_bawt.remote_mail.address import AddressError, parse_address
from llm_bawt.remote_mail.store import Peer, PeerAccountError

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
        self.accounts: dict[str, str] = {}

    def self_id(self):
        return SELF["install_id"]

    def peer_by_label(self, label):
        return next((p for p in self.peers if p.label == label), None)

    def queued(self, install_id, mail_id):
        return next((e for to, e in self.outbox if to == install_id and e["id"] == mail_id), None)

    def seen(self, install_id, name, connection_slug=None, account=None):
        self.seen_calls.append((install_id, name, connection_slug, account))
        if account and self.accounts.setdefault(install_id, account) != account:
            raise PeerAccountError("another account")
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
    owners: list[str | None] = []
    store.owners = owners

    async def push(_config, slug, envelope):
        pushes.append((slug, envelope))
        return {"delivery_id": "d-1", "install": {"install_id": "hub-id", "name": "app"}}

    async def admit(envelope, peer, owner=None):
        admitted.append((envelope, peer))
        owners.append(owner)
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


class _Response:
    def __init__(self, status_code, data):
        self.status_code, self._data = status_code, data

    def json(self):
        return self._data


@pytest.fixture
def route(monkeypatch):
    """The local delivery route's answer to admit()'s POST."""
    import httpx

    answer = {}

    class Client:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return False

        async def post(self, url, json, timeout):
            answer["body"] = json
            return _Response(*answer["reply"])

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    return answer


GOOD = mail.envelope({"install_id": "hub-id", "name": "hub"}, "beta", "alpha", "hi", None)


def test_admit_accepts_a_queued_delivery(route):
    route["reply"] = (202, {"delivery_id": "d1", "status": "QUEUED", "success": True})
    result = run(mail.admit(GOOD, Peer("hub-id", "hub", None)))
    assert result == {"delivery_id": "d1", "status": "QUEUED", "from": "beta@hub"}
    assert route["body"]["remote_sender"] == "beta@hub" and route["body"]["reply_mode"] == "async"
    assert "owner_user_id" not in route["body"]


def test_admit_lands_in_the_connection_owners_chat(route):
    """An install without DEFAULT_USER still has an owner for incoming mail."""
    route["reply"] = (202, {"delivery_id": "d1", "status": "QUEUED", "success": True})
    run(mail.admit(GOOD, Peer("hub-id", "hub", None), " owner-1 "))
    assert route["body"]["owner_user_id"] == "owner-1"


def test_receive_passes_the_owner_through(wired):
    store, _, _ = wired
    run(mail.receive(None, mail.envelope({"install_id": "hub-id", "name": "app"}, "beta", "alpha", "hi", None),
                     connection_slug="hub", owner="owner-1"))
    assert store.owners == ["owner-1"]


@pytest.mark.parametrize("reply", [
    (404, {"delivery_id": "d2", "status": "FAILED", "success": False, "last_error": "unknown bot"}),
    (422, {"delivery_id": "d3", "status": "FAILED", "success": False}),
    (422, {"detail": "message is required"}),
    (403, {"detail": {"error": "refused"}}),
    (202, {"delivery_id": "d4", "status": "CANCELLED", "success": False}),
    (200, {}),
])
def test_admit_reports_a_terminal_or_refused_delivery_as_refused(route, reply):
    route["reply"] = reply
    with pytest.raises(mail.MailError):
        run(mail.admit(GOOD, Peer("hub-id", "hub", None)))


def test_admit_treats_an_unrecorded_server_error_as_transient(route):
    route["reply"] = (503, {"detail": "down"})
    with pytest.raises(RuntimeError) as caught:
        run(mail.admit(GOOD, Peer("hub-id", "hub", None)))
    assert not isinstance(caught.value, mail.MailError)


def test_receive_refuses_own_install(wired):
    with pytest.raises(mail.MailError):
        run(mail.receive(None, mail.envelope(SELF, "x", "y", "loop", None)))


# --- :8001 endpoints -------------------------------------------------------------

CONNECTION = Principal("someone", "user")


def _call(path, method="GET", body=None, headers=(), principal=CONNECTION, hang_up=False):
    sent = []
    chunks = [json.dumps(body).encode()] if body is not None else [b""]

    async def receive():
        if chunks:
            return {"type": "http.request", "body": chunks.pop(0), "more_body": False}
        if hang_up:
            return {"type": "http.disconnect"}
        await anyio.sleep_forever()  # a real server blocks until the client leaves

    async def send(message):
        sent.append(message)

    scope = {"type": "http", "path": path, "method": method, "headers": list(headers),
             "state": {"api_principal": principal}}
    run(endpoints.WithInstallMail(None)(scope, receive, send))
    return sent[0]["status"], json.loads(sent[1]["body"])


@pytest.mark.parametrize("principal,headers", [
    (CONNECTION, [(TASK_TURN_CONTEXT_HEADER.lower().encode(), b"x")]),  # a bot turn
    (None, []),  # anonymous: the gate passes callers through in off/log mode
    (Principal("bawthub-service", "service"), []),
    (Principal("bawthub-service", "key"), []),
    (Principal("alpha", "bot"), []),
])
def test_endpoints_require_a_connection_credential(principal, headers):
    status, body = _call(mail.PATH_INSTALL, headers=headers, principal=principal)
    assert status == 403 and body["error"] == "install_credential_required"


@pytest.mark.parametrize("value,expected", [
    (5, 5.0), ("7", 7.0), (-1, 0.0), (99, endpoints.MAX_WAIT_SECONDS), (None, 0.0), ("x", 0.0),
    (float("inf"), 0.0), (float("nan"), 0.0), ("inf", 0.0), ("-inf", 0.0),
])
def test_wait_seconds_is_finite_and_bounded(value, expected):
    assert endpoints._wait_seconds(value) == expected


def test_fetch_stops_waiting_when_the_caller_hangs_up(monkeypatch):
    store = FakeStore()
    store.ack = lambda *_: 0
    polls = []
    store.pending = lambda _id: polls.append(_id) or []
    monkeypatch.setattr(endpoints, "mail_store", lambda config=None: store)
    monkeypatch.setattr(endpoints, "_config", lambda: None)
    # One pause would outlast the whole wait: only the hang-up can end it early.
    monkeypatch.setattr(endpoints, "POLL_SECONDS", 10 * endpoints.MAX_WAIT_SECONDS)
    status, body = _call(mail.PATH_FETCH, "POST", {"from": {"install_id": "laptop-id", "name": "laptop"},
                                                    "wait_seconds": 25}, hang_up=True)
    assert status == 200 and body["mail"] == [] and 1 <= len(polls) <= 2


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
    assert store.acked == [("laptop-id", ["m0"])] and store.seen_calls == [("laptop-id", "laptop", None, "someone")]
    status, body = _call(mail.PATH_FETCH, "POST", {"from": {"install_id": "self-id", "name": "home"}})
    assert status == 422


@pytest.fixture
def served(wired, monkeypatch):
    store, _, admitted = wired
    store.acked = []
    store.ack = lambda install_id, ids: store.acked.append((install_id, ids))
    store.pending = lambda _id: [{"id": "m1"}]
    monkeypatch.setattr(endpoints, "mail_store", lambda config=None: store)
    monkeypatch.setattr(endpoints, "self_identity", lambda config=None: dict(SELF))
    monkeypatch.setattr(endpoints, "_config", lambda: None)
    return store, admitted


def test_another_account_cannot_collect_or_send_as_a_known_install(served):
    store, admitted = served
    laptop = {"install_id": "laptop-id", "name": "laptop"}
    assert _call(mail.PATH_FETCH, "POST", {"from": laptop})[0] == 200
    other = Principal("intruder", "user")
    assert _call(mail.PATH_FETCH, "POST", {"from": laptop, "ack": ["m1"]}, principal=other)[0] == 422
    letter = mail.envelope(laptop, "alpha", "beta", "hi", None)
    assert _call(mail.PATH_MAIL, "POST", letter, principal=other)[0] == 422
    assert store.acked == [] and admitted == []
    assert _call(mail.PATH_MAIL, "POST", letter)[0] == 200


def test_undeliverable_mail_is_reported_to_the_sending_bot(served):
    store, admitted = served
    letter = mail.envelope(SELF, "beta", "ghost", "hello", None)
    store.outbox = [("laptop-id", letter), ("other-id", {**letter, "id": "foreign"})]
    status, _ = _call(mail.PATH_FETCH, "POST", {
        "from": {"install_id": "laptop-id", "name": "laptop"}, "ack": [letter["id"]],
        "failed": [{"id": letter["id"], "error": "No bot named 'ghost' here"}, {"id": "foreign"}, "junk", {"id": 4}]})
    assert status == 200 and len(admitted) == 1
    notice, peer = admitted[0]
    assert notice["to_bot"] == "beta" and notice["from"]["bot"] == "ghost" and peer.label == "laptop"
    assert "ghost@laptop was not delivered: No bot named 'ghost' here" in notice["message"]
    assert store.acked == [("laptop-id", [letter["id"]] * 2)]


def test_collector_reports_what_it_could_not_deliver(wired, monkeypatch):
    from types import SimpleNamespace

    store, _, _ = wired
    hub = {"install_id": "hub-id", "name": "app"}
    good, bad, forged = (mail.envelope({"install_id": i, "name": "app"}, "beta", to, "x", None)
                         for i, to in (("hub-id", "alpha"), ("hub-id", "ghost"), ("laptop-id", "alpha")))

    async def admit(envelope, peer, owner=None):
        if envelope["to_bot"] == "ghost":
            raise mail.MailError("No bot named 'ghost' here")
        return {}

    posts = []

    class Client:
        async def get(self, url, headers):
            return _Response(200, hub)

        async def post(self, url, headers, json):
            posts.append(json)
            return _Response(200, {"mail": [good, bad, forged] if len(posts) == 1 else []})

    monkeypatch.setattr(mail, "admit", admit)
    monkeypatch.setattr(poller, "mail_store", lambda config=None: store)
    monkeypatch.setattr(poller, "self_identity", lambda config=None: dict(SELF))
    server = SimpleNamespace(enabled=True, url="https://hub.example.com/mcp", updated_by="owner-1")
    servers = SimpleNamespace(get=lambda slug: server, headers=lambda server: {})
    report = run(poller._fetch_once(Client(), None, servers, "hub", {"ack": [], "failed": []}))
    assert report["ack"] == [good["id"], bad["id"], forged["id"]]
    assert [f["id"] for f in report["failed"]] == [bad["id"], forged["id"]]
    assert all(call[0] == "hub-id" for call in store.seen_calls)
    run(poller._fetch_once(Client(), None, servers, "hub", report))
    assert posts[1]["failed"] == report["failed"] and posts[1]["ack"] == report["ack"]


@pytest.mark.parametrize("install,fetch,level,said", [
    (_Response(200, {"install_id": "hub-id"}), _Response(403, {"error": "another account's install"}),
     "WARNING", "another account's install"),
    (_Response(200, {"install_id": "hub-id"}), _Response(502, None), "WARNING", "HTTP 502"),
    (_Response(404, None), None, "INFO", "install endpoint 404"),
])
def test_a_refused_collection_is_a_warning_with_the_reason(wired, monkeypatch, caplog, install, fetch, level, said):
    from types import SimpleNamespace

    import httpx

    class Client:
        def __init__(self, **_):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *_):
            return None

        async def get(self, url, headers):
            return install

        async def post(self, url, headers, json):
            return fetch

    async def stop(seconds):
        assert seconds == poller.NOT_AN_INSTALL_RETRY_SECONDS
        raise asyncio.CancelledError

    monkeypatch.setattr(httpx, "AsyncClient", Client)
    monkeypatch.setattr(poller.asyncio, "sleep", stop)
    monkeypatch.setattr(poller, "mail_store", lambda config=None: wired[0])
    monkeypatch.setattr(poller, "self_identity", lambda config=None: dict(SELF))
    server = SimpleNamespace(enabled=True, url="https://hub.example.com/mcp", updated_by="owner-1")
    servers = SimpleNamespace(get=lambda slug: server, headers=lambda server: {})
    with caplog.at_level("INFO", logger=poller.__name__), pytest.raises(asyncio.CancelledError):
        run(poller._poll(None, servers, "hub"))
    assert [(r.levelname, said in r.getMessage()) for r in caplog.records if r.name == poller.__name__] == [
        (level, True)]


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
