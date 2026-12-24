"""TASK-2946: remote mail install registry and outbox on private PostgreSQL."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine, text

from llm_bawt.remote_mail.store import PeerAccountError, RemoteMailStore
from tests.private_postgres import private_url

pytestmark = pytest.mark.integration


@pytest.fixture
def store(private_pg, monkeypatch):
    name = f"remote_mail_{uuid.uuid4().hex[:12]}_test"
    monkeypatch.setenv("LLM_BAWT_POSTGRES_DATABASE", name)
    admin = create_engine(private_url(private_pg, "postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        conn.exec_driver_sql(f'CREATE DATABASE "{name}"')
    engine = create_engine(private_url(private_pg, name))
    try:
        yield RemoteMailStore(engine)
    finally:
        engine.dispose()
        with admin.connect() as conn:
            conn.exec_driver_sql(f'DROP DATABASE IF EXISTS "{name}" WITH (FORCE)')
        admin.dispose()


def test_self_id_is_stable_and_never_a_peer(store):
    own = store.self_id()
    assert store.self_id() == own
    with pytest.raises(ValueError):
        store.seen(own, "loop")
    assert store.peer_by_label("loop") is None


def test_connection_slug_outranks_and_survives_name_updates(store):
    store.seen("a", "app", "hub")
    peer = store.seen("a", "renamed")  # heard from again without our slug
    assert peer.connection_slug == "hub" and peer.label == "hub"
    assert store.peer_by_label("hub").install_id == "a"
    assert store.peer_by_label("renamed") is None  # a connected peer is only known by its slug
    store.seen("b", "laptop")
    assert store.peer_by_label("laptop").install_id == "b"


def test_outbox_pending_and_ack(store):
    for n in range(3):
        store.enqueue("b", {"id": f"m{n}", "to_bot": "alpha"})
    store.enqueue("b", {"id": "m0", "to_bot": "dup"})  # same id is idempotent
    store.enqueue("c", {"id": "other", "to_bot": "x"})
    assert [m["id"] for m in store.pending("b")] == ["m0", "m1", "m2"]
    assert store.ack("b", ["m0", "other", 7]) == 1  # another install's mail is untouched
    assert [m["id"] for m in store.pending("b")] == ["m1", "m2"]
    assert [m["id"] for m in store.pending("c")] == ["other"]
    assert store.queued("b", "m1")["id"] == "m1"
    assert store.queued("c", "m1") is None and store.queued("b", "m0") is None


def test_first_account_owns_an_install_id(store):
    store.seen("a", "app", "hub")  # known only through our own connection: unowned
    store.seen("a", "app", account="alice")
    with pytest.raises(PeerAccountError):
        store.seen("a", "evil", account="bob")
    assert store.seen("a", "app", account="alice").label == "hub"
    assert store.seen("a", "app", "hub").name == "app"  # our own connection still reaches it


def test_account_column_is_added_to_an_existing_table(store):
    with store.engine.begin() as conn:
        conn.execute(text("""CREATE TABLE remote_installs (
            install_id TEXT PRIMARY KEY, name TEXT NOT NULL, is_self BOOLEAN NOT NULL DEFAULT false,
            connection_slug TEXT, last_seen TIMESTAMPTZ NOT NULL DEFAULT now(),
            created_at TIMESTAMPTZ NOT NULL DEFAULT now())"""))
        conn.execute(text("INSERT INTO remote_installs (install_id, name) VALUES ('a', 'app')"))
    store.seen("a", "app", account="alice")
    with pytest.raises(PeerAccountError):
        store.seen("a", "app", account="bob")


def test_prune_deletes_only_old_collected_mail(store):
    for name in ("old", "new", "waiting"):
        store.enqueue("b", {"id": name})
    store.ack("b", ["old", "new"])
    with store.engine.begin() as conn:
        conn.execute(text("UPDATE remote_outbox SET created_at = now() - interval '30 days'"))
        conn.execute(text("UPDATE remote_outbox SET delivered_at = now() - interval '8 days' WHERE id = 'old'"))
    assert store.prune() == 1
    with store.engine.begin() as conn:
        assert set(conn.execute(text("SELECT id FROM remote_outbox")).scalars()) == {"new", "waiting"}
