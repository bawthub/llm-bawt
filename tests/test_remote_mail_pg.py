"""TASK-2946: remote mail install registry and outbox on private PostgreSQL."""
from __future__ import annotations

import uuid

import pytest
from sqlalchemy import create_engine

from llm_bawt.remote_mail.store import RemoteMailStore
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
