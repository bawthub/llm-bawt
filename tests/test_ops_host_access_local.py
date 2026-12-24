"""TASK-2895: the installer registers its own host as a verified destination."""
import base64

import pytest
from sqlalchemy import create_engine
from sqlalchemy.pool import StaticPool

from llm_bawt.ops import host_access as ha
from llm_bawt.ops import host_access_local as hl
from tests.ops_tables import create_ops_tables

HOSTKEY = "ssh-ed25519 " + base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + b"h" * 32).decode()
HOSTKEY2 = "ssh-ed25519 " + base64.b64encode(b"\x00\x00\x00\x0bssh-ed25519\x00\x00\x00\x20" + b"k" * 32).decode()
LOCAL = {"label": "This computer", "host": "host.docker.internal", "port": 22, "login_user": "owner",
         "host_keys": [HOSTKEY]}


@pytest.fixture
def engine():
    return create_ops_tables(create_engine("sqlite://", connect_args={"check_same_thread": False}, poolclass=StaticPool))


def test_register_pins_keys_and_returns_trust_files(engine):
    out = hl.register(engine, LOCAL)
    row = ha.list_hosts(engine)[0]
    assert row["known_host_keys"] == [HOSTKEY] and row["status"] == "trusted"
    assert out["alias"] == f"bawthub-host-{out['host_id']}"
    assert "User owner" in out["conf"] and "StrictHostKeyChecking yes" in out["conf"]
    assert out["known_hosts"] == f"host.docker.internal {HOSTKEY}\n"


def test_register_is_idempotent_and_follows_changes(engine):
    first = hl.register(engine, LOCAL)
    hl.record_check(engine, first["host_id"], ok=True)
    again = hl.register(engine, LOCAL)
    assert again["host_id"] == first["host_id"] and len(ha.list_hosts(engine)) == 1
    assert ha.list_hosts(engine)[0]["status"] == "verified"  # unchanged rerun keeps the check
    hl.register(engine, {**LOCAL, "host_keys": [HOSTKEY2], "login_user": "other"})
    row = ha.list_hosts(engine)[0]
    assert row["known_host_keys"] == [HOSTKEY2] and row["login_user"] == "other" and row["status"] == "trusted"


def test_register_refuses_bad_keys(engine):
    with pytest.raises(ha.HostAccessError):
        hl.register(engine, {**LOCAL, "host_keys": []})
    with pytest.raises(ha.HostAccessError):
        hl.register(engine, {**LOCAL, "host_keys": ["not a key"]})


def test_checks_show_in_bot_inventory(engine):
    host_id = hl.register(engine, LOCAL)["host_id"]
    hl.record_check(engine, host_id, ok=True)
    entry = ha.read_host_inventory(engine)[0][0]
    assert entry.login_status == "verified" and entry.managed_config == "recorded_installed_runtime_unknown"
    hl.record_check(engine, host_id, ok=False, reason="connection_refused")
    assert ha.read_host_inventory(engine)[0][0].login_status == "known_failed"
