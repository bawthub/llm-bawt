"""TASK-5096: the backup key, its recovery file, and who may fetch them.

``deploy/backup.sh`` reads and writes the same files, so the formats are checked
as exact bytes.
"""

from __future__ import annotations

import base64
import hashlib
import logging
import os
import re
import stat
from datetime import UTC, datetime
from types import SimpleNamespace

import pytest
from cryptography.fernet import Fernet
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt import bot_admin_access
from llm_bawt.api_auth.middleware import WEB_SERVER, Principal
from llm_bawt.bawthub_auth import TOKEN_ENV, TOKEN_FILE_ENV
from llm_bawt.providers import backup_key, crypto
from llm_bawt.service.routes import all_routers
from llm_bawt.service.routes import backup_key as route
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER

TOKEN = "fixture-service-token-0123456789"
AUTH = {"Authorization": f"Bearer {TOKEN}"}
URL = "/v1/internal/backup-key"
ROOT = Fernet.generate_key().decode()
CALLS = [("GET", "", None), ("POST", "/file", {"installation": "home"}), ("POST", "/confirm", {"digest": "0" * 64})]


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.setenv("LLM_BAWT_SECRET_KEY", ROOT)
    monkeypatch.setattr(crypto, "_key_file", lambda: tmp_path / "secret.key")
    return tmp_path


@pytest.fixture
def install():
    return SimpleNamespace(bots=[], principal=None)


@pytest.fixture
def client(folder, install, monkeypatch):
    monkeypatch.setenv(TOKEN_ENV, TOKEN)
    monkeypatch.delenv(TOKEN_FILE_ENV, raising=False)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=None))
    monkeypatch.setattr(route, "get_bot_profile_store", lambda _config: SimpleNamespace(list_all=lambda: install.bots))
    app = FastAPI()

    @app.middleware("http")
    async def principal(request, call_next):
        if install.principal:
            request.state.api_principal = install.principal
        return await call_next(request)

    app.include_router(route.router)
    return TestClient(app)


def make(client) -> dict:
    reply = client.post(f"{URL}/file", headers=AUTH, json={"installation": "home"})
    assert reply.status_code == 200
    return reply.json()


# --- files -------------------------------------------------------------------

def test_the_files_are_what_the_terminal_reads(folder):
    made = backup_key.recovery_file("home")
    saved = (folder / "backup.key").read_bytes()
    assert re.fullmatch(rb"[A-Za-z0-9_-]{43}=\n", saved)
    assert len(base64.urlsafe_b64decode(saved)) == 32
    assert made.text == (f"BawtHub recovery v1\nInstallation: home\nCreated: {datetime.now(UTC):%Y-%m-%d}\n"
                         f"{ROOT}\n{saved.decode()}")
    assert saved.decode().strip() != ROOT

    backup_key.confirm(made.digest)
    marker = folder / "backup-key-saved"
    assert marker.read_bytes() == hashlib.sha256(f"{ROOT}\n".encode() + saved).hexdigest().encode() + b"\n"
    for name in ("backup.key", "backup-key-saved"):
        assert stat.S_IMODE((folder / name).stat().st_mode) == 0o600
    assert sorted(p.name for p in folder.iterdir()) == ["backup-key-saved", "backup.key"]


@pytest.mark.parametrize("ending", ["", "\n"])
def test_a_key_the_terminal_made_is_used_as_it_is(folder, ending):
    key = Fernet.generate_key().decode()
    (folder / "backup.key").write_text(key + ending)
    assert backup_key.recovery_file("home").text.endswith(f"\n{ROOT}\n{key}\n")
    assert (folder / "backup.key").read_text() == key + ending


def test_the_terminal_winning_the_race_keeps_its_key(folder, monkeypatch):
    key = Fernet.generate_key().decode()
    create = crypto._create_if_absent

    def beaten(path, value):
        path.write_text(key)
        return create(path, value)

    monkeypatch.setattr(crypto, "_create_if_absent", beaten)
    assert backup_key.recovery_file("home").text.endswith(f"\n{key}\n")


@pytest.mark.parametrize("contents", [b"", b"short\n", Fernet.generate_key() + b"\n\n", b"\xff" * 44],
                         ids=["empty", "short", "two newlines", "not text"])
def test_a_damaged_key_is_an_error_and_never_replaced(folder, contents):
    (folder / "backup.key").write_bytes(contents)
    for use in (lambda: backup_key.recovery_file("home"), backup_key.confirmed_at):
        with pytest.raises(backup_key.BackupKeyUnavailable):
            use()
    assert (folder / "backup.key").read_bytes() == contents


def test_a_marker_the_terminal_wrote_counts_with_its_own_time(folder):
    digest = backup_key.recovery_file("home").digest
    assert backup_key.confirmed_at() is None
    marker = folder / "backup-key-saved"
    marker.write_text(f"{digest}\n")
    os.utime(marker, (1_800_000_000, 1_800_000_000))
    assert backup_key.confirmed_at() == datetime.fromtimestamp(1_800_000_000, UTC)
    for other in (digest, f"{digest}\n\n", "0" * 64 + "\n"):
        marker.write_text(other)
        assert backup_key.confirmed_at() is None


@pytest.mark.parametrize("which", ["root", "backup"])
def test_either_key_changing_asks_again(folder, monkeypatch, which):
    digest = backup_key.recovery_file("home").digest
    backup_key.confirm(digest)
    if which == "root":
        monkeypatch.setenv("LLM_BAWT_SECRET_KEY", Fernet.generate_key().decode())
    else:
        (folder / "backup.key").write_bytes(Fernet.generate_key())
    assert backup_key.confirmed_at() is None
    with pytest.raises(backup_key.BackupKeyChanged):
        backup_key.confirm(digest)


# --- routes ------------------------------------------------------------------

def test_download_then_confirm(client, install):
    assert client.get(URL, headers=AUTH).json() == {"available": True, "confirmed_at": None, "required": True}
    made = make(client)
    assert client.get(URL, headers=AUTH).json()["confirmed_at"] is None  # downloading alone isn't saving
    done = client.post(f"{URL}/confirm", headers=AUTH, json={"digest": made["digest"]})
    assert done.status_code == 200
    assert client.get(URL, headers=AUTH).json() == {
        "available": True, "confirmed_at": done.json()["confirmed_at"], "required": False}
    assert make(client)["digest"] == made["digest"]  # downloading again changes nothing
    assert client.get(URL, headers=AUTH).json()["confirmed_at"]


def test_an_install_with_a_bot_is_never_held_up(client, install):
    install.bots = [object()]
    assert client.get(URL, headers=AUTH).json() == {"available": True, "confirmed_at": None, "required": False}


def test_refusals_say_what_is_wrong(client, folder):
    stale = client.post(f"{URL}/confirm", headers=AUTH, json={"digest": "0" * 64})
    assert (stale.status_code, stale.json()["detail"]) == (409, "backup_key_changed")
    for name in ("two\nlines", "", " padded", "x" * 101, "café"):
        assert client.post(f"{URL}/file", headers=AUTH, json={"installation": name}).status_code == 422
    assert list(folder.iterdir()) == []
    (folder / "backup.key").write_text("damaged")
    broken = client.post(f"{URL}/file", headers=AUTH, json={"installation": "home"})
    assert (broken.status_code, broken.json()["detail"]) == (503, "backup_key_unavailable")
    assert client.get(URL, headers=AUTH).json() == {"available": False, "confirmed_at": None, "required": True}


@pytest.mark.parametrize("method,path,body", CALLS)
@pytest.mark.parametrize("headers,principal,status", [
    ({}, None, 401),
    ({"Authorization": "Bearer wrong"}, None, 401),
    ({}, WEB_SERVER, 401),
    # A bot, even one that somehow has the service bearer.
    ({TASK_TURN_CONTEXT_HEADER: "turn"}, None, 403),
    ({**AUTH, TASK_TURN_CONTEXT_HEADER: "turn"}, None, 403),
    (AUTH, Principal("bot:helper", "bot"), 403),
    (AUTH, Principal("agent-bridge", "key"), 403),
    (AUTH, Principal("agent-bridge", "bridge"), 403),
    (AUTH, Principal("bawthub", "service"), 403),
])
def test_only_bawthubs_server_gets_in(client, install, folder, method, path, body, headers, principal, status):
    install.principal = principal
    reply = client.request(method, URL + path, headers=headers, json=body)
    assert reply.status_code == status
    assert reply.headers["cache-control"] == "no-store"
    assert ROOT not in reply.text
    assert list(folder.iterdir()) == []


def test_the_web_servers_own_key_is_let_in(client, install):
    install.principal = WEB_SERVER
    assert client.get(URL, headers=AUTH).status_code == 200


def test_the_bot_admin_switch_never_covers_these_routes():
    assert route.router in all_routers
    for method, path, _ in CALLS:
        assert bot_admin_access.ask_first(method, URL + path) is None


def test_nothing_logs_a_key(client, folder, caplog):
    caplog.set_level(logging.DEBUG)
    digest = make(client)["digest"]
    client.post(f"{URL}/confirm", headers=AUTH, json={"digest": digest})
    (folder / "backup.key").write_text("damaged-secret")
    client.post(f"{URL}/file", headers=AUTH, json={"installation": "home"})
    for secret in (ROOT, "damaged-secret", digest):
        assert secret not in caplog.text
