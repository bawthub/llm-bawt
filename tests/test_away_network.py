"""Remote access status, read from the container itself (TASK-4777)."""
from __future__ import annotations

import json
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from llm_bawt.bawthub_auth import TokenCheck
from llm_bawt.ops import OpsDispatchError, OpsService, away_network
from llm_bawt.ops.control_client import OpsControlClient
from llm_bawt.ops.control_http import OpsControlServer
from llm_bawt.ops.executor import DockerExecutor
from llm_bawt.service import bot_admin_access
from llm_bawt.service.routes import away_network as route
from llm_bawt.service.routes import service_auth
from llm_bawt.task_turn_context import TASK_TURN_CONTEXT_HEADER
from tests.support.stores import ops_store

LINUX = {"Name": "home-ubuntu", "OperatingSystem": "Ubuntu 26.04 LTS", "KernelVersion": "7.0.0-48-generic"}
ROUTE = "192.168.1.20/32"
LINK = "https://login.tailscale.com/a/abc123"


class Container:
    status = "running"

    def __init__(self, status=None, prefs=None, labels=None):
        self.answers = {"status": status, "debug": prefs}
        self.labels = labels or {}
        self.id = "a" * 64

    def exec_run(self, argv, **_kwargs):
        assert argv[:3] == ["timeout", "5", "tailscale"]
        answer = self.answers[argv[3]]
        return SimpleNamespace(exit_code=0, output=b"not json" if answer is None else json.dumps(answer).encode())


def docker(container=None, info=LINUX, project="home"):
    own = Container(labels={"com.docker.compose.project": project, "com.docker.compose.service": "ops-reconciler"})

    def listed(*, all, filters):
        assert all and filters == {"label": f"com.bawthub.away-network={project}"}
        return [container] if container else []

    return SimpleNamespace(info=lambda: info, containers=SimpleNamespace(list=listed, get=lambda _name: own))


def signed_in(allowed, shared=(ROUTE,)):
    return Container({"BackendState": "Running", "AuthURL": "", "Self": {
        "HostName": "bawthub", "AllowedIPs": ["100.64.0.1/32", *allowed], "KeyExpiry": "2027-06-27T00:00:00Z"}},
        {"AdvertiseRoutes": list(shared)})


def test_nothing_started():
    view = away_network.read(docker(), "home")
    assert (view["system"], view["computer"], view["state"]) == ("linux", "home-ubuntu", "absent")


@pytest.mark.parametrize("system, info", [
    ("mac", {"Name": "docker-desktop", "OperatingSystem": "Docker Desktop", "KernelVersion": "6.10.14-linuxkit"}),
    ("windows", {"Name": "OFFICE-PC", "OperatingSystem": "Ubuntu 24.04", "KernelVersion": "6.6.87.2-microsoft-standard-WSL2"}),
])
def test_a_mac_or_windows_computer_is_told_apart(system, info):
    assert away_network.read(docker(info=info), "home")["system"] == system


def test_waiting_for_sign_in_carries_the_link():
    waiting = Container({"BackendState": "NeedsLogin", "AuthURL": LINK, "Self": {"HostName": "f00d", "AllowedIPs": None}},
                        {"AdvertiseRoutes": [ROUTE]})
    view = away_network.read(docker(waiting), "home")
    assert (view["state"], view["sign_in_url"], view["device"], view["approved"]) == ("sign_in", LINK, None, [])


def test_a_restart_before_sign_in_leaves_no_link():
    lost = Container({"BackendState": "NeedsLogin", "AuthURL": "", "Self": {}}, {"AdvertiseRoutes": None})
    view = away_network.read(docker(lost), "home")
    assert (view["state"], view["sign_in_url"], view["shared"]) == ("sign_in", None, [])


def test_only_the_approved_address_counts():
    assert away_network.read(docker(signed_in([])), "home")["approved"] == []
    view = away_network.read(docker(signed_in([ROUTE])), "home")
    assert (view["state"], view["shared"], view["approved"]) == ("running", [ROUTE], [ROUTE])
    # A new address was shared; the old approval doesn't cover it.
    changed = away_network.read(docker(signed_in([ROUTE], ["192.168.1.34/32"])), "home")
    assert changed["approved"] == []


def test_a_stopped_or_unreadable_container_is_never_reported_as_working():
    stopped = signed_in([ROUTE])
    stopped.status = "exited"
    assert away_network.read(docker(stopped), "home")["state"] == "stopped"
    assert away_network.read(docker(Container()), "home")["state"] == "starting"


def test_the_app_reads_it_through_the_ops_service(monkeypatch):
    monkeypatch.setenv("LLM_BAWT_OPS_APP_CONTAINER", "ops-reconciler")
    executor = DockerExecutor(client_factory=lambda: docker(signed_in([ROUTE])), source_sha="", worker_image="x")
    server = OpsControlServer(lambda: OpsService(ops_store(), executor=executor), ("127.0.0.1", 0), token_source=lambda: "t")
    server.start()
    try:
        client = OpsControlClient("http://127.0.0.1:%d" % server.address[1], token_source=lambda: "t")
        app = OpsService(ops_store(), admission_only=True, preparer=client)
        assert app.away_network()["approved"] == [ROUTE]
        executor._client = SimpleNamespace(info=lambda: 1 / 0, containers=docker().containers)
        with pytest.raises(OpsDispatchError):
            app.away_network()
    finally:
        server.close()


def test_only_bawthub_may_read_it_since_it_can_carry_the_sign_in_link(monkeypatch):
    monkeypatch.setattr(service_auth, "service_token_source", lambda: SimpleNamespace(
        check=lambda header: TokenCheck.OK if header == "Bearer person" else TokenCheck.INVALID))
    monkeypatch.setattr(bot_admin_access, "is_enabled", lambda: True)
    sent = []

    async def publish(event):
        sent.append(event)
        return "1-0"

    subscriber = SimpleNamespace(publish_global_config_event=publish)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=None, _redis_subscriber=subscriber))
    ops = SimpleNamespace(away_network=lambda: {"state": "sign_in", "sign_in_url": LINK})
    monkeypatch.setattr(route, "get_ops_service", lambda _config: ops)
    app = FastAPI()
    app.include_router(route.router)
    with TestClient(app) as client:
        for headers in ({}, {TASK_TURN_CONTEXT_HEADER: "good"}):
            assert client.get("/v1/admin/away-network", headers=headers).status_code == 401
            assert client.post("/v1/admin/away-network/changed", json={"view": {}}, headers=headers).status_code == 401
        person = {"Authorization": "Bearer person"}
        reply = client.get("/v1/admin/away-network", headers=person)
        assert reply.json()["sign_in_url"] == LINK and reply.headers["cache-control"] == "no-store"

        assert client.post("/v1/admin/away-network/changed", json={"view": {"a": 1}}, headers=person).status_code == 202
        assert sent == [{"_type": "away_network_changed", "view": {"a": 1}}]
        assert client.post("/v1/admin/away-network/changed", json={"view": {"a": "x" * 9000}},
                           headers=person).status_code == 422

        def refuse():
            raise OpsDispatchError("ops_unavailable", "no ops service")

        ops.away_network = refuse
        assert client.get("/v1/admin/away-network", headers=person).status_code == 503
    assert "away-network" not in str(bot_admin_access.RULES)
