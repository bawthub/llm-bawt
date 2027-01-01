"""TASK-4948: a helper PC pairs with a code, then its Docker is a local socket here."""
import json
import socket
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import pytest
from sqlalchemy import create_engine
from websockets.exceptions import ConnectionClosed, InvalidStatus
from websockets.sync.client import connect

from llm_bawt.ops import helper_link, helper_pcs, test_host
from llm_bawt.ops.service import OpsDispatchError
from tests.ops_tables import create_ops_tables


@pytest.fixture
def engine(tmp_path):
    return create_ops_tables(create_engine(f"sqlite:///{tmp_path}/ops.db", connect_args={"check_same_thread": False}))


@pytest.fixture
def socket_root():
    # Pytest's per-test and xdist directories can exceed the AF_UNIX path limit.
    with TemporaryDirectory(prefix="hl-", dir="/tmp") as root:
        yield Path(root)


@pytest.fixture
def link(engine, socket_root):
    link = helper_link.HelperLink(lambda: engine, ("127.0.0.1", 0), root=socket_root)
    link.start()
    yield link
    link.close()


@pytest.fixture
def dial(link):
    opened = []

    def dial(path, key=None, source=None):
        ws = connect(f"ws://127.0.0.1:{link.port}{helper_link.PREFIX}/{path}", compression=None,
                     additional_headers={
                         **({"Authorization": f"Bearer {key}"} if key else {}),
                         **({"X-Forwarded-For": source} if source else {})})
        opened.append(ws)
        return ws
    yield dial
    for ws in opened:
        ws.close()


def _recv(ws):
    return json.loads(ws.recv(timeout=5))


def _code(dial, name="Studio PC", source=None):
    ws = dial("pair", source=source)
    ws.send(json.dumps({"name": name, "system": "Ubuntu", "memory_mb": 16384}))
    return ws, _recv(ws)["code"]


def _until(check):
    end = time.monotonic() + 30
    while not check():
        # timing-ok: deadlock bound; it waits for the state, not for a time.
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.fixture
def paired(link, dial):
    """A PC's key, got the way a PC gets it."""
    ws, code = _code(dial)
    got = {}

    def helper():
        got["key"] = _recv(ws)["key"]
        ws.send('{"saved": true}')
    thread = threading.Thread(target=helper)
    thread.start()
    got["row"] = link.confirm(code, {"name": "Studio PC"}, actor="sam")
    thread.join()
    return got


@pytest.fixture
def socket_path(link, dial, paired, socket_root):
    """The linked PC's socket here, and its link."""
    ws = dial("link", paired["key"])
    assert _recv(ws) == {"linked": True}
    return socket_root / test_host.HELPERS_DIR / "studio-pc" / "docker.sock", ws


def _connect(path):
    client = socket.socket(socket.AF_UNIX)
    client.settimeout(5)
    client.connect(str(path))
    return client


def test_a_code_adds_the_pc_that_shows_it_once(link, engine, dial, paired):
    row = helper_pcs.list_helpers(engine)[0]
    assert (row["name"], row["enabled"]) == ("Studio PC", False)
    assert paired["key"] not in json.dumps(row) and "key_sha256" not in row
    assert helper_pcs.slug_for_key(engine, helper_link.key_hash(paired["key"])) == "studio-pc"
    assert not link._pairings


def test_a_taken_name_can_be_corrected_with_the_same_code(link, dial, paired):
    ws, code = _code(dial)
    assert link.find(code) == {"name": "Studio PC", "system": "Ubuntu", "memory_mb": 16384, "knows_idle": False}
    with pytest.raises(OpsDispatchError, match="already has that name"):
        link.confirm(code, {"name": "Studio PC"})
    assert link.find(code)["name"] == "Studio PC"


def test_a_pc_that_left_is_not_added(link, engine, dial):
    ws, code = _code(dial)
    ws.close()
    _until(lambda: not link._pairings)
    with pytest.raises(OpsDispatchError, match="doesn’t match"):
        link.confirm(code, {"name": "Studio PC"})
    ws, code = _code(dial)
    threading.Thread(target=lambda: (_recv(ws), ws.send('{"saved": false}'))).start()
    with pytest.raises(OpsDispatchError, match="stopped answering"):
        link.confirm(code, {"name": "Studio PC"})
    assert helper_pcs.list_helpers(engine) == []


def test_guessing_codes_is_limited(link, dial):
    _, code = _code(dial)
    for _ in range(helper_link.MAX_WRONG_CODES):
        with pytest.raises(OpsDispatchError, match="doesn’t match"):
            link.find("nope")
    with pytest.raises(OpsDispatchError, match="Too many"):
        link.find(code)


def _flood(link, dial, source, numbers, says_hello=True):
    for n in numbers:
        ws = _code(dial, source=source.format(n=n))[0] if says_hello else dial("pair", source=source.format(n=n))
        _until(lambda: any(p.ws.remote_address == ws.local_address for p in list(link._pairings.values())))
        assert len(link._pairings) <= helper_link.MAX_PAIRINGS


@pytest.mark.parametrize("says_hello", [True, False])
@pytest.mark.parametrize("flooder,other", [
    ("2001:db8::{n:x}", "192.0.2.7"),  # One network, a new address each time.
    ("198.51.100.{n}, 203.0.113.9", "192.0.2.7"),  # Made-up addresses, no proxy.
    ("198.51.100.{n}, 203.0.113.9, 172.18.0.5", "192.0.2.7, 172.18.0.5"),  # The same behind a shared proxy.
])
def test_one_caller_cannot_take_every_pairing_place(link, dial, monkeypatch, says_hello, flooder, other):
    monkeypatch.setattr(helper_link, "MAX_PAIRINGS", 4)
    _flood(link, dial, flooder, range(1, 5), says_hello)
    _, code = _code(dial, "Den PC", source=other)
    _flood(link, dial, flooder, range(5, 13), says_hello)
    assert link.find(code)["name"] == "Den PC"


def test_a_code_an_admin_entered_keeps_its_place(link, dial, monkeypatch):
    """Even when every caller looks the same."""
    monkeypatch.setattr(helper_link, "MAX_PAIRINGS", 4)
    _, code = _code(dial, "Den PC", source="172.18.0.5")
    link.find(code)
    _flood(link, dial, "172.18.0.5", range(8))
    assert link.find(code)["name"] == "Den PC"


@pytest.mark.parametrize("path,key,status", [
    ("link", None, 401), ("link", "wrong", 401), ("stream?id=x", "wrong", 401), ("other", None, 404)])
def test_nothing_else_opens(dial, path, key, status):
    with pytest.raises(InvalidStatus) as refused:
        dial(path, key)
    assert refused.value.response.status_code == status


def test_bytes_go_both_ways_and_each_side_can_finish_first(dial, paired, socket_path):
    path, ws = socket_path
    client = _connect(path)
    stream = dial(f"stream?id={_recv(ws)['open']}", paired["key"])
    sent = b"x" * 1_000_000
    threading.Thread(target=lambda: (client.sendall(sent), client.shutdown(socket.SHUT_WR))).start()
    got = b""
    while (message := stream.recv(timeout=5)) != helper_link.EOF:
        got += message
    assert got == sent
    stream.send(b"reply")
    stream.send(helper_link.EOF)
    assert client.recv(100) == b"reply" and client.recv(100) == b""
    with pytest.raises(ConnectionClosed):
        stream.recv(timeout=5)


def test_a_stream_lost_partway_ends_the_connection_here(dial, paired, socket_path):
    path, ws = socket_path
    client = _connect(path)
    stream = dial(f"stream?id={_recv(ws)['open']}", paired["key"])
    stream.send(b"half")
    assert client.recv(100) == b"half"
    stream.close()
    assert client.recv(100) == b""


def test_a_pc_that_comes_back_keeps_its_runs_and_one_that_stays_away_does_not(
        link, dial, paired, socket_path, monkeypatch):
    monkeypatch.setattr(helper_link, "RETURN_SECONDS", 0.2)
    path, ws = socket_path
    client = _connect(path)
    stream = dial(f"stream?id={_recv(ws)['open']}", paired["key"])
    again = dial("link", paired["key"])
    assert _recv(again) == {"linked": True}
    _until(lambda: ws.close_code is not None)
    time.sleep(0.4)
    stream.send(b"still here")
    assert client.recv(100) == b"still here"
    assert _connect(path)  # The replaced link took nothing of the new one with it.
    again.close()
    _until(lambda: not path.exists())
    assert client.recv(100) == b""


def test_a_removed_pc_is_cut_off(link, engine, dial, paired, socket_path, socket_root):
    path, ws = socket_path
    watcher = helper_pcs.HelperWatch(engine, root=socket_root, link=link, connect=lambda path: None)
    watcher.look = lambda row: {}
    watcher.tick()
    assert path.exists()
    helper_pcs.delete_helper(engine, paired["row"]["id"], root=socket_root)
    watcher.tick()
    _until(lambda: not path.exists())
    with pytest.raises(InvalidStatus):
        dial("link", paired["key"])


def test_a_pc_removed_while_its_link_is_down_loses_its_streams(link, engine, dial, paired, socket_path, socket_root):
    path, ws = socket_path
    client = _connect(path)
    stream = dial(f"stream?id={_recv(ws)['open']}", paired["key"])
    ws.close()
    _until(lambda: not path.exists())
    watcher = helper_pcs.HelperWatch(engine, root=socket_root, link=link, connect=lambda path: None)
    watcher.look = lambda row: {}
    watcher.tick()
    stream.send(b"still here")
    assert client.recv(100) == b"still here"
    helper_pcs.delete_helper(engine, paired["row"]["id"], root=socket_root)
    watcher.tick()
    assert client.recv(100) == b""


def test_only_when_idle_waits_until_nobody_uses_the_pc(link, engine, paired, socket_path, socket_root, monkeypatch):
    monkeypatch.setattr(test_host, "_get", lambda api, path: None)
    watcher = helper_pcs.HelperWatch(engine, root=socket_root, link=link)
    spec, suite = {"suites": {"gate": [{"name": "a"}]}}, "gate"
    monkeypatch.setattr(test_host.test_run, "focused", lambda jobs: True)
    helper_pcs.update_helper(engine, paired["row"]["id"], {"enabled": True, "only_when_idle": True}, root=socket_root)

    def takes_work(idle):
        socket_path[1].send(json.dumps({"idle": idle}))
        _until(lambda: link.idle("studio-pc") == idle)
        watcher.tick()
        return test_host.allowed(test_host.helpers(socket_root)[0], spec, suite)
    assert [takes_work(idle) for idle in (None, 30, 900, 5)] == [False, False, True, False]
    helper_pcs.update_helper(engine, paired["row"]["id"], {"only_when_idle": False}, root=socket_root)
    assert takes_work(5)


def test_an_admin_pairs_over_the_app_route(link, dial, monkeypatch):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from llm_bawt.ops import control_client
    from llm_bawt.ops.control_http import OpsControlServer
    from llm_bawt.service.routes import ops as routes

    server = OpsControlServer(lambda: None, ("127.0.0.1", 0), token_source=lambda: "t", link=link)
    real = control_client.OpsControlClient
    monkeypatch.setattr(control_client, "OpsControlClient", lambda url: real(
        f"http://127.0.0.1:{server.address[1]}", token_source=lambda: "t"))
    app = FastAPI()
    app.include_router(routes.router)
    app.dependency_overrides[routes.require_service_token] = lambda: None
    client, url = TestClient(app), "/v1/ops/helper-pcs/pairing"
    server.start()
    try:
        ws, code = _code(dial)
        assert client.post(url, json={"code": code}).json()["name"] == "Studio PC"
        wrong = client.post(url, json={"code": f"{(int(code) + 1) % 10 ** 6:06d}"})
        assert (wrong.status_code, wrong.json()["detail"]) == (400, "That code doesn’t match.")
        helper = threading.Thread(target=lambda: (_recv(ws), ws.send('{"saved": true}')))
        helper.start()
        row = client.post(url, json={"code": code, "settings": {
            "name": "Den PC", "suites": ["focused", "full"], "memory_limit_mb": 8192, "only_when_idle": True}}).json()
        helper.join()
        assert (row["name"], row["enabled"], row["memory_limit_mb"], row["only_when_idle"]) == ("Den PC", False, 8192, True)
    finally:
        server.close()
    assert client.post(url, json={"code": code}).status_code == 503
