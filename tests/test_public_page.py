"""TASK-4505: the page reader a bot keeps while computer access is off."""
from __future__ import annotations

import asyncio
import gzip
import socket
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from llm_bawt.integrations.web_fetch import public_page
from llm_bawt.integrations.web_fetch.client import WebFetchError
from llm_bawt.integrations.web_fetch.public_page import read_public_page
from llm_bawt.mcp_server.search_tools import web_fetch
from llm_bawt.utils import public_http

#: The home's own public address in these tests.
OWN = "8.8.4.4"

PAGE = """<!doctype html><html><head><title>Lamp &amp; Co</title><style>p{color:red}</style></head>
<body><script>var hidden = "<p>nope</p>";</script><svg><title>icon</title></svg>
<h1>Desk lamp</h1><p>Costs <b>$20</b>\n today.</p><ul><li><a href="/buy">Buy it</a><li><a href="#top">Top</a></ul>
<table><tr><td>Height</td><td>30 cm</td></tr></table>""" + "<p>More words to read.</p>" * 20

REPLIES = {
    "/page": (200, {"Content-Type": "text/html"}, PAGE.encode()),
    "/packed": (200, {"Content-Type": "text/html", "Content-Encoding": "gzip"}, gzip.compress(PAGE.encode())),
    "/bomb": (200, {"Content-Type": "text/plain", "Content-Encoding": "gzip"}, gzip.compress(b"x" * 5_000_000)),
    "/latin": (200, {"Content-Type": "text/html"}, '<meta charset="iso-8859-1"><p>café</p>'.encode("latin-1")),
    "/app": (200, {"Content-Type": "text/html"}, b"<div id=root></div><script>go()</script>"),
    "/data": (200, {"Content-Type": "application/ld+json"}, b'{"price": 20}'),
    "/file": (200, {"Content-Type": "application/pdf"}, b"%PDF"),
    "/brotli": (200, {"Content-Type": "text/html", "Content-Encoding": "br"}, b"??"),
    "/gone": (404, {}, b""),
    "/moved": (302, {"Location": "/page"}, b""),
    "/loop": (302, {"Location": "/loop"}, b""),
    "/hairpin": (302, {"Location": "http://home.example/"}, b""),
    "/trace": (200, {"Content-Type": "text/plain"}, b"h=1.1.1.1\nip=203.0.113.9\nts=1.2\n"),
    "/plain": (200, {"Content-Type": "text/plain"}, b"203.0.113.9\n"),
    "/inside": (302, {"Location": "http://router.example/page"}, b""),
}


NAMES = {"home.example": OWN, OWN: OWN}


ask_own_address = public_page._own_public_address


@pytest.fixture(autouse=True)
def own_address(monkeypatch):
    monkeypatch.setattr(public_page, "_own_public_address", lambda _deadline: OWN)


@pytest.fixture
def site(monkeypatch):
    """A local site at shop.example; every other name goes through the real address check."""
    asked = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            asked.append((self.headers["Host"].partition(":")[0], self.path))
            status, headers, body = REPLIES[self.path]
            self.send_response(status)
            for name, value in headers.items():
                self.send_header(name, value)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_args):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    checked = public_http.public_ipv4_addresses
    monkeypatch.setattr(public_http, "_addresses", lambda host: [NAMES.get(host, "127.0.0.1")])
    monkeypatch.setattr(public_http, "public_ipv4_addresses",
                        lambda host: ["127.0.0.1"] if host == "shop.example" else checked(host))
    site = f"http://shop.example:{server.server_port}"
    REPLIES["/inside"][1]["Location"] = f"http://router.example:{server.server_port}/page"
    yield site, asked
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize("path", ["/page", "/packed", "/moved"])
def test_a_page_reads_as_text_with_full_links(site, path):
    text = read_public_page(site[0] + path)
    address = site[0] + ("/packed" if path == "/packed" else "/page")
    assert text.startswith(f"Title: Lamp & Co\nURL: {address}\n\n---\n")
    assert "# Desk lamp\n" in text and "Costs $20 today." in text and "Height | 30 cm" in text
    assert f"- [Buy it]({site[0]}/buy)" in text and "- Top" in text
    assert not any(word in text for word in ("nope", "color", "icon", "Note:"))


def test_other_text_and_page_charsets(site):
    assert read_public_page(f"{site[0]}/data").endswith('{"price": 20}')
    assert "café" in read_public_page(f"{site[0]}/latin")


def test_a_page_built_by_scripts_says_so(site):
    assert "almost no text was found" in read_public_page(f"{site[0]}/app")


def test_a_packed_page_is_unpacked_only_to_the_limit(site, monkeypatch):
    monkeypatch.setattr(public_page, "MAX_PAGE_BYTES", 1000)
    with public_page._client(public_http.Deadline(5)) as http, public_http.final_response(http, f"{site[0]}/bomb") as response:
        data, whole = public_page._body(response)
    assert len(data) == 1000 and not whole


@pytest.mark.parametrize("path, problem", [
    ("/file", "application/pdf"), ("/brotli", "can't be unpacked"), ("/gone", "HTTP 404"),
    ("/loop", "redirects too many times")])
def test_what_cannot_be_read_says_why(site, path, problem):
    with pytest.raises(WebFetchError, match=problem):
        read_public_page(site[0] + path)


def test_a_redirect_into_the_home_network_is_refused(site):
    with pytest.raises(WebFetchError, match="router.example is not a public address"):
        read_public_page(f"{site[0]}/inside")
    assert site[1] == [("shop.example", "/inside")]


@pytest.mark.parametrize("start", ["/hairpin", None])
def test_the_homes_own_public_address_is_refused(site, start):
    """A router often answers on it from inside, with its own page or a device's."""
    with pytest.raises(WebFetchError, match="own address"):
        read_public_page(site[0] + start if start else f"http://{OWN}/")


@pytest.mark.parametrize("paths", [["/trace", "/plain"], ["/gone", "/plain"]])
def test_the_own_address_has_a_fallback_service(site, monkeypatch, paths):
    monkeypatch.setattr(public_page, "_ADDRESS_SERVICES", tuple(site[0] + path for path in paths))
    assert ask_own_address(public_http.Deadline(5)) == "203.0.113.9"


def test_a_new_own_address_is_refused_on_the_very_next_page(site, monkeypatch):
    """The home's line reconnects between two pages and gets another address."""
    monkeypatch.setattr(public_page, "_own_public_address", ask_own_address)
    monkeypatch.setattr(public_page, "_ADDRESS_SERVICES", (f"{site[0]}/plain",))
    read_public_page(f"{site[0]}/page")
    monkeypatch.setitem(REPLIES, "/plain", (200, {"Content-Type": "text/plain"}, f"{OWN}\n".encode()))
    with pytest.raises(WebFetchError, match="own address"):
        read_public_page(f"{site[0]}/hairpin")


def test_nothing_is_opened_when_the_own_address_is_unknown(site, monkeypatch):
    monkeypatch.setattr(public_page, "_own_public_address", ask_own_address)
    monkeypatch.setattr(public_page, "_ADDRESS_SERVICES", (f"{site[0]}/gone", f"{site[0]}/app"))
    with pytest.raises(WebFetchError, match="couldn't be checked"):
        read_public_page(f"{site[0]}/page")
    assert "/page" not in [path for _host, path in site[1]]


@pytest.mark.parametrize("opening", [b"HTTP/1.1 200 OK\r\nX-Slow: ",
                                     b"HTTP/1.1 200 OK\r\nContent-Type: text/html\r\n\r\n"])
def test_a_site_that_drips_is_dropped_at_the_deadline(site, monkeypatch, opening):
    """Bytes keep coming, so no single read ever times out.

    The site hangs up by itself after a while: without the deadline the reader
    would see a finished or broken page, not one that took too long.
    """
    monkeypatch.setattr(public_page, "TOTAL_SECONDS", 0.6)
    done = threading.Event()
    with socket.create_server(("127.0.0.1", 0)) as listener:
        def drip():
            connection, _ = listener.accept()
            with connection:
                connection.recv(4096)
                connection.sendall(opening)
                for _ in range(100):
                    if done.wait(0.05):
                        return
                    try:
                        connection.sendall(b"a")
                    except OSError:
                        return
        threading.Thread(target=drip, daemon=True).start()
        try:
            with pytest.raises(WebFetchError, match="too long"):
                read_public_page(f"http://shop.example:{listener.getsockname()[1]}/")
        finally:
            done.set()


def test_a_stuck_name_lookup_is_dropped_at_the_deadline(monkeypatch):
    monkeypatch.setattr(public_page, "TOTAL_SECONDS", 0.2)
    release = threading.Event()
    monkeypatch.setattr(public_http, "_addresses", lambda _host: release.wait(10) and [])
    try:
        with pytest.raises(WebFetchError, match="too long"):
            read_public_page("http://stuck.example/")
    finally:
        release.set()


@pytest.mark.parametrize("addresses", [
    ["127.0.0.1"], ["10.0.0.5"], ["172.18.0.1"], ["192.168.1.1"], ["169.254.169.254"], ["100.64.0.1"],
    ["0.0.0.0"], ["::1"], ["fd00::5"], ["fe80::1%eth0"], ["::ffff:192.168.1.1"],
    ["8.8.8.8", "192.168.1.1"], ["2606:4700::1111"]])
def test_a_name_that_leads_home_is_refused(monkeypatch, addresses):
    monkeypatch.setattr(public_http, "_addresses", lambda _host: addresses)
    with pytest.raises(public_http.PrivateDestination):
        public_http.public_ipv4_addresses("name.example")


def test_the_connection_goes_to_the_checked_address(monkeypatch):
    """A name that changes its answer after the check gets nowhere."""
    answers, reached = [["8.8.8.8", "2606:4700::1111"], ["192.168.1.1"]], []
    monkeypatch.setattr(public_http, "_addresses", lambda _host: answers.pop(0))

    def connect(_self, host, *_args, **_kwargs):
        reached.append(host)
        raise public_http.httpcore.ConnectError("stop here")

    monkeypatch.setattr(public_http.httpcore.SyncBackend, "connect_tcp", connect)
    with pytest.raises(WebFetchError, match="could not be opened"):
        read_public_page("http://name.example/")
    assert reached == ["8.8.8.8"]


def test_a_proxy_setting_is_ignored(site, monkeypatch):
    monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:1")
    assert "Desk lamp" in read_public_page(f"{site[0]}/page")


@pytest.mark.parametrize("url", ["", "ftp://example.com/x", "file:///etc/passwd", "http://"])
def test_only_web_addresses(url):
    with pytest.raises(WebFetchError):
        read_public_page(url)


def test_the_tool_returns_the_page_or_the_reason(site):
    assert "Desk lamp" in asyncio.run(web_fetch(f"{site[0]}/page"))["content"]
    assert "public internet" in asyncio.run(web_fetch("http://192.168.1.1/"))["error"]
