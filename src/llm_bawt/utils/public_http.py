"""HTTP transports that connect only to public addresses.

For a URL somebody else chose: an avatar, a reference image, a sign-in page a
remote server named. The check is on the connection itself: a name is resolved
once, here, and the socket goes to an address that passed, on every redirect.
TLS still verifies the certificate against the URL's hostname.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import time
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
from contextlib import contextmanager

import httpcore
import httpx
from agent_bridge.shared_tls import shared_tls


# For a size-limited download, with ``refuse_compressed`` and raw reads: httpx
# unpacks a compressed body before a reader can count it, so a few bytes could
# fill memory.
UNCOMPRESSED = {"Accept-Encoding": "identity"}


def refuse_compressed(response: httpx.Response) -> None:
    if response.headers.get("content-encoding", "identity").strip().lower() not in ("", "identity"):
        raise ValueError("The server sent a compressed file, which can't be size-checked")


class PrivateDestination(ValueError):
    """The host isn't on the public internet, or can't be resolved."""


def _addresses(host: str) -> list[str]:
    """Every address ``host`` resolves to (patched in tests)."""
    return [info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def public_addresses(host: str) -> list[str]:
    """``host``'s addresses, provided every one is public."""
    try:
        addresses = [ipaddress.ip_address(a.split("%")[0]) for a in _addresses(host)]
    except (OSError, ValueError) as exc:
        raise PrivateDestination(f"{host} could not be resolved") from exc
    if not addresses or not all(a.is_global for a in addresses):
        raise PrivateDestination(f"{host} is not a public address")
    return [str(a) for a in addresses]


class PublicBackend(httpcore.SyncBackend):
    resolve = staticmethod(public_addresses)

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        error: Exception | None = None
        for address in self.resolve(host):
            try:
                return self.open(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as exc:
                error = exc
        raise error or httpcore.ConnectError("no address")

    def open(self, address, port, timeout, local_address, socket_options):
        return super().connect_tcp(address, port, timeout, local_address, socket_options)


class _AsyncPublicBackend(httpcore.AnyIOBackend):
    async def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        error: Exception | None = None
        for address in await asyncio.to_thread(public_addresses, host):
            try:
                return await super().connect_tcp(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as exc:
                error = exc
        raise error or httpcore.ConnectError("no address")


def public_ipv4_addresses(host: str) -> list[str]:
    """``host``'s public IPv4 addresses.

    A device at home can have a public IPv6 address, which only the router's
    firewall keeps strangers from; a request from inside would get through.
    """
    addresses = [a for a in public_addresses(host) if ":" not in a]
    if not addresses:
        raise PrivateDestination(f"{host} has no public IPv4 address")
    return addresses


class Deadline:
    """One time limit shared by every step of a request."""

    def __init__(self, seconds: float) -> None:
        self._ends = time.monotonic() + seconds

    def cap(self, timeout: float | None, error: type[Exception]) -> float:
        """``timeout``, cut to what is left; raises ``error`` when nothing is."""
        left = self._ends - time.monotonic()
        if left <= 0:
            raise error("out of time")
        return left if timeout is None else min(timeout, left)


class _DeadlineStream(httpcore.NetworkStream):
    """A connection whose every wait counts against one deadline.

    httpx starts its read timeout again whenever a byte arrives, so on its own a
    slow server could hold a request open for as long as it likes.
    """

    def __init__(self, stream: httpcore.NetworkStream, deadline: Deadline) -> None:
        self._stream, self._deadline = stream, deadline

    def read(self, max_bytes, timeout=None):
        return self._stream.read(max_bytes, self._deadline.cap(timeout, httpcore.ReadTimeout))

    def write(self, buffer, timeout=None):
        self._stream.write(buffer, self._deadline.cap(timeout, httpcore.WriteTimeout))

    def start_tls(self, ssl_context, server_hostname=None, timeout=None):
        timeout = self._deadline.cap(timeout, httpcore.ConnectTimeout)
        return _DeadlineStream(self._stream.start_tls(ssl_context, server_hostname, timeout), self._deadline)

    def close(self):
        self._stream.close()

    def get_extra_info(self, info):
        return self._stream.get_extra_info(info)


#: Name lookups can't be interrupted, so they run here and the request stops waiting.
_lookups = ThreadPoolExecutor(max_workers=8, thread_name_prefix="public-lookup")


class PublicIPv4Backend(PublicBackend):
    """Public IPv4 addresses only, none of ``refused``, all within ``deadline``."""

    def __init__(self, deadline: Deadline, refused: frozenset[str] = frozenset()) -> None:
        super().__init__()
        self._deadline, self._refused = deadline, refused

    def resolve(self, host: str) -> list[str]:
        wait = self._deadline.cap(None, httpcore.ConnectTimeout)
        try:
            addresses = _lookups.submit(public_ipv4_addresses, host).result(wait)
        except FutureTimeout as exc:
            raise httpcore.ConnectTimeout("name lookup") from exc
        if self._refused.intersection(addresses):
            raise PrivateDestination(f"{host} is this network's own address")
        return addresses

    def open(self, address, port, timeout, local_address, socket_options):
        timeout = self._deadline.cap(timeout, httpcore.ConnectTimeout)
        return _DeadlineStream(super().open(address, port, timeout, local_address, socket_options), self._deadline)


def public_transport(backend: PublicBackend | None = None) -> httpx.HTTPTransport:
    transport = httpx.HTTPTransport(verify=shared_tls())
    transport._pool._network_backend = backend or PublicBackend()
    return transport


@contextmanager
def final_response(http: httpx.Client, url: str, *, max_redirects: int = 5) -> Iterator[httpx.Response]:
    """The unread response at the end of ``url``'s redirects.

    Redirects are followed here because httpx reads and unpacks each redirect's
    body, with no limit, when it follows them itself.
    """
    request = http.build_request("GET", url)
    for _hop in range(max_redirects + 1):
        response = http.send(request, stream=True, follow_redirects=False)
        try:
            if response.next_request is None:
                yield response
                return
            request = response.next_request
        finally:
            response.close()
    raise httpx.TooManyRedirects("Too many redirects", request=request)


def async_public_transport() -> httpx.AsyncHTTPTransport:
    transport = httpx.AsyncHTTPTransport(verify=shared_tls())
    transport._pool._network_backend = _AsyncPublicBackend()
    return transport
