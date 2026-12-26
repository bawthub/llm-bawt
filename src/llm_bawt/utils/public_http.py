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
from collections.abc import Iterator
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
                return super().connect_tcp(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as exc:
                error = exc
        raise error or httpcore.ConnectError("no address")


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


class PublicIPv4Backend(PublicBackend):
    resolve = staticmethod(public_ipv4_addresses)


def public_transport(backend: type[PublicBackend] = PublicBackend) -> httpx.HTTPTransport:
    transport = httpx.HTTPTransport(verify=shared_tls())
    transport._pool._network_backend = backend()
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
