"""The service that holds reports until they are fetched: its admin side, and the side anyone may send to."""
from __future__ import annotations

import json
import secrets
from dataclasses import dataclass
from typing import Any
from urllib.parse import urlsplit

from ..bawthub_auth.secret_store import BawtHubAuthSecretStore

#: The address and admin token, stored together so the token is never in a setting, log or reply.
SECRET = "service/bug-reports"
DEFAULT_URL = "https://reports.bawthub.com"
TIMEOUT_SECONDS = 15.0
#: This install's random key, made for bug reports only: it lets the service limit or block one sender.
INSTALL_SECRET = "service/bug-reports-install"


class ServiceError(Exception):
    """``code``: not_connected, invalid, rejected (wrong token or address), not_found,
    unreachable, or not_sent (the service was never reached)."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


@dataclass(frozen=True, repr=False)
class Connection:
    url: str
    token: str


def _origin(url: str) -> str | None:
    try:
        parts = urlsplit(url.strip())
        plain = parts.scheme == "https" and parts.hostname and "@" not in parts.netloc
    except ValueError:
        return None
    return f"https://{parts.netloc}" if plain and parts.path in ("", "/") and not parts.query and not parts.fragment else None


def connection(engine) -> Connection | None:
    raw = BawtHubAuthSecretStore(engine).get(SECRET)
    if raw is None:
        return None
    saved = json.loads(raw)
    return Connection(saved["url"], saved["token"])


def call(where: Connection, method: str, path: str, body: Any = None) -> dict[str, Any]:
    import httpx
    from agent_bridge.shared_tls import shared_tls

    try:
        with httpx.Client(verify=shared_tls(), timeout=TIMEOUT_SECONDS) as client:
            answer = client.request(method, f"{where.url}/v1/admin{path}", json=body,
                                    headers={"Authorization": f"Bearer {where.token}"})
            data = answer.json()
    except (httpx.HTTPError, ValueError):
        raise ServiceError("unreachable") from None
    if answer.status_code == 200 and isinstance(data, dict):
        return data
    if answer.status_code == 404:
        # A wrong token is answered like a route that doesn't exist.
        raise ServiceError("not_found" if path == "/blocks" else "rejected")
    raise ServiceError("unreachable")


def connect(engine, url: str, token: str) -> None:
    """Save the connection once the service has accepted it."""
    origin, token = _origin(url), token.strip()
    if origin is None or not 32 <= len(token) <= 512 or not token.isascii() or any(c.isspace() for c in token):
        raise ServiceError("invalid")
    call(Connection(origin, token), "GET", "/status")
    BawtHubAuthSecretStore(engine).put(SECRET, json.dumps({"url": origin, "token": token}))


def connected(engine) -> Connection:
    where = connection(engine)
    if where is None:
        raise ServiceError("not_connected")
    return where


# ---- sending -------------------------------------------------------------------


def _install_key(engine) -> str:
    store = BawtHubAuthSecretStore(engine)
    key = store.get(INSTALL_SECRET)
    if key is None:
        store.create_if_absent(INSTALL_SECRET, secrets.token_urlsafe(32))
        key = store.get(INSTALL_SECRET)
    return key


def headers(engine) -> dict[str, str]:
    """Every header a report is sent with, besides the length of its text. The popup shows them."""
    return {"Host": urlsplit(DEFAULT_URL).netloc, "Content-Type": "application/json", "User-Agent": "BawtHub",
            "X-BawtHub-Install": _install_key(engine)}


def public(engine, method: str, path: str, body: str | None = None) -> tuple[int, dict[str, Any]]:
    """The status and JSON answer; an answer that isn't JSON gives an empty one."""
    import httpx
    from agent_bridge.shared_tls import shared_tls

    # Built by hand, so none of the client's own headers are added to those the popup shows.
    request = httpx.Request(method, f"{DEFAULT_URL}{path}", headers=headers(engine),
                            content=None if body is None else body.encode())
    try:
        with httpx.Client(verify=shared_tls(), timeout=TIMEOUT_SECONDS) as client:
            answer = client.send(request)
    except (httpx.ConnectError, httpx.ConnectTimeout):
        raise ServiceError("not_sent") from None
    except httpx.HTTPError:
        raise ServiceError("unreachable") from None
    try:
        data = answer.json()
    except ValueError:
        data = {}
    return answer.status_code, data if isinstance(data, dict) else {}
