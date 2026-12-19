"""MCP-standard OAuth client for remote MCP servers (TASK-2610).

Discovery follows the MCP authorization spec: protected-resource metadata
(RFC 9728, from ``WWW-Authenticate`` or the well-known paths), then
authorization-server metadata (RFC 8414 / OIDC), dynamic client registration
(RFC 7591), and an authorization-code grant with PKCE S256 and the resource
indicator (RFC 8707). The app owns refresh: callers ask :meth:`access_token`
and never see a refresh token.

Every state record lives in the encrypted integration store under
``integration_connection:{pending:,client:,}mcp:<slug>``; nothing here is
returned to a browser except the authorization URL.
"""
from __future__ import annotations

import base64
import hashlib
import ipaddress
import logging
import secrets
import socket
import time
from urllib.parse import urlencode, urlsplit

import httpcore
import httpx

from mcp.client.auth.utils import (
    build_oauth_authorization_server_metadata_discovery_urls,
    build_protected_resource_metadata_discovery_urls,
    extract_resource_metadata_from_www_auth,
    extract_scope_from_www_auth,
)
from mcp.shared.auth_utils import check_resource_allowed, resource_url_from_server_url

from ..connections import IntegrationError, IntegrationStore, RowSnapshot, digest
from ...service.providers.base import ConnectionRecord
from .store import McpServer

logger = logging.getLogger(__name__)

CALLBACK_PREFIX = "/api/chat/proxy/v1/integrations/mcp-servers"
RETURN_PATHS = {"/settings/mcp-servers"}
PENDING_SECONDS = 600
CLIENT_NAME = "BawtHub"
_INIT_BODY = {"jsonrpc": "2.0", "id": 0, "method": "initialize", "params": {
    "protocolVersion": "2025-06-18", "capabilities": {},
    "clientInfo": {"name": CLIENT_NAME, "version": "1"}}}


def store_id(slug: str) -> str:
    return f"mcp:{slug}"


def is_loopback_origin(origin: str) -> bool:
    """True for an http(s) origin on localhost or a loopback address."""
    host = (urlsplit(origin or "").hostname or "").lower()
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def callback_path(slug: str) -> str:
    return f"{CALLBACK_PREFIX}/{slug}/callback"


def owned_by(record: ConnectionRecord, server: McpServer) -> bool:
    """Whether a stored secret belongs to this exact server row (URL and generation)."""
    return (bool(server.generation) and record.meta.get("generation") == server.generation
            and record.meta.get("server_url") == server.url)


def _is_html(response: httpx.Response) -> bool:
    return "text/html" in response.headers.get("content-type", "").lower()


def _json(response: httpx.Response) -> dict | None:
    if response.status_code != 200:
        return None
    try:
        body = response.json()
    except ValueError:
        return None
    return body if isinstance(body, dict) else None


def _addresses(host: str) -> list[str]:
    """Every address ``host`` resolves to (patched in tests)."""
    return [info[4][0] for info in socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)]


def _origin(url: str) -> tuple[str, int]:
    parts = urlsplit(url)
    return (parts.hostname or "").lower(), parts.port or (443 if parts.scheme == "https" else 80)


def public_addresses(host: str) -> list[str]:
    """``host``'s addresses, provided every one is public; else destination_not_allowed."""
    try:
        addresses = [ipaddress.ip_address(a.split("%")[0]) for a in _addresses(host)]
    except (OSError, ValueError) as exc:
        raise IntegrationError("destination_not_allowed") from exc
    if not addresses or not all(a.is_global for a in addresses):
        raise IntegrationError("destination_not_allowed")
    return [str(a) for a in addresses]


class _PolicyBackend(httpcore.SyncBackend):
    """Enforces the egress policy on the connection itself, not on a separate lookup.

    The configured server's exact origin (host and port) connects as the
    operator chose it, private or not. Any other destination is resolved
    here, once, and the socket goes only to an address that passed; TLS still
    verifies the certificate against the URL's hostname (httpcore sends the
    request host as SNI, not the address).
    """

    def __init__(self, allowed: tuple[str, int]):
        self._allowed = allowed

    def connect_tcp(self, host, port, timeout=None, local_address=None, socket_options=None):
        if (host.lower(), port) == self._allowed:
            return super().connect_tcp(host, port, timeout, local_address, socket_options)
        error: Exception | None = None
        for address in public_addresses(host):
            try:
                return super().connect_tcp(address, port, timeout, local_address, socket_options)
            except httpcore.ConnectError as exc:
                error = exc
        raise error or httpcore.ConnectError("no address")


def policy_transport(server_url: str) -> httpx.HTTPTransport:
    """An HTTPS transport whose every connection obeys :class:`_PolicyBackend`."""
    transport = httpx.HTTPTransport()
    transport._pool._network_backend = _PolicyBackend(_origin(server_url))
    return transport


def check_destination(url: str, server_url: str) -> str:
    """Early refusal for a URL the remote server advertised (metadata, endpoints).

    HTTPS only, since these endpoints receive OAuth codes and secrets. The
    configured server's exact origin is trusted as the operator chose it;
    anything else must resolve only to public addresses. This check gives a
    clear error before any request; :class:`_PolicyBackend` enforces the same
    policy on the actual connection. Redirects are never followed.
    """
    try:
        parts = urlsplit(url)
        parts.port  # noqa: B018 - raises on a malformed port
    except ValueError as exc:
        raise IntegrationError("oauth_metadata_invalid") from exc
    if (parts.scheme != "https" or not parts.hostname or "@" in parts.netloc
            or any(ord(c) < 0x21 or ord(c) == 0x7F for c in url)):
        raise IntegrationError("oauth_metadata_invalid")
    if _origin(url) != _origin(server_url):
        public_addresses(parts.hostname)
    return url


def _same_issuer(a: str, b: str) -> bool:
    return bool(a) and a.rstrip("/") == b.rstrip("/")


def discover(http: httpx.Client, server_url: str) -> dict:
    """Authorization metadata for ``server_url``: endpoints, resource and scope.

    The protected-resource metadata must name a resource covering this server
    (RFC 9728) and the authorization-server metadata must declare the issuer it
    was discovered for (RFC 8414), before anything is registered or sent.
    """
    try:
        probe = http.post(server_url, json=_INIT_BODY,
                          headers={"Accept": "application/json, text/event-stream"})
    except httpx.HTTPError as exc:
        raise IntegrationError("server_unreachable") from exc
    # A web app answers its own address and /.well-known/* with HTML pages; seeing
    # that tells the operator they entered a website rather than an MCP endpoint.
    website = _is_html(probe)
    www_auth_url = extract_resource_metadata_from_www_auth(probe) if probe.status_code == 401 else None
    scope = extract_scope_from_www_auth(probe) if probe.status_code == 401 else None
    if www_auth_url:
        check_destination(www_auth_url, server_url)
    resource, auth_server = resource_url_from_server_url(server_url), None
    for url in build_protected_resource_metadata_discovery_urls(www_auth_url, server_url):
        try:
            response = http.get(url)
        except httpx.HTTPError:
            response = None
        website = website or (response is not None and _is_html(response))
        prm = _json(response) if response is not None else None
        servers = prm.get("authorization_servers") if prm else None
        if isinstance(servers, list) and servers and isinstance(servers[0], str):
            named = prm.get("resource")
            if not isinstance(named, str) or not check_resource_allowed(
                    resource_url_from_server_url(server_url), named):
                raise IntegrationError("oauth_metadata_invalid")
            auth_server, resource = check_destination(servers[0], server_url), named
            if not scope and isinstance(prm.get("scopes_supported"), list):
                scope = " ".join(str(s) for s in prm["scopes_supported"] if isinstance(s, str))
            break
    parts = urlsplit(server_url)
    expected_issuer = auth_server or f"{parts.scheme}://{parts.netloc}"
    metadata = None
    for url in build_oauth_authorization_server_metadata_discovery_urls(auth_server, server_url):
        try:
            response = http.get(url)
        except httpx.HTTPError:
            response = None
        website = website or (response is not None and _is_html(response))
        metadata = _json(response) if response is not None else None
        if metadata and metadata.get("authorization_endpoint") and metadata.get("token_endpoint"):
            break
        metadata = None
    if metadata is None:
        raise IntegrationError("not_mcp_server" if website and auth_server is None
                               else "oauth_metadata_not_found")
    issuer = metadata.get("issuer")
    if not isinstance(issuer, str) or not _same_issuer(issuer, expected_issuer):
        raise IntegrationError("issuer_mismatch")
    # The spec requires refusing an authorization server that does not advertise S256.
    methods = metadata.get("code_challenge_methods_supported")
    if not isinstance(methods, list) or "S256" not in [m for m in methods if isinstance(m, str)]:
        raise IntegrationError("pkce_unsupported")
    for key in ("authorization_endpoint", "token_endpoint", "registration_endpoint"):
        value = metadata.get(key)
        if value is not None and not isinstance(value, str):
            raise IntegrationError("oauth_metadata_invalid")
        if value:
            check_destination(value, server_url)
    # Some authorization servers issue a refresh token only for offline_access. Without
    # one, the sign-in dies when the first access token expires, so ask when offered.
    # Only extend a scope the resource named: an omitted scope keeps the server's default.
    base_scope = scope or ""
    offered = metadata.get("scopes_supported")
    if base_scope and isinstance(offered, list) and "offline_access" in offered:
        requested = base_scope.split()
        if "offline_access" not in requested:
            scope = " ".join([*requested, "offline_access"])
    return {
        "issuer": issuer,
        "authorization_endpoint": str(metadata["authorization_endpoint"]),
        "token_endpoint": str(metadata["token_endpoint"]),
        "registration_endpoint": str(metadata.get("registration_endpoint") or ""),
        "iss_supported": bool(metadata.get("authorization_response_iss_parameter_supported")),
        "resource": resource,
        "scope": scope or "",
        "base_scope": base_scope,
    }


def _register(http: httpx.Client, meta: dict, redirect_uri: str) -> dict:
    if not meta["registration_endpoint"]:
        raise IntegrationError("registration_unsupported")
    try:
        response = http.post(meta["registration_endpoint"], json={
            "client_name": CLIENT_NAME, "redirect_uris": [redirect_uri],
            "grant_types": ["authorization_code", "refresh_token"], "response_types": ["code"],
            "token_endpoint_auth_method": "none",
            **({"scope": meta["scope"]} if meta["scope"] else {}),
        })
    except httpx.HTTPError as exc:
        raise IntegrationError("registration_failed") from exc
    if response.status_code not in (200, 201):
        raise IntegrationError("registration_failed")
    try:
        body = response.json()
    except ValueError as exc:
        raise IntegrationError("registration_failed") from exc
    if not isinstance(body, dict) or not body.get("client_id"):
        raise IntegrationError("registration_failed")
    return body


def _client_auth(client: ConnectionRecord, data: dict) -> tuple[dict, tuple[str, str] | None]:
    """Token-endpoint client authentication for a public or confidential DCR client."""
    data = {**data, "client_id": client.meta["client_id"]}
    secret = client.secret.get("client_secret")
    if not secret:
        return data, None
    if client.meta.get("token_endpoint_auth_method") == "client_secret_post":
        return {**data, "client_secret": secret}, None
    return data, (client.meta["client_id"], secret)


def _token_request(http: httpx.Client, url: str, client: ConnectionRecord, data: dict) -> httpx.Response:
    body, auth = _client_auth(client, data)
    return http.post(url, data=body, auth=auth, headers={"Accept": "application/json"})


class McpOAuth:
    def __init__(self, config, *, store: IntegrationStore | None = None, client_factory=httpx.Client,
                 current=None):
        self.store = store if store is not None else IntegrationStore(config)
        self.client_factory = client_factory
        # slug -> the server row now, so writes can be fenced to the row they began for.
        self.current = current

    def fenced(self, server: McpServer):
        """Serialize this server's credential writes with create/remove (see McpServers)."""
        return self.store.lifecycle(store_id(server.slug))

    def require_current(self, server: McpServer) -> None:
        """Inside :meth:`fenced`: refuse a write for a row that was removed or replaced."""
        if self.current is None:
            return
        now = self.current(server.slug)
        if now is None or now.generation != server.generation or now.url != server.url:
            raise IntegrationError("server_changed")

    def _http(self, server: McpServer):
        if self.client_factory is httpx.Client:
            return httpx.Client(timeout=20, follow_redirects=False, transport=policy_transport(server.url))
        return self.client_factory(timeout=20, follow_redirects=False)  # tests inject a mock transport

    def start(self, server: McpServer, origin: str, return_to: str, owner: str | None = None) -> dict:
        if server.auth_kind != "oauth":
            raise IntegrationError("not_oauth")
        if return_to not in RETURN_PATHS:
            raise IntegrationError("invalid_return_path")
        parts = urlsplit(origin or "")
        # HTTPS, or plain http on this machine's loopback (a laptop install at
        # http://localhost:3000; RFC 8252 section 8.3): the code never leaves the host.
        if (not parts.hostname or parts.path not in ("", "/")
                or not (parts.scheme == "https" or (parts.scheme == "http" and is_loopback_origin(origin)))):
            raise IntegrationError("https_required")
        redirect_uri = f"{parts.scheme}://{parts.netloc}{callback_path(server.slug)}"
        sid = store_id(server.slug)
        with self._http(server) as http:
            meta = discover(http, server.url)
            client = self.store.load(f"client:{sid}")
            # Reuse a registration only for the same authorization server, callback and scope.
            # A registration saved before scopes were recorded asked for the base scope.
            register = not (client and client.meta.get("issuer") == meta["issuer"]
                            and client.meta.get("redirect_uri") == redirect_uri
                            and client.meta.get("scope", meta["base_scope"]) == meta["scope"]
                            and owned_by(client, server))
            if register:
                body = _register(http, meta, redirect_uri)
                # Held on the pending sign-in until its callback succeeds, so abandoning a
                # reconnect leaves the working token and the client it is bound to in place.
                client = ConnectionRecord(
                    provider=f"client:{sid}", status="configured",
                    meta={"client_id": str(body["client_id"]), "issuer": meta["issuer"],
                          "redirect_uri": redirect_uri, "server_url": server.url,
                          "generation": server.generation, "scope": meta["scope"],
                          "token_endpoint_auth_method": str(body.get("token_endpoint_auth_method") or "none")},
                    secret={"client_secret": str(body["client_secret"])} if body.get("client_secret") else {})
        state, browser, verifier = (secrets.token_urlsafe(32) for _ in range(3))
        challenge = base64.urlsafe_b64encode(hashlib.sha256(verifier.encode()).digest()).decode().rstrip("=")
        with self.fenced(server):
            self.require_current(server)
            self.store.save(ConnectionRecord(provider=f"pending:{sid}", status="pending", secret={
                "state_hash": digest(state), "browser_hash": digest(browser), "verifier": verifier,
                "expires_at": time.time() + PENDING_SECONDS, "redirect_uri": redirect_uri,
                "return_to": return_to, "client_id": client.meta["client_id"], "server_url": server.url,
                "generation": server.generation, **({"owner": owner} if owner else {}),
                **({"new_client": {"meta": client.meta, "secret": client.secret}} if register else {}),
                **{k: meta[k] for k in ("issuer", "token_endpoint", "resource", "scope", "iss_supported")},
            }))
        params = {"response_type": "code", "client_id": client.meta["client_id"], "redirect_uri": redirect_uri,
                  "state": state, "code_challenge": challenge, "code_challenge_method": "S256",
                  "resource": meta["resource"], **({"scope": meta["scope"]} if meta["scope"] else {})}
        sep = "&" if urlsplit(meta["authorization_endpoint"]).query else "?"
        return {"authorization_url": meta["authorization_endpoint"] + sep + urlencode(params), "browser": browser}

    def finish(self, server: McpServer, state: str, browser: str, code: str, error: str, iss: str) -> str:
        sid = store_id(server.slug)
        pending = self.store.consume_state(sid, state, browser)
        if error:
            raise IntegrationError("authorization_denied")
        if not code:
            raise IntegrationError("missing_code")
        if pending["server_url"] != server.url or pending.get("generation") != server.generation:
            raise IntegrationError("invalid_state")
        if (iss or pending["iss_supported"]) and iss != pending["issuer"]:
            raise IntegrationError("issuer_mismatch")  # RFC 9207 mix-up defense
        fresh = pending.get("new_client")
        client = (ConnectionRecord(provider=f"client:{sid}", status="configured",
                                   meta=dict(fresh["meta"]), secret=dict(fresh["secret"]))
                  if isinstance(fresh, dict) else self.store.load(f"client:{sid}"))
        if not client or client.meta.get("client_id") != pending["client_id"] or not owned_by(client, server):
            raise IntegrationError("client_not_registered")
        check_destination(pending["token_endpoint"], server.url)
        try:
            with self._http(server) as http:
                response = _token_request(http, pending["token_endpoint"], client, {
                    "grant_type": "authorization_code", "code": code, "code_verifier": pending["verifier"],
                    "redirect_uri": pending["redirect_uri"], "resource": pending["resource"]})
        except httpx.HTTPError as exc:
            raise IntegrationError("server_unreachable") from exc
        token = _json(response)
        if not token or not token.get("access_token") or str(token.get("token_type", "bearer")).lower() != "bearer":
            raise IntegrationError("token_exchange_failed")
        record = ConnectionRecord(
            provider=sid, status="connected", auth_method="oauth_mcp",
            meta={"issuer": pending["issuer"], "token_endpoint": pending["token_endpoint"],
                  "client_id": pending["client_id"], "resource": pending["resource"],
                  "server_url": server.url, "generation": server.generation,
                  "scope": str(token.get("scope") or pending["scope"]),
                  "expires_at": _expires_at(token), "verified_at": time.time(),
                  # Who signed in: the recipient of this sign-in's live status events.
                  **({"owner": pending["owner"]} if pending.get("owner") else {}),
                  # The client's token-endpoint auth travels with the token it is bound to,
                  # so one commit publishes both and refresh never needs another row.
                  "token_endpoint_auth_method": str(client.meta.get("token_endpoint_auth_method") or "none")},
            secret={"access_token": token["access_token"],
                    **({"refresh_token": token["refresh_token"]} if token.get("refresh_token") else {}),
                    **({"client_secret": client.secret["client_secret"]}
                       if client.secret.get("client_secret") else {})})
        with self.fenced(server):
            self.require_current(server)
            self.store.commit_connection(sid, pending["claim"], record)
            if isinstance(fresh, dict):
                # Only for reuse by a later sign-in; if this write is lost, that one registers again.
                self.store.save(client)
        return pending["return_to"]

    def access_token(self, server: McpServer) -> str:
        """A live access token, refreshed centrally near expiry (compare-and-set).

        When the sign-in can't be renewed, the record is marked so Settings shows
        "Sign in again" instead of Ready, and its owner gets one live event.
        """
        try:
            return self._access_token(server)
        except _RenewalFailed as exc:
            self._mark_reauth(server, exc.snap)
            raise IntegrationError("reauthorization_required") from None

    def _mark_reauth(self, server: McpServer, failed: RowSnapshot) -> None:
        """Flag exactly the credential that failed; a newer sign-in or refresh is left alone."""
        sid = store_id(server.slug)
        record = failed.record
        if (not record or record.status != "connected" or record.auth_method != "oauth_mcp"
                or not owned_by(record, server) or record.meta.get("reauth_required")):
            return
        flagged = ConnectionRecord(provider=record.provider, status=record.status, auth_method=record.auth_method,
                                   meta={**record.meta, "reauth_required": True}, secret=dict(record.secret),
                                   connected_at=record.connected_at)
        try:
            if not self.store.replace(sid, failed, flagged):
                return  # the failing credential was already replaced; the newer one decides the state
        except Exception:  # noqa: BLE001 - status bookkeeping never breaks the tool call
            logger.warning("MCP server %s: could not record that sign-in needs renewal", server.slug)
            return
        self._announce(server, record, "warning", f"{server.name}: sign in again to keep using its tools")

    def _announce(self, server: McpServer, record: ConnectionRecord, tone: str, summary: str) -> None:
        """One live event to whoever signed in, else the server's last editor. A connection
        made before either was recorded has no owner to pick, so every user gets it: the
        server list is shared, and the event carries only its name and status.
        Best effort; the page also refreshes on resync."""
        engine = getattr(getattr(self.store, "_store", None), "engine", None)
        if engine is None:
            return
        owner = record.meta.get("owner") or server.updated_by
        try:
            from sqlmodel import select

            from ...profiles import EntityProfile, EntityType
            from ...system_events import SystemEventEmitter
            emitter = SystemEventEmitter(engine)
            stamp = time.time_ns()
            with engine.begin() as conn:
                recipients = [owner] if owner else list(conn.execute(select(EntityProfile.entity_id).where(
                    EntityProfile.entity_type == EntityType.USER)).scalars())
                for user_id in recipients:
                    emitter.append_at_commit(
                        conn, event_key=f"mcp_server_auth:{server.slug}:{server.generation}:{stamp}:{user_id}",
                        kind="mcp_server_auth", source="integrations", user_id=user_id,
                        tone=tone, summary=summary, subject_type="mcp_server", subject_id=server.slug)
        except Exception:  # noqa: BLE001 - best effort; the page also refreshes on resync
            logger.warning("MCP server %s: sign-in status event not sent", server.slug)

    def _access_token(self, server: McpServer) -> str:
        sid = store_id(server.slug)
        snap = self.store.snapshot(sid)
        record = snap.record
        if (not record or record.status != "connected" or record.auth_method != "oauth_mcp"
                or not owned_by(record, server)):
            raise IntegrationError("not_connected")
        expires_at = record.meta.get("expires_at")
        if record.secret.get("access_token") and (expires_at is None or expires_at > time.time() + 60):
            return record.secret["access_token"]
        refresh = record.secret.get("refresh_token")
        if record.meta.get("token_endpoint_auth_method") and record.meta.get("client_id"):
            client = ConnectionRecord(
                provider=f"client:{sid}", status="configured",
                meta={"client_id": record.meta["client_id"],
                      "token_endpoint_auth_method": record.meta["token_endpoint_auth_method"]},
                secret=({"client_secret": record.secret["client_secret"]}
                        if record.secret.get("client_secret") else {}))
        else:  # a token committed before it carried its client's auth
            client = self.store.load(f"client:{sid}")
            if (not client or client.meta.get("client_id") != record.meta.get("client_id")
                    or not owned_by(client, server)):
                raise _RenewalFailed(snap)
        if not refresh:
            raise _RenewalFailed(snap)
        check_destination(record.meta["token_endpoint"], server.url)
        try:
            with self._http(server) as http:
                response = _token_request(http, record.meta["token_endpoint"], client, {
                    "grant_type": "refresh_token", "refresh_token": refresh,
                    "resource": record.meta["resource"]})
        except httpx.HTTPError as exc:
            raise IntegrationError("server_unreachable") from exc
        if response.status_code in (400, 401):
            raise _RenewalFailed(snap)
        token = _json(response)
        if not token or not token.get("access_token"):
            raise IntegrationError("server_unreachable")
        original_meta, original_secret = dict(record.meta), dict(record.secret)
        fresh = {"access_token": token["access_token"],
                 **({"refresh_token": token["refresh_token"]} if token.get("refresh_token") else {})}
        was_flagged = bool(record.meta.get("reauth_required"))
        record.secret = {**record.secret, **fresh}
        record.meta = {k: v for k, v in record.meta.items() if k != "reauth_required"}
        record.meta["expires_at"] = _expires_at(token)
        if not self.store.replace(sid, snap, record):
            now = self.store.snapshot(sid)
            winner = now.record
            if not (winner and winner.status == "connected" and winner.auth_method == "oauth_mcp"
                    and owned_by(winner, server)):
                raise IntegrationError("reauthorization_required")
            if (winner.secret == original_secret and winner.meta.get("reauth_required")
                    and {k: v for k, v in winner.meta.items() if k != "reauth_required"}
                    == {k: v for k, v in original_meta.items() if k != "reauth_required"}):
                # Only a concurrent failure's marker changed: this renewal still holds the
                # live credential, so it commits over the marker (once more, still CAS).
                was_flagged = True
                if not self.store.replace(sid, now, record):
                    raise IntegrationError("reauthorization_required")
            elif winner.secret.get("access_token"):
                # A concurrent refresh or sign-in won; with rotating refresh tokens only its result is valid.
                return winner.secret["access_token"]
            else:
                raise IntegrationError("reauthorization_required")
        if was_flagged:
            self._announce(server, record, "success", f"{server.name}: sign-in renewed")
        return token["access_token"]

    def disconnect(self, slug: str) -> bool:
        sid = store_id(slug)
        removed = False
        for key in (f"pending:{sid}", f"client:{sid}", f"unverified:{sid}", sid):
            removed = self.store.delete(key) or removed
        return removed

    def status(self, server: McpServer) -> dict:
        record = self.store.load(store_id(server.slug))
        if server.auth_kind == "none":
            return {"connected": True}
        if not record or record.status != "connected":
            return {"connected": False}
        if server.auth_kind == "bearer":
            return {"connected": record.auth_method == "bearer" and owned_by(record, server)}
        connected = record.auth_method == "oauth_mcp" and owned_by(record, server)
        expires_at = record.meta.get("expires_at")
        expired = expires_at is not None and expires_at <= time.time() + 60
        needs_reauth = connected and bool(
            record.meta.get("reauth_required") or (expired and "refresh_token" not in record.secret))
        return {"connected": connected, "needs_reauth": needs_reauth,
                "scope": record.meta.get("scope", ""), "connected_at": record.connected_at,
                "refreshable": "refresh_token" in record.secret}


class _RenewalFailed(IntegrationError):
    """The credential in ``snap`` can't be renewed; only that exact row may be flagged."""

    def __init__(self, snap: RowSnapshot):
        super().__init__("reauthorization_required")
        self.snap = snap


def _expires_at(token: dict) -> float | None:
    try:
        expires_in = int(token.get("expires_in"))
    except (TypeError, ValueError):
        return None
    return time.time() + max(expires_in, 0)
