"""Ollama server connection (TASK-2047).

Ollama is a self-hosted server, so "connecting" means pointing llm-bawt at a
server URL (plus an optional bearer key for a proxied server) rather than
handing over an account credential.

Where things live:

- The server URL is the ``ollama`` access path's ``base_url`` (DB), the same
  value the chat and background clients already read through the model
  catalog. Connecting writes it. With no URL on the route, the ``OLLAMA_URL``
  config value applies, so installs that never configured anything here keep
  working. Disconnect forgets the record and key but keeps the URL.
- The optional key is encrypted in the :class:`CredentialStore`.

The adapter deliberately owns no access path for route eligibility: Ollama
routes need no credential, so existing Ollama models stay assignable whether
or not this connection was ever saved.
"""

from __future__ import annotations

import ipaddress
import logging
import os
import platform
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from .base import (
    HEALTH_BROKEN,
    HEALTH_OFFLINE,
    HEALTH_OK,
    HEALTH_UNCONFIGURED,
    STATUS_CONNECTED,
    ConnectionRecord,
    ProviderAdapter,
    ValidateResult,
    health_block,
)

logger = logging.getLogger(__name__)

#: Auth method for providers configured by a server URL (+ optional key).
AUTH_ENDPOINT = "endpoint"

ACCESS_PATH_KEY = "ollama"
#: Native Anthropic surface for agent bots (TASK-3052); base_url is the root.
AGENT_ACCESS_PATH_KEY = "ollama-anthropic"
_SECRET_FIELD = "api_key"
_PROBE_TIMEOUT = 5.0
_HEALTH_TIMEOUT = 2.0
# Health result reuse window: every open tab polls /v1/providers/health, and a
# switched-off server costs a full timeout per probe (TASK-2104). Well above
# REACHABILITY_INTERVAL_SECONDS, so the background recheck always lands first
# and no request (voice polls /v1/models) waits on the server (TASK-3902).
_HEALTH_CACHE_SECONDS = 180.0
_health_cache: dict[tuple[str, str | None], tuple[float, tuple[str | None, str | None, bool]]] = {}
_health_cache_lock = threading.Lock()


#: Background reachability probe cadence while a local model server (Ollama,
#: llama.cpp) is configured (TASK-2105 S3). A switched-off server has no event
#: to push, so this is the one probe kept on a timer; for Ollama it publishes a
#: health change only when the state flips.
REACHABILITY_INTERVAL_SECONDS = 60.0


def _state_of(result: tuple[str | None, str | None, bool]) -> str:
    version, _detail, unreachable = result
    return HEALTH_OK if version else (HEALTH_OFFLINE if unreachable else HEALTH_BROKEN)


def _store_probe(root: str, key: str | None, result: tuple[str | None, str | None, bool]) -> None:
    """Cache ``result``; publish a health change when the server's state flips."""
    with _health_cache_lock:
        previous = next((hit[1] for (r, _k), hit in _health_cache.items() if r == root), None)
        _health_cache.clear()  # one server URL at a time; drop stale entries
        _health_cache[(root, key)] = (time.monotonic(), result)
    if previous is not None and _state_of(previous) != _state_of(result):
        from ..utils.health_changes import publish  # noqa: PLC0415

        publish(f"ollama {_state_of(previous)} -> {_state_of(result)}")


def _cached_health_probe(root: str, key: str | None) -> tuple[str | None, str | None, bool]:
    now = time.monotonic()
    with _health_cache_lock:
        hit = _health_cache.get((root, key))
        if hit and now - hit[0] < _HEALTH_CACHE_SECONDS:
            return hit[1]
    result = _probe(root, key, timeout=_HEALTH_TIMEOUT)
    _store_probe(root, key, result)
    return result


def report_unreachable(base_url: str, error: BaseException) -> None:
    """A request to ``base_url`` could not connect: if that is the probed Ollama
    server, mark it offline now instead of at the next probe (TASK-2105 S3).
    Other OpenAI-compatible servers are not tracked and are ignored."""
    try:
        root = normalize_server_url(base_url)
    except OllamaUrlError:
        return
    with _health_cache_lock:
        keys = [k for (r, k) in _health_cache if r == root]
    if not keys:
        return
    detail = f"Couldn't reach Ollama at {root} ({type(error).__name__})"
    _store_probe(root, keys[0], (None, detail, True))


def recheck_reachability(config: Any) -> bool:
    """Probe the configured server now (bypassing the cache); False when unconfigured."""
    target = OllamaAdapter(config).probe_target()
    if target is None:
        return False
    root, key = target
    _store_probe(root, key, _probe(root, key, timeout=_HEALTH_TIMEOUT))
    return True


def reachability_loop(config: Any, stop: threading.Event) -> None:
    """Daemon-thread body: recheck each local model server now, then every
    interval until ``stop``.

    While Ollama is up, each tick also settles any saved context window the
    server can now report (TASK-3734); with none pending that is one DB read.
    """
    from ..service.ollama.routes import settle_windows  # noqa: PLC0415 — import cycle
    from . import llama_server  # noqa: PLC0415 — import cycle

    while not stop.is_set():
        try:
            llama_server.recheck_reachability(config)
        except Exception as exc:  # noqa: BLE001 — a failed tick must not end the loop
            logger.debug("llama.cpp reachability probe failed: %s", exc)
        try:
            if recheck_reachability(config) and OllamaAdapter(config).health()["state"] == HEALTH_OK:
                settle_windows(config)
        except Exception as exc:  # noqa: BLE001 — a failed tick must not end the loop
            logger.debug("ollama reachability probe failed: %s", exc)
        stop.wait(REACHABILITY_INTERVAL_SECONDS)


def clear_health_cache() -> None:
    with _health_cache_lock:
        _health_cache.clear()


class OllamaUrlError(ValueError):
    """The submitted server URL is unusable."""


def normalize_server_url(raw: str) -> str:
    """Server root (``scheme://host[:port][/prefix]``) without ``/v1`` or ``/api``."""
    url = (raw or "").strip().rstrip("/")
    if not url:
        raise OllamaUrlError("Server URL is empty")
    if "://" not in url:
        url = f"http://{url}"
    parts = urlsplit(url)
    if parts.scheme not in {"http", "https"} or not parts.hostname:
        raise OllamaUrlError("Server URL must be an http(s) address, e.g. http://host:11434")
    if parts.query or parts.fragment:
        raise OllamaUrlError("Server URL must not contain a query or fragment")
    for suffix in ("/v1", "/api"):
        if url.endswith(suffix):
            url = url[: -len(suffix)]
    return url


def submitted_server_url(raw: str) -> str:
    """:func:`normalize_server_url` for an address someone is connecting now.

    A login inside it would be stored, logged and shown in the clear, so it is
    refused. Addresses saved before this check keep working.
    """
    root = normalize_server_url(raw)
    if "@" in urlsplit(root).netloc:
        raise OllamaUrlError("Server URL must not contain a user name or password")
    return root


def _catalog_engine(config: Any):
    from ..utils.db import get_shared_engine  # noqa: PLC0415

    return get_shared_engine(config)


def _stored_path_url(config: Any) -> str | None:
    """The ``ollama`` access path's base_url as stored, or None."""
    from sqlalchemy import text  # noqa: PLC0415

    engine = _catalog_engine(config)
    if engine is None:
        return None
    try:
        with engine.connect() as conn:
            value = conn.execute(
                text("SELECT base_url FROM access_paths WHERE key = :key"), {"key": ACCESS_PATH_KEY},
            ).scalar_one_or_none()
    except Exception as exc:  # noqa: BLE001 — a missing catalog falls back to config
        logger.debug("ollama access path lookup failed: %s", exc)
        return None
    return str(value).strip() or None if value else None


def _write_path_url(conn: Any, base_url: str | None) -> None:
    """Update the server URL inside the credential writer's transaction."""
    from sqlalchemy import text  # noqa: PLC0415

    updated = conn.execute(
        text("UPDATE access_paths SET base_url = :url, updated_at = CURRENT_TIMESTAMP WHERE key = :key"),
        {"url": base_url, "key": ACCESS_PATH_KEY},
    ).rowcount
    if updated != 1:
        raise RuntimeError("The ollama access path is missing from the model catalog")
    root = base_url[: -len("/v1")] if base_url and base_url.endswith("/v1") else base_url
    conn.execute(
        text("UPDATE access_paths SET base_url = :url, updated_at = CURRENT_TIMESTAMP WHERE key = :key"),
        {"url": root, "key": AGENT_ACCESS_PATH_KEY},
    )


def server_url(config: Any) -> str:
    """Effective server root: the configured access path, else ``OLLAMA_URL``."""
    stored = _stored_path_url(config)
    if stored:
        try:
            return normalize_server_url(stored)
        except OllamaUrlError:
            logger.warning("ignoring unusable ollama access-path base_url")
    return normalize_server_url(getattr(config, "OLLAMA_URL", "") or "http://localhost:11434")


class OllamaAccessError(LookupError):
    """The requested access path isn't an Ollama server."""


def _access_row(config: Any, access_key: str) -> tuple[str | None, str | None] | None:
    """``(base_url, engine_kind)`` for one access path, None when it doesn't exist."""
    from sqlalchemy import text  # noqa: PLC0415

    engine = _catalog_engine(config)
    if engine is None:
        return None
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT base_url, engine_kind FROM access_paths WHERE key = :key"), {"key": access_key},
        ).first()
    return (row[0], row[1]) if row else None


def access_server(config: Any, access_key: str | None) -> tuple[str, dict[str, str]]:
    """Server root and headers for the Ollama access the Add model dialog picked (TASK-3715).

    The access's own ``base_url`` wins, so listing and pulling hit the same
    server the dialog shows. No access, or one without a URL, falls back to
    :func:`server_url`. The stored Ollama key goes only to that default server.
    """
    default = server_url(config)
    root = default
    key = (access_key or "").strip()
    if key and key not in (ACCESS_PATH_KEY, AGENT_ACCESS_PATH_KEY):
        row = _access_row(config, key)
        if row is None or row[1] != "ollama":
            raise OllamaAccessError(f"'{key}' is not an Ollama access")
        if row[0] and str(row[0]).strip():
            try:
                root = normalize_server_url(str(row[0]))
            except OllamaUrlError as exc:
                raise OllamaAccessError(f"'{key}' has an unusable server URL: {exc}") from exc
    elif key == AGENT_ACCESS_PATH_KEY:
        row = _access_row(config, key)
        if row and row[0] and str(row[0]).strip():
            try:
                root = normalize_server_url(str(row[0]))
            except OllamaUrlError:
                root = default
    api_key = resolve_api_key(config) if root == default else None
    return root, _headers(api_key)


def _headers(api_key: str | None) -> dict[str, str]:
    return {"Authorization": f"Bearer {api_key}"} if api_key else {}


def probe(url: str, api_key: str | None, *, timeout: float = _PROBE_TIMEOUT) -> tuple[str | None, str | None]:
    """``(version, error)`` from ``GET {url}/api/version`` — exactly one is set."""
    version, detail, _unreachable = _probe(url, api_key, timeout=timeout)
    return version, detail


def _probe(url: str, api_key: str | None, *, timeout: float) -> tuple[str | None, str | None, bool]:
    """``probe`` plus whether the failure was "nothing answered" (server off)."""
    try:
        response = httpx.get(f"{url}/api/version", headers=_headers(api_key), timeout=timeout)
    except httpx.TimeoutException:
        return None, f"Ollama at {url} did not answer within {timeout:g}s", True
    except (httpx.NetworkError, httpx.RemoteProtocolError) as exc:
        # RemoteProtocolError: the installer's relay (RELAY_PORTS) answers for a
        # server that is off, then hangs up.
        return None, f"Couldn't reach Ollama at {url} ({type(exc).__name__})", True
    except httpx.HTTPError as exc:
        return None, f"Couldn't reach Ollama at {url} ({type(exc).__name__})", False
    version, detail = _version_from(url, response)
    return version, detail, False


def _version_from(url: str, response: httpx.Response) -> tuple[str | None, str | None]:
    if response.status_code in (401, 403):
        return None, f"Ollama at {url} rejected the request (HTTP {response.status_code}); check the API key"
    if "llama.cpp" in response.headers.get("server", "").lower():
        return None, f"{url} is a llama.cpp server. Connect it under llama.cpp server instead."
    if response.is_error:
        return None, f"Ollama at {url} returned HTTP {response.status_code}"
    try:
        version = str(response.json().get("version") or "").strip()
    except (ValueError, AttributeError):
        version = ""
    if not version:
        return None, f"{url} answered, but not like an Ollama server (no /api/version)"
    return version, None


#: This computer, as seen from inside the app container.
HOST_ALIAS = "host.docker.internal"

#: Linux, and Windows with Docker Engine inside WSL (what install.ps1 sets up):
#: containers can't reach a server listening on the computer's own localhost. The
#: installer (bootstrap.sh, local_model_relays) relays these ports from Docker's
#: private address instead: server port -> relay port.
RELAY_PORTS = {11434: 21434, 8080: 28080}

_LINUX_LISTEN_STEP = (
    "If Ollama runs as a Linux systemd service (the normal install), the command below lets BawtHub in. "
    "It restarts Ollama and may let other devices use it without a password, "
    "so only continue if you trust your network or a firewall limits access. "
    "Run it on the computer running Ollama, then try again:\n\n"
    "sudo mkdir -p /etc/systemd/system/ollama.service.d && "
    "printf '[Service]\\nEnvironment=\"OLLAMA_HOST=0.0.0.0\"\\n' | "
    "sudo tee /etc/systemd/system/ollama.service.d/bawthub.conf && "
    "sudo systemctl daemon-reload && sudo systemctl restart ollama"
)


def _in_container() -> bool:
    return os.path.exists("/.dockerenv") or os.path.exists("/run/.containerenv")


def _docker_desktop() -> bool:
    """Docker Desktop (Mac, Windows) forwards the host alias to the computer's own
    localhost, so a default Ollama is reachable there without changing it.

    Docker Engine inside WSL runs the same Microsoft kernel but doesn't forward:
    there the alias is the Linux side's own Docker address."""
    return "linuxkit" in platform.release().lower() or (_on_windows() and container_gateway() is None)


def _on_windows() -> bool:
    return "microsoft" in platform.release().lower()


def container_gateway() -> str | None:
    """This computer's address on Docker's private network, or None if unsure.

    A server listening only there is reachable by containers on this computer,
    not by other devices.
    """
    try:
        address = ipaddress.ip_address(socket.gethostbyname(HOST_ALIAS))
    except (OSError, ValueError):
        return None
    # Docker's default range is the private block under 172; home networks rarely use it.
    return str(address) if address.is_private and address.packed[0] == 172 else None


def _host_root(root: str) -> str | None:
    """``root`` with a localhost address swapped for the computer running the
    containers; None when it isn't a localhost address or we aren't in one."""
    parts = urlsplit(root)
    host = (parts.hostname or "").lower()
    try:
        local = ipaddress.ip_address(host).is_loopback or host == "0.0.0.0"
    except ValueError:
        local = host == "localhost"
    if not local or not _in_container():
        return None
    port = f":{parts.port}" if parts.port else ""
    return urlunsplit(parts._replace(netloc=f"{HOST_ALIAS}{port}"))


def this_computer_roots(root: str) -> list[str]:
    """Where else to look, in order, when ``root`` means this computer and didn't answer."""
    host_root = _host_root(root)
    roots = [host_root] if host_root else []
    parts = urlsplit(host_root or root)
    relay = RELAY_PORTS.get(parts.port or 0)
    if parts.hostname == HOST_ALIAS and relay:
        roots.append(urlunsplit(parts._replace(netloc=f"{HOST_ALIAS}:{relay}")))
    return roots


def is_this_computer(root: str) -> bool:
    return urlsplit(root).hostname == HOST_ALIAS or _host_root(root) is not None


_RELAY_WAIT = 3.0


def _behind_relay(port: int) -> str | None:
    """What the installer's relay for ``port`` leads to: "off", "slow" (something
    is listening but didn't answer the probe), "blocked" (a firewall drops the
    connection; also told for ports without a relay), or None when there's no relay.

    The relay itself always accepts, then hangs up at once if nothing listens.
    """
    try:
        conn = socket.create_connection((HOST_ALIAS, RELAY_PORTS.get(port, port)), timeout=_RELAY_WAIT)
    except TimeoutError:
        # A closed port on this computer refuses at once; only a firewall stays silent.
        return "blocked"
    except OSError:
        return None
    with conn:
        if port not in RELAY_PORTS:
            return None
        try:
            return "slow" if conn.recv(1) else "off"
        except TimeoutError:
            return "slow"
        except OSError:
            return "off"


def _containers_range() -> str:
    """The addresses this computer's firewall sees BawtHub's containers come
    from: the Docker network this container is on."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as probe_socket:
        probe_socket.connect((HOST_ALIAS, 9))  # picks a source address; sends nothing
        own = ipaddress.ip_address(probe_socket.getsockname()[0])
    try:
        with open("/proc/net/route", encoding="ascii") as routes:
            for line in routes.readlines()[1:]:
                fields = line.split()
                # Little-endian hex: destination, gateway, ..., mask.
                dest, gateway, mask = (ipaddress.ip_address(bytes.fromhex(fields[i])[::-1]) for i in (1, 2, 7))
                network = ipaddress.ip_network(f"{dest}/{mask}")
                if int(gateway) == 0 and network.prefixlen and own in network:
                    return str(network)
    except (OSError, ValueError, IndexError):
        logger.warning("could not read this container's network; using its own address")
    return str(own)


def _firewall_help(name: str, port: int) -> str:
    source = _containers_range()
    return (
        f"A firewall on this computer seems to be blocking BawtHub from reaching {name}. "
        f"If it's ufw, Ubuntu's usual firewall, run the command below on the computer running BawtHub, then try again. "
        f"With another firewall, allow TCP port {port} from {source}. "
        f"Either way, this lets in only BawtHub's private Docker network:\n\n"
        f"sudo ufw allow from {source} to any port {port} proto tcp"
    )


def same_computer_help(name: str, root: str, usual_port: int, linux_step: str) -> str:
    """What to do when ``name`` on this computer didn't answer at ``root``.

    A command to run comes last, alone in its paragraph after a colon: the
    setup page gives it a Copy button. With one paragraph before it, it is the
    fix and shows at once; with more, it is a last resort and starts folded.
    """
    port = urlsplit(root).port or 80
    # A saved connection may hold the relay's port; people know the server's own.
    port = next((usual for usual, relay in RELAY_PORTS.items() if relay == port), port)
    behind = _behind_relay(port)
    if behind == "blocked" and not _docker_desktop():
        return _firewall_help(name, RELAY_PORTS.get(port, port))
    if behind == "slow":
        return (
            f"Something is running on port {port} of this computer but didn't answer in time. "
            f"If {name} is still starting or busy, give it a minute, then try again."
        )
    if behind == "off":
        return (
            f"Nothing is running on port {port} of this computer. Start {name}, then try again. "
            "If it uses another port, change the address."
        )
    text = f"Couldn't reach {name} on this computer ({root}). Check that it's running."
    if _docker_desktop():
        return text
    again = "run the BawtHub installer again, then try again."
    if _on_windows():
        return f"{text} BawtHub on Windows can only use it on its usual port, {usual_port}. If it's running there, {again}"
    if port != usual_port:
        return f"{text}\n\nOn Linux, BawtHub finds it by itself only on its usual port, {usual_port}. {linux_step}"
    return (
        f"{text}\n\nIf it is, {again} That connects BawtHub to it. A firewall on this computer must also let "
        f"Docker's containers reach port {RELAY_PORTS[port]}.\n\nStill nothing? {linux_step}"
    )


class OllamaAdapter(ProviderAdapter):
    """Server-URL connection for a self-hosted Ollama."""

    id = "ollama"
    label = "Ollama"
    auth_methods = (AUTH_ENDPOINT,)
    # The chat-completions ``ollama`` path stays unowned (always assignable);
    # the agent path follows this connection's health (TASK-3052).
    access_path_keys = (AGENT_ACCESS_PATH_KEY,)

    def descriptor(self) -> dict[str, Any]:
        base = super().descriptor()
        base.update({
            "endpoint_label": "Server URL",
            "endpoint_default": server_url(self.config),
            "credential_label": "API key (optional)",
            "credential_help": "Only needed when the server sits behind a proxy that requires a bearer token.",
        })
        return base

    def api_key(self) -> str | None:
        record = self.store.load(self.id)
        if not record or record.status != STATUS_CONNECTED:
            return None
        return (record.secret or {}).get(_SECRET_FIELD) or None

    def connect_endpoint(self, url: str, api_key: str | None = None) -> ValidateResult:
        try:
            root = submitted_server_url(url)
        except OllamaUrlError as exc:
            return ValidateResult(ok=False, detail=str(exc))
        key = (api_key or "").strip() or None
        version, detail, unreachable = _probe(root, key, timeout=_PROBE_TIMEOUT)
        # In a container, localhost is the container; people mean their computer.
        asked = root
        for candidate in this_computer_roots(asked):
            if not unreachable:
                break
            root = candidate
            version, detail, unreachable = _probe(root, key, timeout=_PROBE_TIMEOUT)
        if unreachable and is_this_computer(asked):
            detail = same_computer_help("Ollama", asked, 11434, _LINUX_LISTEN_STEP)
        if version is None:
            return ValidateResult(ok=False, detail=detail)
        account = f"Ollama {version} · {root}"
        record = ConnectionRecord(
            provider=self.id,
            status=STATUS_CONNECTED,
            auth_method=AUTH_ENDPOINT,
            account=account,
            meta={"base_url": root, "version": version},
            secret={_SECRET_FIELD: key} if key else {},
        )
        engine = _catalog_engine(self.config)
        if engine is None:
            raise RuntimeError("Model catalog database unavailable")
        # The route and its bearer key must change together, including when
        # encryption or the credential upsert fails.
        with engine.begin() as conn:
            _write_path_url(conn, f"{root}/v1")
            self.store.save_in(conn, record)
        logger.info("Ollama server configured (%s)", account)
        clear_health_cache()
        return ValidateResult(ok=True, account=account)

    def disconnect(self) -> bool:
        """Forget the saved connection and key; the server URL stays in place.

        Clearing the URL would silently repoint every Ollama model at the
        ``OLLAMA_URL`` default, which on many installs is not a server at all.
        """
        clear_health_cache()
        return super().disconnect()

    def validate(self, record: ConnectionRecord) -> ValidateResult:
        root = server_url(self.config)
        version, detail = probe(root, (record.secret or {}).get(_SECRET_FIELD))
        if version is None:
            return ValidateResult(ok=False, detail=detail)
        return ValidateResult(ok=True, account=f"Ollama {version} · {root}")

    def probe_target(self) -> tuple[str, str | None] | None:
        """(server root, key) to check, or None when Ollama isn't configured."""
        record = self.store.load(self.id)
        connected = bool(record and record.status == STATUS_CONNECTED)
        # A URL saved on the route (by an earlier setup or this form) is a real
        # configuration even without a connection record, so check it.
        if not connected and not _stored_path_url(self.config):
            return None
        return server_url(self.config), (record.secret or {}).get(_SECRET_FIELD) if connected else None

    def health(self) -> dict[str, Any]:
        target = self.probe_target()
        if target is None:
            return health_block(HEALTH_UNCONFIGURED, detail=f"not configured; using {server_url(self.config)}")
        root, key = target
        version, detail, unreachable = _cached_health_probe(root, key)
        if version is None:
            # A server that's switched off isn't a credential problem (TASK-2104).
            if unreachable:
                return health_block(HEALTH_OFFLINE, detail=detail)
            return health_block(HEALTH_BROKEN, detail=detail, fix="reconnect")
        return health_block(HEALTH_OK, detail=f"Ollama {version} · {root}")


def resolve_api_key(config: Any) -> str | None:
    """Stored Ollama key for the request clients; None when none is configured."""
    try:
        return OllamaAdapter(config).api_key()
    except Exception as exc:  # noqa: BLE001 — a credential-store outage must not break keyless servers
        logger.debug("ollama key lookup failed: %s", exc)
        return None
