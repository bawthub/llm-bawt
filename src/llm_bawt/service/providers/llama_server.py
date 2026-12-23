"""Running llama.cpp server connection (TASK-3847).

Like Ollama, "connecting" means pointing BawtHub at a server the user already
runs. ``llama-server`` speaks Anthropic Messages itself, and chat bots, agents
and background jobs can all use that surface, so one access path serves them.

A server started with ``--api-key`` is refused: the agent proxy has no way to
carry a per-connection key to a local server.
"""

from __future__ import annotations

import ipaddress
import logging
import re
import socket
import threading
import time
from typing import Any
from urllib.parse import urlsplit

import httpx

from . import ollama as _local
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

ACCESS_PATH_KEY = "llama-server"
DEFAULT_URL = "http://localhost:8080"
_CONNECT_TIMEOUT = 5.0
_HEALTH_TIMEOUT = 2.0
# Kept fresh by the background recheck, like Ollama's (TASK-3902).
_HEALTH_CACHE_SECONDS = _local._HEALTH_CACHE_SECONDS
_health_cache: dict[str, tuple[float, str | None, bool]] = {}
_health_cache_lock = threading.Lock()


def clear_health_cache() -> None:
    with _health_cache_lock:
        _health_cache.clear()


def _probe_and_store(root: str) -> tuple[float, str | None, bool]:
    problem, unreachable = _probe(root, timeout=_HEALTH_TIMEOUT)
    hit = (time.monotonic(), problem, unreachable)
    with _health_cache_lock:
        _health_cache[root] = hit
    return hit


def recheck_reachability(config: Any) -> bool:
    """Probe the connected server now (bypassing the cache); False when unconfigured."""
    root = LlamaServerAdapter(config).server_root()
    if root is None:
        return False
    _probe_and_store(root)
    return True


def _is_llama_server(response: httpx.Response, payload: Any) -> bool:
    if "llama.cpp" in response.headers.get("server", "").lower():
        return True
    rows = payload.get("data") if isinstance(payload, dict) else None
    return isinstance(rows, list) and any(
        isinstance(row, dict) and row.get("owned_by") == "llamacpp" for row in rows
    )


def _probe(root: str, *, timeout: float) -> tuple[str | None, bool]:
    """``(problem, unreachable)``; no problem means bots can use the server."""
    try:
        listed = httpx.get(f"{root}/v1/models", timeout=timeout)
        if listed.status_code in (401, 403):
            return (
                "BawtHub can't send an API key to llama.cpp yet. Keep this server protected. "
                "Use a private server that doesn't require a key or choose another provider.", False,
            )
        if listed.status_code == 503:
            return f"llama.cpp at {root} is still loading its model. Try again in a moment.", False
        if listed.is_error:
            return f"{root} answered HTTP {listed.status_code}, so it doesn't look like a llama.cpp server", False
        try:
            payload = listed.json()
        except ValueError:
            payload = None
        if not _is_llama_server(listed, payload):
            return f"{root} answered, but not like a llama.cpp server", False
        # An empty request is refused by a server that has the route.
        messages = httpx.post(f"{root}/v1/messages/count_tokens", json={}, timeout=timeout)
    except (httpx.TimeoutException, httpx.NetworkError) as exc:
        return f"Couldn't reach llama.cpp at {root} ({type(exc).__name__})", True
    except httpx.HTTPError as exc:
        return f"Couldn't reach llama.cpp at {root} ({type(exc).__name__})", False
    if messages.status_code in (404, 405):
        return f"The llama.cpp server at {root} is too old for BawtHub. Update llama.cpp, then try again.", False
    return None, False


def _container_gateway() -> str | None:
    """This computer's address on Docker's private network, or None if unsure.

    A server listening only there is reachable by containers on this computer,
    not by other devices.
    """
    try:
        address = ipaddress.ip_address(socket.gethostbyname(_local.HOST_ALIAS))
    except (OSError, ValueError):
        return None
    # Docker's default range is the private block under 172; home networks rarely use it.
    return str(address) if address.is_private and address.packed[0] == 172 else None


def _same_computer_help(root: str) -> str:
    """What to do when llama.cpp on this computer didn't answer."""
    text = f"Couldn't reach llama.cpp on this computer ({root}). Check that llama-server is running."
    if _local._docker_desktop():
        return text
    gateway = _container_gateway()
    if gateway is None:
        return f"{text} It must also accept connections from BawtHub's containers. Keep it closed to other devices."
    return (
        f"{text} On Linux, BawtHub's containers can't reach it until you change where it listens.\n\n"
        "The setting below lets only this computer and its containers use it, not other devices on your "
        "network. Add it to your llama-server command, restart it, then select Save again:\n\n"
        f"--host {gateway}"
    )


def _stored_url(config: Any) -> str | None:
    row = _local._access_row(config, ACCESS_PATH_KEY)
    return str(row[0]).strip() or None if row and row[0] else None


def _write_url(conn: Any, root: str) -> None:
    from sqlalchemy import text  # noqa: PLC0415

    updated = conn.execute(
        text("UPDATE access_paths SET base_url = :url, updated_at = CURRENT_TIMESTAMP WHERE key = :key"),
        {"url": root, "key": ACCESS_PATH_KEY},
    ).rowcount
    if updated != 1:
        raise RuntimeError("The llama-server access path is missing from the model catalog")


def _model_name(raw: str) -> str:
    """A server started with ``-m`` names its model by file path; show the file.

    Such a server has one model and answers to any name.
    """
    return re.split(r"[\\/]", raw)[-1] if re.match(r"^(?:[\\/.~]|[A-Za-z]:[\\/])", raw) else raw


def list_models(root: str) -> list[dict[str, Any]]:
    """The server's chat models with the context window it really serves."""
    response = httpx.get(f"{root}/v1/models", timeout=10.0)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("data") if isinstance(payload, dict) else None
    if not isinstance(data, list):
        raise ValueError("invalid model list")
    rows = [row for row in data if isinstance(row, dict) and row.get("id")]
    # /props has the window of one conversation; the list may give the total.
    served = _served_window(root) if len(rows) == 1 else None
    models = []
    for row in rows:
        meta = row.get("meta") if isinstance(row.get("meta"), dict) else {}
        window = served or meta.get("n_ctx")
        models.append({
            "id": _model_name(str(row["id"])),
            "description": "",
            "context_length": window if isinstance(window, int) and window > 0 else None,
        })
    return models


def _served_window(root: str) -> int | None:
    try:
        response = httpx.get(f"{root}/props", timeout=5.0)
        window = response.json()["default_generation_settings"]["n_ctx"] if response.is_success else None
    except (httpx.HTTPError, ValueError, KeyError, TypeError):
        return None
    return window if isinstance(window, int) and window > 0 else None


class LlamaServerAdapter(ProviderAdapter):
    """Server-URL connection for a llama.cpp server the user runs."""

    id = "llama-server"
    label = "llama.cpp server"
    auth_methods = (_local.AUTH_ENDPOINT,)
    access_path_keys = (ACCESS_PATH_KEY,)

    def descriptor(self) -> dict[str, Any]:
        base = super().descriptor()
        base.update({
            "endpoint_label": "Server URL",
            "endpoint_default": _stored_url(self.config) or DEFAULT_URL,
            "endpoint_key": False,
            "endpoint_help": "Connect a server you already run. API keys aren't supported yet.",
        })
        return base

    def connect_endpoint(self, url: str, api_key: str | None = None) -> ValidateResult:
        try:
            root = _local.normalize_server_url(url)
        except _local.OllamaUrlError as exc:
            return ValidateResult(ok=False, detail=str(exc).replace("11434", "8080"))
        problem, unreachable = _probe(root, timeout=_CONNECT_TIMEOUT)
        # In a container, localhost is the container; people mean their computer.
        host_root = _local._host_root(root) if unreachable else None
        if host_root:
            problem, unreachable = _probe(host_root, timeout=_CONNECT_TIMEOUT)
            if unreachable:
                problem = _same_computer_help(root)
            root = host_root
        elif unreachable and urlsplit(root).hostname == _local.HOST_ALIAS:
            problem = _same_computer_help(root)
        if problem:
            return ValidateResult(ok=False, detail=problem)
        account = f"llama.cpp · {root}"
        engine = _local._catalog_engine(self.config)
        if engine is None:
            raise RuntimeError("Model catalog database unavailable")
        with engine.begin() as conn:
            _write_url(conn, root)
            self.store.save_in(conn, ConnectionRecord(
                provider=self.id, status=STATUS_CONNECTED, auth_method=_local.AUTH_ENDPOINT,
                account=account, meta={"base_url": root}, secret={},
            ))
        logger.info("llama.cpp server configured (%s)", account)
        clear_health_cache()
        return ValidateResult(ok=True, account=account)

    def disconnect(self) -> bool:
        clear_health_cache()
        return super().disconnect()

    def _root(self, record: ConnectionRecord | None) -> str | None:
        if not record or record.status != STATUS_CONNECTED:
            return None
        return _stored_url(self.config)

    def validate(self, record: ConnectionRecord) -> ValidateResult:
        root = self._root(record)
        if root is None:
            return ValidateResult(ok=False, detail="llama.cpp is not connected")
        problem, _unreachable = _probe(root, timeout=_CONNECT_TIMEOUT)
        if problem:
            return ValidateResult(ok=False, detail=problem)
        return ValidateResult(ok=True, account=f"llama.cpp · {root}")

    def health(self) -> dict[str, Any]:
        root = self._root(self.store.load(self.id))
        if root is None:
            return health_block(HEALTH_UNCONFIGURED, detail="not configured")
        now = time.monotonic()
        with _health_cache_lock:
            hit = _health_cache.get(root)
        if hit is None or now - hit[0] >= _HEALTH_CACHE_SECONDS:
            hit = _probe_and_store(root)
        _checked, problem, unreachable = hit
        if problem is None:
            return health_block(HEALTH_OK, detail=f"llama.cpp · {root}")
        if unreachable:
            return health_block(HEALTH_OFFLINE, detail=problem)
        return health_block(HEALTH_BROKEN, detail=problem, fix="reconnect")

    def server_root(self) -> str | None:
        """The connected server, or None."""
        return self._root(self.store.load(self.id))
