"""App facade for the bridge-owned workspace; frontend mounts stay read-only."""

from __future__ import annotations

import json
import logging
from urllib.parse import urlsplit

import httpx
from agent_bridge.shared_tls import shared_tls
from agent_bridge.workspace import CLONE_FAILURE_MESSAGES, CloneInput, WorkspaceError, clone_input
from fastapi import APIRouter, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse

from .. import bridge_gate
from ..dependencies import get_service
from ..request_body import capped_route

logger = logging.getLogger(__name__)

router = APIRouter(route_class=capped_route(4096, "Invalid clone request."))


def _bridge_url() -> str:
    # Env/config only (TASK-2369): this URL receives the broker token, so a
    # runtime setting would let a settings-API caller redirect it.
    url = getattr(get_service().config, "WORKSPACE_BRIDGE_URL", "")
    if not isinstance(url, str) or not url.strip():
        raise WorkspaceError(503, "Workspace bridge is not configured.", "bridge_unavailable")
    url = url.strip().rstrip("/")
    try:
        parsed = urlsplit(url)
        if (
            parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username or parsed.password or parsed.query or parsed.fragment
            or parsed.path not in {"", "/"} or not parsed.port and parsed.netloc.endswith(":")
        ):
            raise ValueError()
    except ValueError:
        raise WorkspaceError(503, "Workspace bridge configuration is invalid.", "bridge_unavailable") from None
    return url


def _bridge_failure_code(response: httpx.Response) -> str:
    """Only a known fixed code crosses from the bridge; its text never does."""
    try:
        code = response.json().get("code")
    except (ValueError, AttributeError):
        return "clone_failed"
    return code if code in CLONE_FAILURE_MESSAGES else "clone_failed"


def _error(status: int, message: str, code: str) -> JSONResponse:
    return JSONResponse({"detail": {"code": code, "message": message}}, status_code=status,
                        headers={"Cache-Control": "no-store"})


def _github_disconnected() -> bool:
    from ...providers.registry import get_adapter
    from ...providers.base import STATUS_CONNECTED
    adapter = get_adapter(get_service().config, "github")
    record = adapter.store.load("github") if adapter is not None else None
    return record is None or record.status != STATUS_CONNECTED


async def _proxy(method: str, item: CloneInput | None = None):
    try:
        url = await run_in_threadpool(_bridge_url)
        # Reuse the broker identity for app -> bridge on private networks.
        # Legacy tenants share the env secret; current bridges read its derived
        # replacement from the app-exported broker file.
        headers = bridge_gate.bridge_gates().outbound_headers(bridge_gate.BROKER)
        async with httpx.AsyncClient(verify=shared_tls(), timeout=125.0, follow_redirects=False) as client:
            response = await client.request(
                method, url + ("/workspace/clone" if item else "/workspace"),
                headers=headers,
                json={"url": item.url, "name": item.name, **({"branch": item.branch} if item.branch else {})} if item else None,
            )
        # Never pass through arbitrary bridge diagnostics (Git URLs may hold secrets).
        if response.status_code == 400:
            return _error(400, "Invalid repository URL, folder name or branch.", "invalid_clone")
        if response.status_code == 409:
            return _error(409, "That workspace folder already exists.", "folder_exists")
        if response.status_code == 504:
            return _error(504, "Clone timed out.", "clone_timeout")
        if response.status_code == 502:
            code = _bridge_failure_code(response)
            if (
                item and item.github and code in {"clone_failed", "clone_no_access"}
                and await run_in_threadpool(_github_disconnected)
            ):
                return _error(503, "Connect GitHub in Providers before cloning private repositories.", "github_not_connected")
            return _error(502, CLONE_FAILURE_MESSAGES[code], code)
        if response.status_code != 200:
            return _error(503, "Workspace bridge is unavailable.", "bridge_unavailable")
        result = response.json()
        if not isinstance(result, dict):
            raise ValueError()
        if item:
            if result.get("path") != item.name or result.get("name") != item.name:
                raise ValueError()
            result = {"name": item.name, "path": item.name, **({"branch": item.branch} if item.branch else {})}
        elif not isinstance(result.get("entries"), list):
            raise ValueError()
        return JSONResponse(result, headers={"Cache-Control": "no-store"})
    except WorkspaceError as exc:
        return _error(exc.status, exc.detail, exc.code)
    except httpx.TimeoutException:
        return _error(504, "Workspace request timed out. Check folders before retrying.", "clone_timeout")
    except Exception as exc:
        # Class and route only: the URL, response body and headers may carry secrets.
        logger.warning(
            "Workspace bridge %s %s failed: %s",
            method,
            "clone" if item else "list",
            type(exc).__name__,
        )
        return _error(503, "Workspace bridge is unavailable.", "bridge_unavailable")


@router.get("/v1/workspace")
async def workspace_list():
    return await _proxy("GET")


@router.post("/v1/workspace/clone")
async def workspace_clone(request: Request):
    try:
        item = clone_input(json.loads(await request.body()))
    except WorkspaceError as exc:
        return _error(exc.status, exc.detail, exc.code)
    except (HTTPException, ValueError, UnicodeError):
        return _error(400, "Invalid clone request.", "invalid_clone")
    return await _proxy("POST", item)
