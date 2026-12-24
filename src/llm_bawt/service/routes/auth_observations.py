"""API login checks: what they saw, and switching them on or off.

GET /v1/admin/auth-observations: the API-auth log phase's caller counts (TASK-2380).

Rows are ``{"key": [kind, who..., method, route], "count", "first", "last"}``,
bounded and aged by the middleware's ``Observations``. Service bearer only;
nothing here holds a key.

PUT /v1/admin/api-auth is the only API that changes the login checks (TASK-3999):
the general settings API refuses these keys, because a bot can call it.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, ConfigDict
from starlette.concurrency import run_in_threadpool
from starlette.responses import JSONResponse

from llm_bawt.api_auth import mcp, wiring

from .service_auth import NO_STORE, read_body, require_service_token

router = APIRouter(prefix="/v1/admin", dependencies=[Depends(require_service_token)],
                   tags=["admin"])


def _mcp_server_url() -> str | None:
    try:
        from ..dependencies import get_service

        return get_service().config.MCP_SERVER_URL or None
    except Exception:  # noqa: BLE001 - no service: report this process's view
        return None


@router.get("/auth-observations")
async def get_auth_observations() -> JSONResponse:
    # TASK-2381: the MCP server (:8001) has its own mode and counts, usually in
    # its own process, so they come from that server.
    mcp_view = await mcp.fetch_observations(_mcp_server_url())
    return JSONResponse({"mode": wiring.RESOLVER.mode(), "rows": wiring.OBSERVATIONS.snapshot(),
                         "mcp": mcp_view},
                        headers=NO_STORE)


class ApiAuthWrite(BaseModel):
    """The login-check settings to change; ``null`` returns one to its env default."""

    model_config = ConfigDict(extra="forbid", strict=True)
    api_auth_mode: Literal["off", "log", "enforce"] | None = None
    mcp_auth_mode: Literal["off", "log", "enforce"] | None = None
    api_auth_denylist: list[str] | None = None


@router.put("/api-auth")
async def put_api_auth(request: Request) -> JSONResponse:
    body = await read_body(request, ApiAuthWrite)
    changes = body.model_dump(include=body.model_fields_set)
    if not changes:
        raise HTTPException(422, "nothing to change", headers=NO_STORE)
    store = wiring.SETTINGS.store
    if store is None or store.engine is None:
        raise HTTPException(503, "Runtime settings DB unavailable", headers=NO_STORE)

    def _save() -> None:
        store.set_values([("global", "*", key, value) for key, value in changes.items() if value is not None])
        for key in (key for key, value in changes.items() if value is None):
            store.delete_value("global", "*", key)

    await run_in_threadpool(_save)
    return JSONResponse({"saved": changes}, headers=NO_STORE)
