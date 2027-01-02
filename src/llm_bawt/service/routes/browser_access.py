"""Turn bots' use of the user's own, signed-in browser on or off (TASK-5218).

``GET /v1/admin/browser-access?actor=`` answers ``{connected, allowed}``: whether that
person has a browser connected here, and its switch as the computer itself reports it,
``null`` when it doesn't answer. ``PUT`` sets ``{actor, allowed}``. Off ends the turn a bot
has there. Their open windows get the new state as ``browser_access_changed``.

The computer keeps the switch, so this stores nothing. BawtHub's service bearer alone
opens it, as for computer access, so no bot turn can.
"""
from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, StringConstraints
from starlette.responses import JSONResponse

from ...integrations.web_browse import BrowseError, SignedInBrowser
from ..dependencies import get_service
from .computer_access import require_person
from .service_auth import NO_STORE, read_body

router = APIRouter(prefix="/v1/admin/browser-access", tags=["Admin"], dependencies=[Depends(require_person)])

Actor = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]


class BrowserAccessWrite(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    actor: Actor
    allowed: bool


@router.get("")
async def get_browser_access(actor: Annotated[Actor, Query()]) -> JSONResponse:
    browser = SignedInBrowser("", actor)
    state: dict[str, Any] = {"connected": browser.connected, "allowed": None}
    if browser.connected:
        try:
            state["allowed"] = await browser.switch()
        except BrowseError:
            pass  # said as null
    return JSONResponse(state, headers=NO_STORE)


@router.put("")
async def put_browser_access(request: Request) -> JSONResponse:
    body = await read_body(request, BrowserAccessWrite)
    browser = SignedInBrowser("", body.actor)
    if not browser.connected:
        raise HTTPException(404, "no browser connected", headers=NO_STORE)
    try:
        state = {"connected": True, "allowed": await browser.switch(body.allowed)}
    except BrowseError:
        raise HTTPException(503, "browser_not_answering", headers=NO_STORE) from None
    subscriber = getattr(get_service(), "_redis_subscriber", None)
    if subscriber is not None:
        await subscriber.publish_user_rows_event(body.actor, {"_type": "browser_access_changed", "access": state})
    return JSONResponse(state, headers=NO_STORE)
