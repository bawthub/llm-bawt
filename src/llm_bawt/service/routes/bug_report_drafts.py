"""The popup for a bug report a bot drafted (TASK-4919): ``/v1/bug-reports/{receipt}``.

Behind BawtHub's service bearer, which no bot has, and only for the person the draft was written for:
nothing leaves this install without their own Send.
"""
from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Path, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from ...agent_backends.installation_context import installation_origin
from ...bug_reports import clean, drafts, service
from ...utils.db import get_shared_engine
from ..dependencies import get_service
from .service_auth import NO_STORE, WEB_USER_HEADER, read_body, require_service_token

router = APIRouter(prefix="/v1/bug-reports", dependencies=[Depends(require_service_token)], tags=["Bug reports"])
Receipt = Annotated[str, Path(pattern=r"^r_[A-Za-z0-9_-]{22}$")]
#: The service's own refusals (``closed``, ``blocked``, ``daily_limit``...) are answered as 502.
_STATUS = {"not_found": 404, "invalid": 400, "missing": 400, "too_long": 400, "cleaned": 409,
           "already_sent": 409, "already_unsure": 409, "already_tried": 409}


class SendWrite(BaseModel):
    """The report's text, byte for byte as the popup shows it."""
    model_config = ConfigDict(extra="forbid")
    body: str = Field(max_length=drafts.MAX_BYTES * 2)


def _person(request: Request) -> str:
    named = request.headers.getlist(WEB_USER_HEADER)
    if len(named) != 1 or not named[0].strip():
        raise HTTPException(403, "person_required", headers=NO_STORE)
    return named[0].strip()


def _engine():
    return get_shared_engine(get_service().config)


async def _run(work):
    try:
        return await run_in_threadpool(work)
    except drafts.DraftError as error:
        raise HTTPException(_STATUS.get(error.code, 502), {"code": error.code, **error.more}, headers=NO_STORE) from None


def _shown(engine, row: dict) -> dict:
    return {**{name: row[name] for name in ("receipt", "bot_id", "state", *clean.LIMITS, "sent_body", "known_state", "fixed_in")},
            "url": f"{service.DEFAULT_URL}/v1/reports", "headers": service.headers(engine)}


@router.get("/{receipt}")
async def report(receipt: Receipt, request: Request) -> dict:
    user, engine = _person(request), _engine()
    return await _run(lambda: _shown(engine, drafts.settled(engine, receipt, user)))


@router.post("/{receipt}/send")
async def send(receipt: Receipt, request: Request) -> dict:
    user, engine = _person(request), _engine()
    body = (await read_body(request, SendWrite)).body

    def work() -> dict:
        with engine.connect() as conn:
            cleaner = clean.cleaner(conn, installation_origin())
        try:
            return {"state": drafts.send(engine, cleaner, receipt, user, body)}
        finally:
            drafts.announce(engine, receipt)

    return await _run(work)


@router.post("/{receipt}/decline")
async def decline(receipt: Receipt, request: Request) -> dict:
    user, engine = _person(request), _engine()

    def work() -> dict:
        with engine.begin() as conn:
            drafts.decline(conn, receipt, user)
        drafts.announce(engine, receipt)
        return {"state": "declined"}

    return await _run(work)
