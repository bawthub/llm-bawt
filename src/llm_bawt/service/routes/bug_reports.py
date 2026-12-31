"""Reviewing the bug reports people sent (TASK-4919): ``/v1/admin/bug-reports``.

BawtHub's server is the only caller, for an admin. No bot turn is let in (``bot_admin_access.RULES``
doesn't list these routes): a report is a stranger's text and must not reach a bot that has tools.
"""
from __future__ import annotations

from typing import Annotated, Literal

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException, Path, Request
from pydantic import BaseModel, ConfigDict, Field
from starlette.concurrency import run_in_threadpool

from ...bug_reports import service, store
from ...utils.db import get_shared_engine
from .. import state_events
from ..dependencies import get_service
from ..jobs.bug_reports import run_once
from .service_auth import NO_STORE, read_body, require_service_token

router = APIRouter(prefix="/v1/admin/bug-reports", dependencies=[Depends(require_service_token)], tags=["Admin"])
Bug = Annotated[str, Path(pattern=r"^b_[0-9a-f]{12}$")]
_STATUS = {"not_connected": 409, "invalid": 400, "not_found": 404, "rejected": 502, "unreachable": 502}


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ConnectionWrite(_Body):
    url: str = Field(max_length=300)
    token: str = Field(max_length=600)


class IntakeWrite(_Body):
    open: bool


class BugWrite(_Body):
    """Only what changes."""
    state: Literal["new", "reproduced", "planned", "fixed", "closed"] | None = None
    fixed_in: str | None = Field(default=None, pattern=r"^[0-9A-Za-z][0-9A-Za-z.+-]{0,39}$")
    note: str | None = Field(default=None, max_length=4000)
    task_ref: str | None = Field(default=None, pattern=r"^TASK-[0-9]{1,9}$")
    junk: bool | None = None


class BlockWrite(_Body):
    receipt: str = Field(max_length=32)


class UnblockWrite(_Body):
    marks: list[Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]] = Field(min_length=1, max_length=200)


def _engine():
    return get_shared_engine(get_service().config)


def _moved() -> None:
    state_events.mark(get_service(), state_events.BUG_REPORTS)


async def _service(work):
    """A change made at the service, shown in every open window."""
    try:
        done = await run_in_threadpool(work)
    except service.ServiceError as error:
        raise HTTPException(_STATUS[error.code], error.code, headers=NO_STORE) from None
    _moved()
    return done


@router.get("")
async def overview() -> dict:
    """The bugs, and how the service that takes the reports is doing. ``problem`` says why it can't be read."""
    engine = _engine()

    def read() -> dict:
        where = service.connection(engine)
        with engine.connect() as conn:
            shown = {"connected": where is not None, "url": where.url if where else service.DEFAULT_URL,
                     "bugs": store.listing(conn), "intake": None, "problem": None}
        if where:
            try:
                shown["intake"] = service.call(where, "GET", "/status")
            except service.ServiceError as error:
                shown["problem"] = error.code
        return shown

    return await run_in_threadpool(read)


@router.get("/bugs/{bug_id}")
async def bug(bug_id: Bug) -> dict:
    engine = _engine()

    def read() -> list[dict]:
        with engine.connect() as conn:
            return store.reports(conn, bug_id)

    found = await run_in_threadpool(read)
    if not found:
        raise HTTPException(404, "not_found", headers=NO_STORE)
    return {"reports": found}


@router.patch("/bugs/{bug_id}")
async def change(bug_id: Bug, request: Request) -> dict:
    values = (await read_body(request, BugWrite)).model_dump(exclude_unset=True)
    if not values or any(values.get(name, "") is None for name in ("state", "junk")):
        raise HTTPException(422, "nothing_to_change", headers=NO_STORE)
    engine = _engine()

    def write() -> bool:
        with engine.begin() as conn:
            return store.change(conn, bug_id, values)

    if not await run_in_threadpool(write):
        raise HTTPException(404, "not_found", headers=NO_STORE)
    _moved()
    return {"ok": True}


@router.put("/connection")
async def connect(request: Request, after: BackgroundTasks) -> dict:
    body, engine = await read_body(request, ConnectionWrite), _engine()
    await _service(lambda: service.connect(engine, body.url, body.token))
    after.add_task(run_once, engine, moved=_moved)
    return {"ok": True}


@router.put("/open")
async def intake(request: Request) -> dict:
    body, engine = await read_body(request, IntakeWrite), _engine()
    return await _service(lambda: service.call(service.connected(engine), "PUT", "/open", {"open": body.open}))


@router.post("/block")
async def block(request: Request) -> dict:
    body, engine = await read_body(request, BlockWrite), _engine()
    return await _service(lambda: service.call(service.connected(engine), "POST", "/blocks", {"receipt": body.receipt}))


@router.post("/unblock")
async def unblock(request: Request) -> dict:
    body, engine = await read_body(request, UnblockWrite), _engine()
    return await _service(lambda: service.call(service.connected(engine), "POST", "/unblock", {"marks": body.marks}))
