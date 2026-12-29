"""The user sees and answers a page a bot handed to them (TASK-4620).

``GET /{id}/live`` streams the page while a window shows it: ``state`` first and when
it ends, ``view`` with each new picture. ``POST /{id}/input`` passes on what the user
did; ``POST /{id}/end`` is Done or Cancel. Only the person whose bot asked, only until
it ends: anyone else, and any id that isn't one, gets the same 404.

BawtHub's service bearer alone opens these, as for computer access, so no bot turn can.
"""
from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from starlette.responses import JSONResponse, StreamingResponse

from ...approvals import page_handoff as relay
from ...redis_clients import connect_async, redis_url
from .computer_access import require_person
from .service_auth import NO_STORE, read_body

router = APIRouter(prefix="/v1/admin/page-handoffs", tags=["Admin"], dependencies=[Depends(require_person)])

Actor = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=100)]
#: A window that stays says so this often; the page's pictures stop without it.
WATCH_SECONDS = 5.0


class PageInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: Actor
    events: Annotated[list[relay.Input], Field(min_length=1, max_length=200)]


class PageEnd(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: Actor
    state: Literal["done", "cancelled"]


def _redis():
    url = redis_url()
    if not url:
        raise HTTPException(503, "live events unavailable", headers=NO_STORE)
    return connect_async(url, read_timeout=None)


async def _theirs(client, handoff_id: str, actor: str) -> dict[str, str]:
    record = await relay.read(client, handoff_id) if relay.valid_id(handoff_id) else None
    if record is None or record["user"] != actor:
        raise HTTPException(404, "not found", headers=NO_STORE)
    return record


async def _pass_on(handoff_id: str, actor: str, message: dict) -> JSONResponse:
    client = _redis()
    try:
        record = await _theirs(client, handoff_id, actor)
        if relay.state_of(record) != relay.WAITING or time.time() > int(record["until"]):
            raise HTTPException(410, "this page is over", headers=NO_STORE)
        if not await relay.send(client, handoff_id, message):
            raise HTTPException(410, "this page is over", headers=NO_STORE)
    finally:
        await client.aclose()
    return JSONResponse({"ok": True}, headers=NO_STORE)


@router.post("/{handoff_id}/input")
async def send_input(handoff_id: str, request: Request) -> JSONResponse:
    body = await read_body(request, PageInput)
    return await _pass_on(handoff_id, body.actor, {
        "type": "input", "events": [event.model_dump(exclude_none=True) for event in body.events]})


@router.post("/{handoff_id}/end")
async def end_page(handoff_id: str, request: Request) -> JSONResponse:
    body = await read_body(request, PageEnd)
    return await _pass_on(handoff_id, body.actor, {"type": "end", "state": body.state})


def _line(message: str) -> str:
    return f"data: {message}\n\n"


async def _live(client, channel, handoff_id: str, record: dict[str, str]) -> AsyncIterator[str]:
    """What the page's process publishes, while telling it that someone watches."""
    try:
        state, new = relay.state_of(record), True
        yield _line(json.dumps({"type": "state", "state": state}))
        while state == relay.WAITING:
            if not await relay.send(client, handoff_id, {"type": "watch", "new": new}):
                break  # it is over, and the channel holds how
            new, said = False, time.monotonic()
            while (left := WATCH_SECONDS - (time.monotonic() - said)) > 0:
                got = await channel.get_message(ignore_subscribe_messages=True, timeout=left)
                if got:
                    yield _line(got["data"])
                    if json.loads(got["data"])["type"] == "state":
                        return
            yield ": still here\n\n"
        while state == relay.WAITING and (got := await channel.get_message(timeout=1.0)):
            if got["type"] == "message":
                yield _line(got["data"])
    finally:
        await asyncio.shield(_close(channel, client))


async def _close(*open_: object) -> None:
    for each in open_:
        await each.aclose()


@router.get("/{handoff_id}/live")
async def live_page(handoff_id: str, actor: Annotated[Actor, Query()]) -> StreamingResponse:
    client = _redis()
    channel = client.pubsub()
    try:
        await _theirs(client, handoff_id, actor)
        await channel.subscribe(relay.view_channel(handoff_id))
        record = await _theirs(client, handoff_id, actor)  # as it is now that no change can be missed
    except BaseException:
        await _close(channel, client)
        raise
    return StreamingResponse(_live(client, channel, handoff_id, record), media_type="text/event-stream",
                             headers={**NO_STORE, "X-Accel-Buffering": "no"})
