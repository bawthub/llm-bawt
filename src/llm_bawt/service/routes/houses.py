"""A bot's own house tenancy (TASK-2118): ``/v1/houses/self``.

* ``GET  /v1/houses/self``          houses, their live harnesses and tenants
* ``POST /v1/houses/self/move-in``  ``{"house": "h1"}`` or ``{}`` for any free one
  and, when the bot's house changed, one queued turn that carries on in it
  (:mod:`...delivery.house_continuation`); the result then says ``end_turn: true``
  ``"pin": true`` also pins it, including a house the bot already lives in
* ``POST /v1/houses/self/pin``      ``{"pinned": true|false}`` on the caller's own house
* ``POST /v1/houses/self/move-out`` vacate the caller's own house

The caller is the bot in the signed turn capability
(``X-LLM-Bawt-Task-Turn-Context``, forwarded by the ``self_house`` MCP tool);
nothing in the request names a bot. Rules live in :mod:`llm_bawt.houses.tenancy`.
A refusal is ``{"detail": {"code", "message", ...}}``.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ...houses import tenancy as house_tenancy
from ...task_turn_context import (TASK_TURN_CONTEXT_HEADER, TaskTurnContext, TaskTurnContextError,
                                  open_task_turn_context)
from ..dependencies import get_bot_profile_store, get_service
from .service_auth import NO_STORE, read_body
from ...redis_clients import connect

logger = logging.getLogger(__name__)
router = APIRouter(tags=["System"])


class MoveIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    house: str | None = Field(default=None, max_length=64)
    pin: bool = False


class Pin(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pinned: bool


def _turn(request: Request) -> TaskTurnContext:
    try:
        return open_task_turn_context(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    except TaskTurnContextError as exc:
        raise HTTPException(403, {"code": "unauthorized", "message": str(exc)},
                            headers=NO_STORE) from exc


def _caller(request: Request) -> str:
    return _turn(request).bot_id.strip().lower()


def _state() -> house_tenancy.HouseState:
    """Read live routing state; an unreadable Redis refuses (503), never guesses."""

    client = connect(get_service().config.REDIS_URL)
    from ...houses.pool_config import configured_pool

    try:
        return house_tenancy.read_house_state(client, configured_pool())
    finally:
        client.close()


async def _run(fn, *args) -> Any:
    try:
        return await asyncio.to_thread(fn, *args)
    except house_tenancy.HouseMoveRefused as refused:
        # The tenants an idle release moved out stay out of the caller's reply: one may be private.
        released = refused.extra.pop("released", [])
        if refused.extra.get("recycle"):
            await asyncio.to_thread(_recycle, refused.extra["recycle"], released)
        raise HTTPException(refused.status_code, refused.detail(), headers=NO_STORE) from refused
    except HTTPException:
        raise
    except Exception as exc:
        from ...bot_profile_changes import ProfileWriteConflict

        if isinstance(exc, ProfileWriteConflict):
            raise HTTPException(409, {"code": "profile_changed",
                                      "message": "your profile changed meanwhile; list and retry"},
                                headers=NO_STORE) from exc
        logger.exception("house self-move failed")
        raise HTTPException(503, {"code": "unavailable",
                                  "message": "house state is unavailable; nothing was changed"},
                            headers=NO_STORE) from exc


def _recycle(houses: list[str], released: list[str]) -> None:
    """Restart an empty house on older code (TASK-3069) or one just taken from idle
    tenants (TASK-5143); the refused bot retries once it is back."""
    from ...houses import lease as house_lease

    for slug in released:
        house_lease._refresh_bot(get_service(), None, slug)
    for house in houses:
        house_lease.request_recycle(get_service().config, house)


def _store():
    return get_bot_profile_store(get_service().config)


def _after_move(slug: str, result: house_tenancy.MoveResult) -> None:
    """Make the move authoritative for the next turn; recycle an emptied house."""
    from ...houses import lease as house_lease

    service = get_service()
    house_lease._refresh_bot(service, None, slug)
    if result.vacated and result.vacated_empty:
        house_lease.request_recycle(service.config, result.vacated)


def _continue_in_house(context: TaskTurnContext, house: str) -> bool:
    """Queue the turn that carries on inside ``house``; False when none was queued."""
    from ...delivery.house_continuation import enqueue

    return enqueue(get_service().dispatcher, context, house) is not None


def _previews(houses: list[str]) -> dict[str, dict[str, Any]]:
    """Each house's preview URL and what it serves now (TASK-2175).

    ``preview_host`` comes from the pool file (house ids and preview hosts need
    not share a number); ``preview`` is the published value (branch, commit,
    up), null when none runs, ``"unknown"`` when Redis can't be read.
    """

    from ...houses.pool_config import configured_pool
    from ...houses.watcher import parse_preview

    hosts = {h["id"]: h["preview_host"] for h in configured_pool() or []}
    out = {house: {"preview_host": hosts.get(house), "preview": "unknown"} for house in houses}
    try:
        client = connect(get_service().config.REDIS_URL)
        try:
            for house in houses:
                out[house]["preview"] = parse_preview(client.get(f"agent:house:{house}:preview"))
        finally:
            client.close()
    except Exception:
        logger.warning("house preview read failed", exc_info=True)
    return out


async def _with_previews(houses: list[str]) -> dict[str, dict[str, Any]]:
    try:
        return await asyncio.to_thread(_previews, houses)
    except Exception:
        logger.warning("house preview hosts unavailable", exc_info=True)
        return {}


@router.get("/v1/houses/self")
async def list_houses(request: Request):
    slug = _caller(request)
    listing = await _run(house_tenancy.list_houses, _store(), slug, _state)
    previews = await _with_previews([row["house"] for row in listing["houses"]])
    for row in listing["houses"]:
        row.update(previews.get(row["house"], {}))
    return listing


@router.post("/v1/houses/self/move-in")
async def move_in(request: Request):
    context = _turn(request)
    slug = context.bot_id.strip().lower()
    body = await read_body(request, MoveIn)
    result = await _run(house_tenancy.move_in, _store(), slug, body.house, _state, body.pin)
    if result.changed or result.pin_changed:
        await asyncio.to_thread(_after_move, slug, result)
    out = result.as_dict()
    if result.changed and await asyncio.to_thread(_continue_in_house, context, result.house):
        out.update(house_tenancy.continues_in(result.house))
    if result.house:
        out.update((await _with_previews([result.house])).get(result.house, {}))
    return out


@router.post("/v1/houses/self/pin")
async def set_pin(request: Request):
    slug = _caller(request)
    body = await read_body(request, Pin)
    result = await _run(house_tenancy.set_pin, _store(), slug, body.pinned)
    if result.pin_changed:
        await asyncio.to_thread(_after_move, slug, result)
    return result.as_dict()


@router.post("/v1/houses/self/move-out")
async def move_out(request: Request):
    slug = _caller(request)
    result = await _run(house_tenancy.move_out, _store(), slug)
    if result.changed:
        await asyncio.to_thread(_after_move, slug, result)
    return result.as_dict()
