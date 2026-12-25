"""Always-ready tools (TASK-4143): one bot's list, the tags' lists and the defaults.

One bot (its default and tag lists plus its own changes):

* ``GET    /v1/bots/{slug}/ready-tools``: every listed tool, its plain name and where it comes from.
* ``PATCH  /v1/bots/{slug}/ready-tools``: ``{add, remove, switch_off, switch_on}``.
* ``DELETE /v1/bots/{slug}/ready-tools``: drop the bot's own changes.
* ``GET    /v1/bots/{slug}/tools``: what it can have ready, by server, asked live.

Lists that reach several bots, where ``{list}`` is ``tags/<tag>``,
``defaults/chat`` or ``defaults/claude``:

* ``GET    /v1/ready-tools``: all of them.
* ``PUT    /v1/ready-tools/{list}``: replace one, ``{"tools": [...]}``.
* ``PATCH  /v1/ready-tools/{list}``: ``{add, remove}``.
* ``DELETE /v1/ready-tools/{list}``: empty a tag's list, or restore a default.
* ``GET    /v1/ready-tools/{list}/tools``: what it can hold, by server, asked live.

A bot gives another bot a tool with
``bh api patch /v1/bots/<slug>/ready-tools add:='["web_search"]'``.
"""
from __future__ import annotations

import asyncio
from collections.abc import Callable
from typing import Any, Literal

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field

from ...working_memory.policy import fleet_reader_refused
from ..dependencies import get_bot_profile_store, get_service
from ..ready_tools_admin import NoSuchTarget, ReadyToolsAdmin, ReadyToolsError, Target
from . import settings as profile_routes

router = APIRouter(tags=["Bots"])

ListKind = Literal["tags", "defaults"]


class _Body(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _names() -> Any:
    return Field(default_factory=list, max_length=100)


class BotChange(_Body):
    add: list[str] = _names()
    remove: list[str] = _names()
    switch_off: list[str] = _names()
    switch_on: list[str] = _names()


class ListChange(_Body):
    add: list[str] = _names()
    remove: list[str] = _names()


class ListWrite(_Body):
    tools: list[str] = Field(max_length=100)


def _admin() -> ReadyToolsAdmin:
    config = get_service().config
    store = get_bot_profile_store(config)
    if store.engine is None:
        raise HTTPException(503, "Bot profiles DB unavailable")
    return ReadyToolsAdmin(config, store)


def _call(fn: Callable[[ReadyToolsAdmin], Any]) -> Any:
    try:
        return fn(_admin())
    except NoSuchTarget as error:
        raise HTTPException(404, str(error)) from None
    except ReadyToolsError as error:
        raise HTTPException(422, str(error)) from None


def _list(admin: ReadyToolsAdmin, kind: ListKind, slug: str) -> Target:
    return admin.tag(slug) if kind == "tags" else admin.default(slug)


async def _change_bot(slug: str, write: Callable[[ReadyToolsAdmin, Target], None]) -> dict[str, Any]:
    def run(admin: ReadyToolsAdmin) -> dict[str, Any]:
        target = admin.bot(slug)
        admin.locked(lambda: write(admin, target))
        profile_routes._invalidate_bot_instance_cache(get_service(), target.slug)
        return admin.bot_summary(target)

    summary = await asyncio.to_thread(_call, run)
    await profile_routes._publish_bot_profile_changed(get_service(), summary["bot"])
    return summary


async def _change_list(kind: ListKind, slug: str, **change: Any) -> dict[str, Any]:
    def run(admin: ReadyToolsAdmin) -> tuple[list[str], dict[str, Any]]:
        target = _list(admin, kind, slug)
        bots = admin.locked(lambda: admin.change_shared(target, **change))
        profile_routes._invalidate_all_instance_cache(get_service())
        return bots, admin.shared_summary()

    bots, summary = await asyncio.to_thread(_call, run)
    for bot in bots:
        await profile_routes._publish_bot_profile_changed(get_service(), bot)
    return summary


@router.get("/v1/bots/{slug}/ready-tools")
def get_bot_ready_tools(slug: str):
    """The bot's always-ready tools, where each comes from, and whether it's on for this bot."""
    return _call(lambda admin: admin.bot_summary(admin.bot(slug)))


@router.patch("/v1/bots/{slug}/ready-tools")
async def patch_bot_ready_tools(slug: str, body: BotChange):
    """Add or remove this bot's tools, or switch an inherited one off or on for it."""
    return await _change_bot(slug, lambda admin, target: admin.change_bot(target, **body.model_dump()))


@router.delete("/v1/bots/{slug}/ready-tools")
async def reset_bot_ready_tools(slug: str):
    """Drop this bot's own changes; its default and tag lists stay."""
    return await _change_bot(slug, lambda admin, target: admin.reset_bot(target))


@router.get("/v1/bots/{slug}/tools")
def get_bot_tools(slug: str, request: Request):
    """Every tool this bot may have ready, asked of each server now."""
    def run(admin: ReadyToolsAdmin) -> dict[str, Any]:
        target = admin.bot(slug)
        principal = getattr(request.state, "api_principal", None)
        return admin.catalog(target, private_too=not fleet_reader_refused(
            target.slug, principal, admin.engine, write=False))

    return _call(run)


@router.get("/v1/ready-tools")
def get_ready_tool_lists():
    """The defaults for chat and Claude bots, and every tag's list."""
    return _call(lambda admin: admin.shared_summary())


@router.put("/v1/ready-tools/{kind}/{slug}")
async def put_ready_tool_list(kind: ListKind, slug: str, body: ListWrite):
    """Replace a tag's list or a default."""
    return await _change_list(kind, slug, tools=body.tools)


@router.patch("/v1/ready-tools/{kind}/{slug}")
async def patch_ready_tool_list(kind: ListKind, slug: str, body: ListChange):
    """Add tools to, or remove them from, a tag's list or a default."""
    return await _change_list(kind, slug, add=body.add, remove=body.remove)


@router.delete("/v1/ready-tools/{kind}/{slug}")
async def reset_ready_tool_list(kind: ListKind, slug: str):
    """Empty a tag's list, or put a default back to the shipped one."""
    return await _change_list(kind, slug, reset=True)


@router.get("/v1/ready-tools/{kind}/{slug}/tools")
def get_list_tools(kind: ListKind, slug: str):
    """Every tool a tag's list or a default can hold, asked of each server now."""
    return _call(lambda admin: admin.catalog(_list(admin, kind, slug)))
