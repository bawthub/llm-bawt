"""Which bots a signed-in person may know about (TASK-4325).

To a person who isn't an admin, a private bot is one that doesn't exist: the
same status and the same message. Admins, bots and internal callers are never
limited (``service_auth.limited_to``).

``refuse_hidden_bot`` runs before every route and answers for any request that
names a bot. ``service/viewer/projection.py`` takes hidden bots out of what
comes back. A route that changes something it finds by another id, counts its
rows or returns text without its bot asks ``current_view()`` or ``SeenBots``.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from typing import Annotated, Any

from fastapi import Depends, Request
from starlette.concurrency import run_in_threadpool

from ..viewer.bots import BOT_KEY, EVERY_BOT, BotView, current_view, set_current_view
from .service_auth import limited_to

#: A message sent to several bots may list them bare.
BOT_LISTS = frozenset({"targets"})
#: ``{slug}`` is a bot only on these paths; elsewhere it is a tag, server or operation.
BOT_SLUG_PATHS = ("/v1/bots/", "/v1/skills/bots/", "/v1/profiles/bot/")
#: These take a list of bots and leave out the hidden ones: one bot made
#: private mustn't cut off a person's whole live stream.
FILTERED_LISTS = frozenset({"/v1/ws", "/v1/turn-tasks", "/v1/turn-logs/recent-by-bot"})
#: File bytes, never a bot's name.
RAW_BODY_PATHS = ("/v1/uploads",)


def bot_view(request: Request) -> BotView:
    person = limited_to(request)
    return EVERY_BOT if person is None else BotView(person)


#: What this caller may see, as a route parameter: ``bots: SeenBots = EVERY_BOT``.
SeenBots = Annotated[BotView, Depends(bot_view)]


def _values(value: Any) -> Iterator[str]:
    for item in value if isinstance(value, list) else [value]:
        if isinstance(item, str):
            yield from (name for name in item.split(",") if name.strip())


def _named_in(fields: Any) -> Iterator[str]:
    """Every bot a JSON body names, at any depth a request nests one."""
    if isinstance(fields, list):
        for item in fields:
            yield from _named_in(item)
    elif isinstance(fields, dict):
        for key, value in fields.items():
            if BOT_KEY.search(key) or key in BOT_LISTS:
                yield from _values(value)
            if isinstance(value, (dict, list)):
                yield from _named_in(value)
        if fields.get("scope_type") == "bot":
            yield from _values(fields.get("scope_id"))


async def _named_bots(request: Request) -> set[str]:
    path = request.scope["path"]
    named = {value for key, value in request.path_params.items()
             if BOT_KEY.search(key) or (key == "slug" and path.startswith(BOT_SLUG_PATHS))}
    query = request.query_params
    if path not in FILTERED_LISTS:
        named.update(name for key, value in query.multi_items() if BOT_KEY.search(key) for name in _values(value))
    if (query.get("scope_type") or "").strip().lower() == "bot" and (query.get("scope_id") or "").strip():
        named.add(query["scope_id"])
    if request.method not in ("GET", "HEAD") and not path.startswith(RAW_BODY_PATHS):
        try:
            named.update(_named_in(json.loads(await request.body() or b"null")))
        except ValueError:
            pass  # not JSON: the route answers for its own body
    return named


async def refuse_hidden_bot(request: Request, bots: SeenBots) -> None:
    """The app-wide dependency: a bot this person can't see doesn't exist on any route."""
    set_current_view(bots)
    if not bots.limited:
        return
    for name in sorted(await _named_bots(request)):
        await run_in_threadpool(bots.require, name)


__all__ = ["EVERY_BOT", "BotView", "SeenBots", "bot_view", "current_view", "refuse_hidden_bot"]
