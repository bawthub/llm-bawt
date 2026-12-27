"""Requests that name a bot by an ID it had before a rename (TASK-4564).

Rewrites the ID in the path, the query and a JSON body before the route, and the
check for bots a person can't see, read it. Costs nothing until a bot has been
renamed. The names come from ``renaming.renamed_bots``; the fields that hold a bot are the
ones ``routes/bot_visibility.py`` checks.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from urllib.parse import parse_qsl, quote, urlencode

from starlette.concurrency import run_in_threadpool
from starlette.requests import HTTPConnection
from starlette.routing import Match

from ...renaming import renamed_bots
from ..viewer.bots import BOT_SLUG_PATHS, RAW_BODY_PATHS, BotView


def _resolver(bots: BotView) -> renamed_bots.Resolve:
    """For a person who isn't an admin, a private bot's old ID leads nowhere, like its current one."""
    if not bots.limited:
        return renamed_bots.current

    def resolve(bot: str) -> str:
        now = renamed_bots.current(bot)
        return now if now == bot or bots.sees(now) else bot
    return resolve


def _path(scope, resolve) -> str:
    """The path with a retired ID replaced where the matching route takes a bot."""
    path = scope["path"]
    if not any(part.strip().lower() in renamed_bots.names() for part in path.split("/")):
        return path
    for route in scope["app"].router.routes:
        match, child = route.matches(scope)
        if match is Match.NONE or not hasattr(route, "path_format"):
            continue
        params = child["path_params"]
        named = {key: resolve(value) for key, value in params.items() if isinstance(value, str) and (
            renamed_bots.BOT_KEY.search(key)
            or (key == "slug" and path.startswith(BOT_SLUG_PATHS))
            or (key == "entity_id" and str(params.get("entity_type")).lower() == "bot")
            or (key == "scope_id" and str(params.get("scope_type")).lower() == "bot"))}
        if match is Match.FULL or named != {key: params[key] for key in named}:
            return route.path_format.format(**{**params, **named})
    return path


def _query(raw: bytes, resolve) -> bytes:
    pairs = parse_qsl(raw.decode("latin-1"), keep_blank_values=True)
    scope_type = {key: value for key, value in pairs if key in renamed_bots.TYPED_KEYS.values()}
    changed = [(key, renamed_bots.rewrite({**scope_type, key: value}, resolve)[key]) for key, value in pairs]
    return raw if changed == pairs else urlencode(changed).encode("latin-1")


def _body(raw: bytes, resolve) -> bytes:
    if not any(old.encode() in raw.lower() for old in renamed_bots.names()):
        return raw
    try:
        fields = json.loads(raw)
    except ValueError:
        return raw  # not JSON: the route answers for its own body
    changed = renamed_bots.rewrite(fields, resolve)
    return raw if changed == fields else json.dumps(changed, ensure_ascii=False).encode()


async def _read(receive) -> tuple[bytes, dict | None]:
    """The whole body, and the disconnect that cut it short, if one did."""
    chunks = []
    while True:
        message = await receive()
        if message["type"] != "http.request":
            return b"".join(chunks), message
        chunks.append(message.get("body", b""))
        if not message.get("more_body"):
            return b"".join(chunks), None


class RenamedBotMiddleware:
    def __init__(self, app, view: Callable[[HTTPConnection], BotView]):
        self.app = app
        self.view = view

    async def __call__(self, scope, receive, send):
        if scope["type"] not in ("http", "websocket") or not renamed_bots.names():
            return await self.app(scope, receive, send)
        resolve = _resolver(self.view(HTTPConnection(scope)))
        # Deciding what a limited person may see can read the database.
        path = await run_in_threadpool(_path, scope, resolve)
        query = await run_in_threadpool(_query, scope.get("query_string", b""), resolve)
        scope = {**scope, "query_string": query}
        if path != scope["path"]:
            scope |= {"path": path, "raw_path": quote(path).encode()}
        kind = next((value for key, value in scope["headers"] if key == b"content-type"), b"").lower()
        if (scope["type"] == "websocket" or scope["method"] in ("GET", "HEAD", "OPTIONS")
                or path.startswith(RAW_BODY_PATHS) or kind.startswith((b"multipart/", b"application/octet-stream"))):
            return await self.app(scope, receive, send)
        raw, cut_short = await _read(receive)
        if cut_short is None:
            body = await run_in_threadpool(_body, raw, resolve)
            if body is not raw:
                scope["headers"] = [(key, str(len(body)).encode() if key == b"content-length" else value)
                                    for key, value in scope["headers"]]
        waiting = [cut_short or {"type": "http.request", "body": body, "more_body": False}]

        async def replay():
            return waiting.pop() if waiting else await receive()

        await self.app(scope, replay, send)


__all__ = ["RenamedBotMiddleware"]
