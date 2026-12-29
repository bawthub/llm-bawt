"""What a signed-in person who isn't an admin doesn't get back (TASK-4325).

One pass over every JSON reply and every live event for such a person, so a
route added later is covered without touching this file. It leaves out:

- anything a private bot owns, sent or received, as if the bot didn't exist;
- the instructions and backend settings an admin gave a bot, and a turn's copy of them;
- the note a bot leaves when it pauses for a job;
- the money on a connected account. Plan percentages stay.

``service/routes/bot_visibility.py`` refuses a request that names such a bot; this
covers the lists and records that only turn out to be one's.
"""

from __future__ import annotations

import json
import re
from collections.abc import Callable
from typing import Any

from fastapi import HTTPException
from starlette.concurrency import run_in_threadpool
from starlette.requests import Request
from starlette.responses import JSONResponse

from ...renaming.renamed_bots import BOT_KEY
from .bots import BotView

#: Keys that name a bot, a person or neither; a private bot's name there still counts.
PARTY_KEYS = frozenset({
    "author", "author_entity_id", "author_id", "entity_id", "recipient", "scope_id", "sender", "target",
})
#: A bot mentioned in someone else's record: only the mention goes.
MENTIONS = re.compile(r"^(?:creator|default|resolved_by|selected)_|^(?:agent|author|linked|requester|wake)Bot")
#: The keys that say which kind of thing a ``PARTY_KEYS`` name is.
KIND_KEYS = ("entity_type", "author_entity_type", "author_type", "scope_type")
#: A key holding bots: its strings, map keys and records' ``id``/``slug`` name them.
HOLDS_BOTS = re.compile(r"bot|sender|recipient|target|used_by")
#: What an admin wrote to steer a bot and how its backend is set up, a turn's copy of
#: that, and what a bot wrote when it paused for a job, which can name any bot. They come
#: back null, which a screen reads as "not yours to see", never as empty.
WITHHELD_KEYS = frozenset({
    "ack_note", "agent_backend_config", "last_choice_by_runtime", "nextcloud_config", "prompt_override_id",
    "system_prompt", "system_prompt_overrides", "system_prompt_pin",
})
#: The settings of a bot that shape a person's own chat with it: what carries over, what it
#: remembers, how it talks. The rest is how an admin tuned its backend; a new one stays withheld.
CHAT_BOT_SETTINGS = frozenset({
    "companion_memory", "companion_style", "default_voice", "history_scope", "session_memory_continuity",
    "working_memory_enabled",
})
#: What a person or a bot said, whatever keys its JSON happens to use.
SAID_KEYS = frozenset({"arguments", "content", "input", "tool_input"})
#: A person's own files, which may themselves be JSON.
FILES = "/v1/uploads/"

HIDDEN = object()


def for_viewer(value: Any, bots: BotView) -> Any:
    """``value`` without what this caller may not see; ``HIDDEN`` when that is all of it."""
    return _project(value, bots, "") if bots.limited else value


def chat_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """A bot's settings as someone who isn't an admin gets them."""
    return {key: value for key, value in settings.items() if key in CHAT_BOT_SETTINGS}


def _private(value: Any, bots: BotView) -> bool:
    return isinstance(value, str) and bots.is_private(value.removeprefix("bot:"))


def _project(value: Any, bots: BotView, held_by: str) -> Any:
    holds_bots = bool(HOLDS_BOTS.search(held_by))
    if isinstance(value, list):
        kept = [_project(item, bots, held_by) for item in value if not (holds_bots and _private(item, bots))]
        return [item for item in kept if item is not HIDDEN]
    if not isinstance(value, dict):
        return value
    of_person = any(value.get(kind) in ("user", "global") for kind in KIND_KEYS)
    account = "provider" in value and "limits" in value
    if isinstance(value.get("key"), str) and "value" in value:
        # A setting's row: its value is what ``key`` names.
        shown = _project({value["key"]: value["value"]}, bots, "")
        if shown is HIDDEN:
            return HIDDEN
        value = {**value, "value": shown[value["key"]]}
    out: dict[str, Any] = {}
    for key, item in value.items():
        owner = bool(BOT_KEY.search(key)) or (key in PARTY_KEYS and not of_person)
        if (owner or (holds_bots and key in ("id", "slug"))) and _private(item, bots):
            if not MENTIONS.match(key):
                return HIDDEN
            out[key] = None
            continue
        if holds_bots and isinstance(item, (dict, list)) and _private(key, bots):
            continue
        if key in WITHHELD_KEYS or key == "balance_update" or (account and key in ("balance", "raw", "spend")):
            out[key] = None
        elif key == "hidden_tenants":
            out[key] = 0  # Campus counts the bots it doesn't name, and that says there are some.
        elif key == "settings" and held_by == "continuity" and isinstance(item, dict):
            out[key] = chat_settings(item)  # what a session started from
        elif key in SAID_KEYS:
            out[key] = item
        elif account and key == "limits":
            out[key] = [row for row in item or [] if row.get("id") != "credit_balance"]
        else:
            shown = _project(item, bots, key)
            if shown is HIDDEN and owner:
                return HIDDEN
            out[key] = None if shown is HIDDEN else shown
    return out


class ViewerProjectionMiddleware:
    """:func:`for_viewer` on every JSON reply. The live stream applies it per event."""

    def __init__(self, app, view: Callable[[Request], BotView]):
        self.app = app
        self.view = view

    async def __call__(self, scope, receive, send):
        bots = self.view(Request(scope)) if scope["type"] == "http" else None
        if bots is None or not bots.limited or scope["path"].startswith(FILES):
            return await self.app(scope, receive, send)
        start: dict | None = None
        body: list[bytes] = []

        async def held(message):
            nonlocal start
            if message["type"] == "http.response.start":
                headers = dict(message["headers"])
                if (headers.get(b"content-type", b"").startswith(b"application/json")
                        and b"content-disposition" not in headers):
                    start = message
                    return
            elif start is not None and message["type"] == "http.response.body":
                body.append(message.get("body", b""))
                if not message.get("more_body"):
                    await _reply(start, b"".join(body), bots, send)
                return
            await send(message)

        await self.app(scope, receive, held)


async def _reply(start: dict, raw: bytes, bots: BotView, send) -> None:
    try:
        shown = await run_in_threadpool(lambda: for_viewer(json.loads(raw), bots)) if raw else None
    except HTTPException as error:
        reply = JSONResponse({"detail": error.detail}, error.status_code)
        start, raw = {**start, "status": reply.status_code, "headers": reply.raw_headers}, reply.body
    else:
        if shown is HIDDEN:
            reply = JSONResponse({"detail": "Not found"}, 404)
            start, raw = {**start, "status": 404, "headers": reply.raw_headers}, reply.body
        elif raw:
            raw = json.dumps(shown, ensure_ascii=False, separators=(",", ":")).encode()
    headers = [(name, str(len(raw)).encode() if name == b"content-length" and raw else value)
               for name, value in start["headers"]]
    await send({**start, "headers": headers})
    await send({"type": "http.response.body", "body": raw})
