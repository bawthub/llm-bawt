"""The browser's side of a page handed to the user (TASK-4620).

One task per handoff shows the page (``browser.live``) and does with it exactly what
the user does, as it arrives. Nothing here ever clicks, types or decides anything on
the page by itself. It ends when the check is gone, when the user says so, or on time.
"""
from __future__ import annotations

import asyncio
import base64
import json
import logging
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit

from llm_bawt.approvals import page_handoff as relay
from llm_bawt.approvals.needs_you import card_of, reply_of
from llm_bawt.integrations.web_browse import IN_HAND, BrowseError, HiddenBrowser, SignedInBrowser, human_check
from llm_bawt.redis_clients import connect_async, redis_url

from .bot_access_identity import current_turn_id
from .notify_tools import push_question

log = logging.getLogger(__name__)

MAX_WHY = 200

IDLE_LOOK = 3.0       # seconds between looks at the page while nobody watches
WATCHED_LOOK = 0.2    # the same, while someone does
IN_HAND_LOOK = 0.03   # the same, while they do something on it
WATCH_LASTS = 12.0    # a window that stopped saying it watches is gone after this
SETTLED = 3.0         # the check is gone, and stayed gone this long
QUIET = 10.0          # the same, when the page wasn't known as a check or the user sits at that computer
LEFT_AS_IS = 45.0     # the user did something at that computer and left the same page
STUCK = 20.0          # the user answered here and the check is still there: say so
GONE_AFTER = 5.0      # a page that can't be read for this long is lost


class Progress:
    """Whether the check is over, from what the page showed and when the user last did something."""

    def __init__(self, page: dict[str, Any], now: float):
        self._first = self._last = (page.get("title"), page.get("url"))
        self._known = self._is_check(page)
        self._gone, self._since = False, now
        self._acted: float | None = None
        self._at_computer = False
        self.stuck = False
        self.check = page.get("check")  # the part of the page its check is in

    @staticmethod
    def _is_check(page: dict[str, Any]) -> bool:
        return human_check(page.get("title") or "", page.get("text"))

    def acted(self, now: float) -> None:
        self._acted = now

    def acted_there(self, when: float) -> None:
        """The user did it at the computer itself."""
        self._acted, self._at_computer = max(when, self._acted or when), True

    def look(self, page: dict[str, Any], now: float) -> str | None:
        shows = (page.get("title"), page.get("url"))
        gone = bool(page.get("text", shows[0])) and not self._is_check(page) if self._known else shows != self._first
        if gone != self._gone or shows != self._last:
            self._gone, self._last, self._since = gone, shows, now
        if not gone and page.get("text", True):  # what's shown stays put while the site moves on
            self.check = page.get("check")
        quiet = now - max(self._since, self._acted or 0)
        if gone and quiet >= (SETTLED if self._known and not self._at_computer else QUIET):
            return relay.CLEARED
        if not gone and self._at_computer and quiet >= LEFT_AS_IS:
            return relay.DONE
        self.stuck = self._known and not gone and self._acted is not None and quiet >= STUCK
        return None


@dataclass
class Handoff:
    id: str
    until: float
    browser: HiddenBrowser | SignedInBrowser
    client: Any
    inbox: asyncio.Queue = field(default_factory=asyncio.Queue)
    task: asyncio.Task | None = None

    async def listen(self, channel: Any) -> None:
        async for message in channel.listen():
            if message["type"] == "message":
                self.inbox.put_nowait(json.loads(message["data"]))

    async def _arrived(self, wait: float) -> list[dict[str, Any]]:
        try:
            got = [await asyncio.wait_for(self.inbox.get(), max(wait, 0.01))]
        except TimeoutError:
            return []
        while not self.inbox.empty():
            got.append(self.inbox.get_nowait())
        return got

    async def show(self, page: dict[str, Any]) -> str:
        """Keep the page in front of the user until it is over; how it ended."""
        now = time.monotonic()
        progress, ends = Progress(page, now), now + self.until - time.time()
        watched, in_hand, pressed, unread = 0.0, 0.0, None, None
        shown: tuple | None = None
        while True:
            messages = await self._arrived(IN_HAND_LOOK if now < in_hand else WATCHED_LOOK if now < watched else IDLE_LOOK)
            now = time.monotonic()
            events: list[dict[str, Any]] = []
            for message in messages:
                if message["type"] == "end":
                    return message["state"]
                if message["type"] == "watch":
                    shown = None if message.get("new") else shown
                else:
                    events += message["events"]
                watched = now + WATCH_LASTS
            if now >= ends:
                return relay.EXPIRED
            if events:
                progress.acted(now)
                in_hand = now + IN_HAND
            elif pressed and now >= watched:
                events = [pressed | {"type": "up"}]  # the window went away with the button down
            for event in events:
                if event["type"] in ("down", "move", "up"):
                    held = event["type"] == "down" or pressed and event["type"] == "move"
                    pressed = {name: event[name] for name in ("x", "y", "t")} if held else None
            try:
                page = await self.browser.live(events)
            except BrowseError:
                unread = unread or now  # a page that was just leaving can't be read; a later look can
                if self.browser.closed or time.monotonic() - unread >= GONE_AFTER:
                    return relay.LOST
                continue
            unread = None
            if page.get("touched") is not None:
                progress.acted_there(now - page["touched"])
            if state := progress.look(page, now):
                return state
            view = (page.get("picture"), page.get("note"), progress.stuck, progress.check)
            if now < watched and view != shown:
                shown = view
                await self.client.publish(relay.view_channel(self.id), json.dumps({
                    "type": "view", "picture": base64.b64encode(view[0]).decode() if view[0] else None,
                    "note": view[1], "stuck": view[2], "check": view[3]}))

    async def run(self, page: dict[str, Any], channel: Any, on_card: asyncio.Future) -> None:
        listening = asyncio.create_task(self.listen(channel))
        state = relay.LOST
        try:
            state = await self.show(page)
        except Exception as error:  # its text could quote what the user typed
            log.error("page handoff %s failed: %s", self.id, type(error).__name__)
        finally:
            listening.cancel()
        try:
            await self.browser.take_back(keep=state in (relay.CLEARED, relay.DONE))
        except BrowseError:
            state = relay.LOST
        await asyncio.wait({on_card})  # or the card would be handed back before it was handed over
        _waiting.pop(self.browser, None)  # before the bot hears of it
        try:
            await relay.finish(self.client, self.id, state)
        finally:
            await _close(channel, self.client)


async def _close(channel: Any, client: Any) -> None:
    await channel.aclose()
    await client.aclose()


_waiting: dict[HiddenBrowser | SignedInBrowser, Handoff] = {}


def is_waiting(browser: HiddenBrowser | SignedInBrowser | None) -> bool:
    return browser in _waiting


async def cancel(browser: HiddenBrowser | SignedInBrowser | None) -> None:
    """The bot no longer needs it."""
    if handoff := _waiting.get(browser):
        handoff.inbox.put_nowait({"type": "end", "state": relay.CANCELLED})
        await asyncio.wait({handoff.task})


def _about_turn(turn_id: str) -> tuple[str | None, str | None]:
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    with get_shared_engine(Config()).connect() as conn:
        return card_of(conn, turn_id), reply_of(conn, turn_id)


async def start(bot_id: str, user_id: str, browser: HiddenBrowser | SignedInBrowser, why: str) -> dict[str, Any]:
    """Show the page to the user; the step's answer, with its still picture."""
    url = redis_url()
    if not url:
        raise BrowseError("The page can't be shown to the user: live events aren't set up here.")
    page = await browser.hand_over()
    handoff_id, until = uuid.uuid4().hex, int(time.time()) + relay.WAIT_SECONDS
    address = page.get("url") or ""
    site = urlsplit(address).hostname or page.get("title") or "The page"
    client = connect_async(url, read_timeout=None)  # the channel waits for the user
    channel = client.pubsub()
    try:
        turn_id = current_turn_id(bot_id, user_id)
        task, message_id = await asyncio.to_thread(_about_turn, turn_id) if turn_id else (None, None)
        await channel.subscribe(relay.input_channel(handoff_id))
        await relay.create(client, handoff_id, {
            "bot": bot_id, "user": user_id, "task": task or "", "site": site, "until": until})
    except Exception:
        await browser.take_back(keep=False)
        await _close(channel, client)
        raise
    handoff = _waiting[browser] = Handoff(handoff_id, until, browser, client)
    on_card = asyncio.ensure_future(
        asyncio.to_thread(relay.QUESTION.card_needs_user, task, bot_id, message_id) if task else asyncio.sleep(0))
    handoff.task = asyncio.create_task(handoff.run(page, channel, on_card))
    told = await push_question(
        bot_id, f"{site} needs a human check to {why}. Tap to answer it.", part=relay.QUESTION.part)
    return {
        "title": page.get("title"), "picture": page.get("picture"),
        "handoff": {"id": handoff_id, "site": site, "why": why, "until": until,
                    "url": address if address.startswith(("http://", "https://")) else None,
                    "check": page.get("check")},
        "notification": told,
        "note": "The user sees the page here in chat and answers the check themselves. End your turn now with one "
                "line on what you will do once the check clears, such as \"Once the check clears, I'll look up the "
                "order.\" Don't say you are waiting or name the page's controls: your line stays in chat after the "
                "check is over, and the card shows where it stands. You are told when it is over, and the page stays "
                "open for you.",
    }
