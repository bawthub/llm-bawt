"""The bots one caller may know about (TASK-4325).

To a person who isn't an admin, a private bot is one that doesn't exist: the
same status and the same message. ``routes/bot_visibility.py`` decides who is
asking and refuses a request that names such a bot; ``projection.py`` takes
such bots out of what comes back.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable
from contextvars import ContextVar
from functools import cached_property
from typing import Any, TypeVar

from fastapi import HTTPException

from ...bot_tags import BotTags, TagSnapshot

BOTS_UNAVAILABLE = "Bot registry unavailable; retrying"

#: A path, query or JSON name that carries a bot, on every route: bot, bot_id,
#: target_bot_id, bot_ids, candidate_bot_ids... BawtHub's live events spell it agentBotId.
BOT_KEY = re.compile(r"(?:^|_)bots?(?:_ids?|_slug)?$|(?:^bot|[a-z]Bot)(?:Ids?|Slug)?$")

Row = TypeVar("Row")


class BotView:
    """The bots one caller may know about. ``person`` None is not limited."""

    def __init__(self, person: str | None = None):
        self.person = person

    @property
    def limited(self) -> bool:
        return self.person is not None

    @cached_property
    def _tags(self) -> TagSnapshot:
        tags = BotTags().snapshot()
        if not tags.available:
            # Every bot reads as private then, and "no bots" would be a wrong answer.
            raise HTTPException(503, BOTS_UNAVAILABLE)
        return tags

    @property
    def only(self) -> frozenset[str] | None:
        """The bots a query is kept to, or None for every bot."""
        return self._tags.known_bots - self._tags.private_bots if self.limited else None

    def sees(self, bot: Any) -> bool:
        return not self.limited or str(bot or "").strip().lower() in self.only

    def is_private(self, bot: str) -> bool:
        """Whether this is a private bot's name. Unlike ``sees``, a name no bot has isn't."""
        return self.limited and bot.strip().lower() in self._tags.private_bots

    def require(self, bot: Any, detail: str | None = None) -> None:
        """404 for a bot this caller can't see, worded as if it doesn't exist."""
        if not self.sees(bot):
            raise HTTPException(404, detail or f"Bot '{str(bot).strip()}' not found")

    def named(self, bot: str) -> str:
        """``bot``, for a route that fell back to the default bot, once it is known to be visible."""
        self.require(bot)
        return bot

    def keep(self, rows: Iterable[Row], *bots_of: Callable[[Row], Any]) -> list[Row]:
        """The rows whose named bots are all visible. A row naming no bot stays."""
        if not self.limited:
            return list(rows)
        return [row for row in rows
                if all(self.sees(bot) for bot in (read(row) for read in bots_of) if bot)]


EVERY_BOT = BotView()


_view: ContextVar[BotView] = ContextVar("bot_view", default=EVERY_BOT)


def current_view() -> BotView:
    """The running request's view."""
    return _view.get()


def set_current_view(view: BotView) -> None:
    _view.set(view)
