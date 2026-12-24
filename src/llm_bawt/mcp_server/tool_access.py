"""Which bots' data a tool can reach, declared where the tool is registered.

Every registration on ``CatalogFastMCP`` names one of these, so a tool can't
exist without the question having been answered.
"""

from __future__ import annotations

from enum import Enum


class Access(Enum):
    # Checked by bot_access before the handler runs.
    BOT = "bot"  # reads or changes the history of its required ``bot_id``
    EVERY_BOT = "every_bot"  # reads across bots; an optional bot_id narrows it
    PROFILE = "profile"  # a bot's or a user's profile
    DELIVERIES = "deliveries"  # messages between bots, by who took part

    # Not checked there, each for its own reason.
    # The signed caller only; the tool's own gates decide.
    SELF = "self"
    # Asks BotAccess itself per call and narrows its own results: an excluded
    # bot filter must not answer access_denied (TASK-1323).
    SCOPES_ITSELF = "scopes_itself"
    # Acts on another bot without reading it. The user's 2026-10-23 ruling: do
    # not add private-target delivery/reset mutation locks.
    ACTS_ON_BOT = "acts_on_bot"
    # No conversation history involved. Any other limit is the handler's.
    NOT_HISTORY = "not_history"

    @property
    def guarded(self) -> bool:
        return self in _GUARDED


_GUARDED = frozenset({Access.BOT, Access.EVERY_BOT, Access.PROFILE, Access.DELIVERIES})
