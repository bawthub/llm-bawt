"""Prompt-registry text for mid-turn steers (TASK-1300).

The claude-code bridge has no registry access, so the app renders every
model-facing word of a steer here and sends the results on ``chat.steer``
(:mod:`agent_bridge.steer_contract`). The bridge only joins these strings.

Each body is a registered prompt resolved per bot at call time, so the user can
edit it in BawtHub's Prompt Registry (:func:`llm_bawt.prompts.text.prompt_text`
covers a blank or broken edit). If even the shipped text can't render, the steer
fails with :class:`SteerPromptUnavailable` instead of going out unframed.

``system``-origin steers (the quiesce request) are already final registry text
and never pass through here.
"""
from __future__ import annotations

import logging

from agent_bridge.steer_contract import STEER_ITEMS_SLOT

from .prompts.text import prompt_text

logger = logging.getLogger(__name__)

# A ``priority=next`` message, delivered at the next tool boundary.
NEXT_ASIDE_KEY = "chat.steer.next_aside"
# The same for words spoken on a call: the caller hears nothing until the bot
# answers, so it is asked to do that before more work (TASK-4754).
NEXT_ASIDE_SPOKEN_KEY = "chat.steer.next_aside_spoken"

# The replacement query after an interrupt: every interrupting message, in
# the order sent, then the instruction to resume.
INTERRUPT_REPLACEMENT_KEY = "chat.steer.interrupt_replacement"


class SteerPromptUnavailable(RuntimeError):
    """No registered body for ``key`` can frame this steer, so it is not sent."""

    def __init__(self, key: str, reason: str):
        super().__init__(f"steer_prompt_unavailable: {key} ({reason})")
        self.key = key


def _render(key: str, bot_id: str | None, *, slot: str, value: str) -> str:
    """``key`` framing ``value``, or :class:`SteerPromptUnavailable`."""
    try:
        return prompt_text(key, bot_id, {slot: value})
    except Exception as error:
        logger.error("steer prompt %s is unavailable: %s", key, error)
        raise SteerPromptUnavailable(key, str(error)) from error


def interrupt_item(message: str, *, origin: str, user_id: str | None) -> str:
    """This message as one item of an interruption, with its sender.

    A bot delivery's stored text already starts with
    ``Message from bot '<slug>':`` (``routes.inter_bot_deliveries``), so only a
    user's message gets the matching user attribution.
    """
    if origin == "user":
        return f"Message from user '{user_id or 'unknown'}': {message}"
    return message


def render_next(message: str, *, bot_id: str | None, spoken: bool = False) -> str:
    """The exact CLI command text for a ``priority=next`` steer."""
    return _render(NEXT_ASIDE_SPOKEN_KEY if spoken else NEXT_ASIDE_KEY, bot_id, slot="message", value=message)


def render_next_frame(bot_id: str | None, *, spoken: bool = False) -> str:
    """:func:`render_next` with the bridge's slot, for messages that wait together."""
    return render_next(STEER_ITEMS_SLOT, bot_id=bot_id, spoken=spoken)


def render_interrupt_frame(bot_id: str | None) -> str:
    """The escalation frame, with the bridge's item slot left in place."""
    return _render(INTERRUPT_REPLACEMENT_KEY, bot_id, slot="messages", value=STEER_ITEMS_SLOT)


def render_now(item: str, *, bot_id: str | None) -> str:
    """The whole replacement query for a ``priority=now`` steer of one message."""
    return _render(INTERRUPT_REPLACEMENT_KEY, bot_id, slot="messages", value=item)


__all__ = [
    "INTERRUPT_REPLACEMENT_KEY",
    "NEXT_ASIDE_KEY", "NEXT_ASIDE_SPOKEN_KEY", "SteerPromptUnavailable", "interrupt_item", "render_interrupt_frame", "render_next", "render_next_frame",
    "render_now",
]
