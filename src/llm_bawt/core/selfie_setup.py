"""Notes in a chat's history about what the bot's selfies had and lacked (TASK-4637).

``selfie_guidance`` follows the setup as it is now. So once the user had added
a missing piece, a bot that had rightly said "I need a portrait and a provider"
saw that answer with nothing behind it, took it for a guess and apologized for
it. A note before that answer and one after each change give it back what it
knew, links included: without them it takes back the link as made up. A note at
only one of the places, or the same facts in the system prompt, doesn't stop
the apology.
"""

from __future__ import annotations

import logging
from typing import Any

from ..prompts.text import prompt_text

logger = logging.getLogger(__name__)

#: The link each "still missing" prompt has the bot give, so its answer can be recognized.
_PORTRAIT_LINK = "(/bots?bot={bot_slug})"
_PROVIDER_LINK = "(/settings/models)"


def selfie_setup_notes(bot: Any, messages: list) -> list[tuple[Any, str]]:
    """``(message, note)`` for each note to place before a message.

    Empty unless the bot named a missing piece in this chat and that piece was
    added afterwards.
    """
    from .base import is_operator_turn

    portrait_link = _PORTRAIT_LINK.format(bot_slug=getattr(bot, "bot_id", ""))
    named = [(m, portrait_link in m.content, _PROVIDER_LINK in m.content)
             for m in messages if m.role == "assistant" and m.content]
    if not any(portrait or provider for _, portrait, provider in named):
        return []
    try:
        from ..media.availability import connected_since
        from ..media.bot_portraits import portrait_store

        portrait_at = portrait_store(bot.config).saved_at(bot.bot_id)
        provider_at = connected_since("image")
    except Exception as e:  # noqa: BLE001 - never fail a turn over this
        logger.warning("Selfie setup time lookup failed for bot %s: %s", bot.bot_id, e)
        return []

    def added_after(at: float | None, when: float) -> bool:
        return at is not None and at > when

    answer = next((m for m, portrait, provider in named
                   if portrait and added_after(portrait_at, m.timestamp)
                   or provider and added_after(provider_at, m.timestamp)), None)
    if answer is None:
        return []

    def note(when: float) -> str:
        return prompt_text("chat.selfie_setup_marker", bot.bot_id, {
            "bot_slug": bot.bot_id,
            "portrait": "there" if portrait_at is not None and portrait_at <= when else "missing",
            "provider": "connected" if provider_at is not None and provider_at <= when else "missing",
        })

    turns = [m for m in messages if is_operator_turn(m)]
    said_at = next(i for i, m in enumerate(messages) if m is answer)
    asked = next((m for m in reversed(messages[:said_at]) if is_operator_turn(m)), answer)
    notes = [(asked, note(answer.timestamp))]
    for at in sorted(at for at in (portrait_at, provider_at) if added_after(at, answer.timestamp)):
        since = next((m for m in turns if m.timestamp > at), None)
        if since is not None and since is not notes[-1][0]:
            notes.append((since, note(since.timestamp)))
    return notes if len(notes) > 1 else []
