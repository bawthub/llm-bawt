"""A bot at work on its own time: called alone, on the model it is bound to.

Dreams and the nightly memory update both speak as the bot. Every call goes to
its own model with its own personality, through a client with no thread, tools,
delivery or saved history: it has only what the job sends. A bot whose model
has no such client goes without; nothing else ever stands in for it.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Sequence
from typing import Any

log = logging.getLogger(__name__)


class CannotAsk(RuntimeError):
    """The bot's model can't be called outside a conversation."""


def model_ref(service: Any, bot: Any) -> str:
    from ...model_catalog import bot_model_ref

    return bot_model_ref(service.config, bot) or service._resolve_request_model(None, bot.slug, False)[0]


def has_model(service: Any, bot: Any) -> bool:
    try:
        return bool(model_ref(service, bot))
    except ValueError:
        return False


def can_ask(service: Any, bot: Any) -> bool:
    """Whether the bot's model can be called alone. No model, or one on a
    subscription sign-in, is an ordinary bot that goes without, not a failure."""
    from ..background_clients import has_background_client

    try:
        return has_background_client(service.config, model_ref(service, bot))
    except ValueError as error:  # no model to use
        log.debug("Bot %s has no model to call alone: %s", bot.slug, error)
        return False


def own_model(service: Any, bot: Any, *, job: str, max_tokens: int) -> Callable[..., str]:
    """``ask(prompt, temperature, conversation=())`` on the bot's own model, or :class:`CannotAsk`."""
    from ...core.base import bot_base_prompt
    from ...models.message import Message

    ref = model_ref(service, bot)
    client, _ = service._get_background_client(model_override=ref, job=job, bot_id=bot.slug)
    if client is None:
        raise CannotAsk(f"{ref} can't be called outside a conversation")
    personality = (bot_base_prompt(service.config, bot) or "").strip()

    def ask(prompt: str, temperature: float, conversation: Sequence[Message] = ()) -> str:
        messages = [Message(role="system", content=personality)] if personality else []
        return client.query(messages=[*messages, *conversation, Message(role="user", content=prompt)],
                            plaintext_output=True, stream=False,
                            max_tokens=max_tokens, temperature=temperature)

    return ask


def known_user_name(service: Any, user_id: str) -> str:
    """The profile's display name, empty without one."""
    from ...profiles import EntityType
    from ..dependencies import get_profile_manager

    profile = get_profile_manager(service.config).get_profile(EntityType.USER, user_id)
    return " ".join((getattr(profile, "display_name", None) or "").split())


def user_name(service: Any, user_id: str) -> str:
    return known_user_name(service, user_id) or "The person you talk with"


def active_chat_bots(service: Any, wanted: Callable[[Any, Any], bool]) -> list[Any]:
    """Chat bots not marked inactive for which ``wanted(config, bot)`` holds."""
    from ...bot_tags import BehaviorTag, BotTags
    from ...bots import BotManager
    from ...utils.db import get_shared_engine

    tags = BotTags(get_shared_engine(service.config)).snapshot()
    return [bot for bot in BotManager(service.config).list_bots()
            if wanted(service.config, bot) and not tags.has(bot.slug, BehaviorTag.INACTIVE)]
