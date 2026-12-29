"""Narrator for one call turn: which model writes its lines, and starting it (TASK-4751)."""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Iterable
from functools import lru_cache
from typing import Any

from ..clients.usage_hook import report_usage
from ..narrator.events import UserSaid
from ..narrator.live import LiveNarration, Stream
from .chat_message_text import last_user_text

log = logging.getLogger(__name__)

MODEL_KEY = "narrator_model"
PROMPT_KEY = "calls.narrator"
MAX_TOKENS = 300


@lru_cache(maxsize=4)
def _client(ref: str) -> Any:
    """Kept between turns, so its connection is already open."""
    from ..utils.config import Config
    from .background_clients import UnsupportedBackgroundModel, build_background_client, resolve_background_model

    config = Config()
    model_def = resolve_background_model(config, ref)
    if model_def is None:
        raise UnsupportedBackgroundModel(f"unknown model {ref!r}")
    return build_background_client(config, model_def, ref)[0]


def model_stream(client: Any, system: str) -> Stream:
    """The model's answer as it is written, reasoning off, the instructions cached."""
    raw = client.client

    def messages_api(messages: list[dict[str, str]]) -> Iterable[str]:
        with raw.messages.stream(
            model=client.api_model, max_tokens=MAX_TOKENS, messages=messages, thinking={"type": "disabled"},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        ) as stream:
            yield from stream.text_stream
            report_usage(client, stream.get_final_message())

    def chat_completions(messages: list[dict[str, str]]) -> Iterable[str]:
        for chunk in raw.chat.completions.create(
            model=client.model, max_tokens=MAX_TOKENS, stream=True, stream_options={"include_usage": True},
            messages=[{"role": "system", "content": system}, *messages],
            extra_body={"reasoning": {"enabled": False}},
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if chunk.usage:
                report_usage(client, chunk)

    return messages_api if hasattr(raw, "messages") else chat_completions


def _stream_for(service: Any, bot_id: str) -> Stream | None:
    from ..bots import BotManager
    from ..prompts.text import prompt_text
    from ..runtime_settings import RuntimeSettingsResolver

    ref = str(RuntimeSettingsResolver(service.config, bot_id=bot_id).resolve(MODEL_KEY) or "").strip()
    bot = BotManager(service.config).get_bot(bot_id)
    if not ref or bot is None:
        return None
    return model_stream(_client(ref), prompt_text(PROMPT_KEY, bot_id, {"bot_name": bot.name}))


async def start_narration(service: Any, request: Any, say: Callable[[str, int], None]) -> LiveNarration | None:
    """Narrator for this request, already told what the user said; None when it can't run,
    and then the call speaks the reply itself."""
    try:
        stream = await asyncio.to_thread(_stream_for, service, request.bot_id or service._default_bot)
    except Exception as error:  # noqa: BLE001 - the reply matters more than its short version
        log.warning("Narrator can't start: %s", type(error).__name__)
        return None
    if stream is None:
        return None
    narration = LiveNarration(stream, say)
    narration.feed(UserSaid(last_user_text(request.messages) or ""))
    return narration
