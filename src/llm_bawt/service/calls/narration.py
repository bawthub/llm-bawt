"""Narrator for one call turn: which model writes its lines, and starting it (TASK-4751)."""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from ...clients.usage_hook import report_usage
from ...default_user import request_user_id
from ...models.message import Message
from ...narrator.asks import asks
from ...narrator.core import CUE_GAP_SEC, QUIET, Narrator
from ...narrator.events import StepStarted, TextDelta, TurnEnded, UserSaid
from ...narrator.live import LiveNarration, Stream
from ...narrator.memory import ChatMemory
from ...narrator.steps import Step
from ..chat_message_text import last_user_text

log = logging.getLogger(__name__)

MODEL_KEY = "narrator_model"
PROMPT_KEY = "calls.narrator"
MAX_TOKENS = 300


#: How ``model_stream`` can call a model, and engines reached another way.
_PROTOCOLS = ("anthropic-messages", "chat-completions")
_BRIDGED_ENGINES = ("llama-cpp", "gguf", "vllm")

#: Each model's client with what it was made from, kept between turns so its connection is already open.
_clients: dict[str, tuple[Any, Any]] = {}

#: What each chat's Narrators share.
_memories: dict[tuple[str, str, str | None], ChatMemory] = {}


def _memory(chat: tuple[str, str, str | None], now: float) -> ChatMemory:
    """The one for ``chat``; chats long silent are forgotten."""
    for key, kept in list(_memories.items()):
        kept.lines[:] = [line for line in kept.lines if now - line[0] < CUE_GAP_SEC]
        if key != chat and now - kept.started_at >= CUE_GAP_SEC and not kept.lines:
            del _memories[key]
    return _memories.setdefault(chat, ChatMemory())


def _client(config: Any, ref: str) -> Any:
    """A client for ``ref``; a new one once its key or address has changed."""
    from ..background_clients import (
        UnsupportedBackgroundModel,
        build_background_client,
        endpoint_api_key,
        resolve_background_model,
    )

    kept = _clients.pop(ref, None)
    model_def = resolve_background_model(config, ref)
    if model_def is None:
        raise UnsupportedBackgroundModel(f"unknown model {ref!r}")
    made_from = (endpoint_api_key(config, model_def), model_def)  # raises once the key is gone
    if kept is None or kept[0] != made_from:
        kept = made_from, build_background_client(config, model_def, ref)[0]
    _clients[ref] = kept
    return kept[1]


def is_connected(config: Any, ref: str) -> bool:
    """Whether a call could use ``ref`` now: it exists and its account still has a key."""
    try:
        _client(config, ref)
    except Exception as error:  # noqa: BLE001 - whatever stops a call here is the answer
        log.info("Narrator model %s can't be used: %s", ref, type(error).__name__)
        return False
    return True


def can_narrate(route: Mapping[str, Any]) -> bool:
    """Whether a catalog endpoint can do this job. One that always thinks first starts talking too late."""
    from ...shared.reasoning_effort import published_efforts
    from ..maintenance_default import _NOT_CHAT

    model = str(route.get("upstream_model_id") or route.get("model_key") or "")
    if route.get("protocol") not in _PROTOCOLS or route.get("engine_kind") in _BRIDGED_ENGINES or _NOT_CHAT.search(model.lower()):
        return False
    efforts = published_efforts(route.get("access_vendor"), model)
    return not efforts or "none" in efforts


def model_stream(client: Any, system: str, chat: Sequence[Mapping[str, str]] = ()) -> Stream:
    """The model's answer as it is written, reasoning off. Cached for the next one: the
    instructions, the ``chat`` they start with, and each message up to the last."""
    from ...shared.reasoning_effort import published_efforts

    raw = client.client

    def no_thinking() -> dict[str, Any]:
        route = client.model_definition
        if route.get("access_vendor") == "openrouter":
            return {"extra_body": {"reasoning": {"enabled": False}}}
        # Refused by a model that has no thinking to turn off.
        efforts = published_efforts(route.get("access_vendor"), route.get("upstream_model_id") or client.model)
        return {"reasoning_effort": "none"} if "none" in (efforts or ()) else {}

    def cached(messages: list[dict[str, str]]) -> list[dict[str, Any]]:
        ends = [messages[-1], *chat[-1:]]
        return [{**message, "content": [{"type": "text", "text": message["content"], "cache_control": {"type": "ephemeral"}}]}
                if any(message is end for end in ends) else message for message in messages]

    def messages_api(messages: list[dict[str, str]]) -> Iterable[str]:
        with raw.messages.stream(
            model=client.api_model, max_tokens=MAX_TOKENS, messages=cached(messages), thinking={"type": "disabled"},
            system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
        ) as stream:
            yield from stream.text_stream
            report_usage(client, stream.get_final_message())

    def chat_completions(messages: list[dict[str, str]]) -> Iterable[str]:
        for chunk in raw.chat.completions.create(
            model=client.model, stream=True, stream_options={"include_usage": True},
            messages=[{"role": "system", "content": system}, *messages],
            **{client._initial_token_param_key(): MAX_TOKENS}, **no_thinking(),
        ):
            if chunk.choices and chunk.choices[0].delta.content:
                yield chunk.choices[0].delta.content
            if chunk.usage:
                report_usage(client, chunk)

    return messages_api if hasattr(raw, "messages") else chat_completions


@dataclass(frozen=True)
class Inherited:
    """What Narrator uses for a bot that has no model of its own."""

    model: str | None
    #: "own" (the bot's), "setting" (someone chose it for every bot) or "haiku" (nobody chose, so BawtHub did).
    source: str | None = None
    #: Without a model: "private", "local", "no_haiku", or "disconnected" (the chosen one can't be used now).
    why_none: str | None = None


def _is_private(service: Any, bot_id: str) -> bool:
    from ...bot_tags import BehaviorTag, BotTags

    return BotTags(service._turn_log_store.engine).has(bot_id, BehaviorTag.PRIVATE)


def _haiku(config: Any) -> str | None:
    """The newest Haiku with a working key, by its account; the first account when several have it."""
    from ..maintenance_default import _usable, small_models_anywhere

    return next((ref for ref in small_models_anywhere(config)
                 if "haiku" in ref.split("@", 1)[0].lower() and _usable(config, ref, "narrator")), None)


def inherited_model(service: Any, bot_id: str | None) -> Inherited:
    """A private bot's chat goes only to a model chosen for that bot itself. A local bot's
    goes to one the user chose, never online because BawtHub picked it (TASK-4773)."""
    from ...bots import BotManager
    from ...runtime_settings import RuntimeSettingsStore
    from ..jobs.job_model import allowed_companies

    config = service.config
    if bot_id and _is_private(service, bot_id):
        return Inherited(None, why_none="private")
    if chosen := str(RuntimeSettingsStore(config).get_value("global", "*", MODEL_KEY) or "").strip():
        # Never another model in its place: the user chose who gets these chats.
        return Inherited(chosen, "setting") if is_connected(config, chosen) else Inherited(None, why_none="disconnected")
    if bot_id and allowed_companies(config, BotManager(config).get_bot(bot_id)) is not None:
        return Inherited(None, why_none="local")
    haiku = _haiku(config)
    return Inherited(haiku, "haiku") if haiku else Inherited(None, why_none="no_haiku")


def _model_for(service: Any, bot_id: str) -> str | None:
    """The model chosen for this bot, else the inherited one."""
    from ...runtime_settings import RuntimeSettingsStore

    own = str(RuntimeSettingsStore(service.config).get_value("bot", bot_id, MODEL_KEY) or "").strip()
    return own or inherited_model(service, bot_id).model


def _stream_for(service: Any, bot_id: str, prompt: str = PROMPT_KEY,
                chat: Sequence[Mapping[str, str]] = ()) -> Stream | None:
    from ...bots import BotManager
    from ...prompts.text import prompt_text
    from ..usage import utility_usage

    bot = BotManager(service.config).get_bot(bot_id)
    ref = _model_for(service, bot_id) if bot is not None else None
    if not ref:
        return None
    client = _client(service.config, ref)
    system = prompt_text(prompt, bot_id, {"bot_name": bot.name})
    stream = model_stream(client, system, chat)

    def metered(messages: list[dict[str, str]]) -> Iterable[str]:
        # Open on the consuming worker, once per model request, so the existing
        # spend observer sees the job and bot when the final usage arrives.
        inputs = [Message("system", system), *(Message(m["role"], m["content"]) for m in messages)]
        with utility_usage.job_call("narrator", ref, inputs, bot_id=bot_id) as box:
            if getattr(getattr(client, "usage_observer", None), "free", None) is True:
                utility_usage.note_cost(Decimal(0))
            pieces = []
            for piece in stream(messages):
                pieces.append(piece)
                yield piece
            box["reply"] = "".join(pieces)

    return metered


async def answer_once(service: Any, bot_id: str, prompt_key: str, message: str, *, seconds: float) -> str | None:
    """The same model's whole answer to one ``message``; None when there is none in time."""
    def ask() -> str | None:
        stream = _stream_for(service, bot_id, prompt_key)
        return None if stream is None else "".join(stream([{"role": "user", "content": message}]))

    try:
        return await asyncio.wait_for(asyncio.to_thread(ask), seconds)
    except Exception as error:  # noqa: BLE001 - the caller goes on without it
        log.warning("%s was not answered: %s", prompt_key, type(error).__name__)
        return None


@dataclass(frozen=True)
class Running:
    """The turn the bot is still in when the user speaks."""

    untold: str = ""  # of what it wrote
    written: int | None = None  # all it wrote, in UTF-16 units
    steps: Mapping[str, Step] = field(default_factory=dict)


def _narrator(service: Any, *, bot_id: str, user_id: str, session_id: str | None, pronoun: str, said: str = "",
              said_id: str | None = None, memory: ChatMemory | None = None) -> tuple[Narrator, Stream, Running] | None:
    """Narrator with the chat so far, its model, and the turn the bot is still in.
    None when it has no model."""
    from ...bots import BotManager
    from ...calls.narrator_chat import ChatSoFar, chat_so_far, spoke_lately, still_writing
    from ...calls.progress import recorded_steps
    from ...calls.pronouns import bot_pronouns
    from ..jobs.own_model import known_user_name

    bots = BotManager(service.config)
    bot = bots.get_bot(bot_id)
    chat, known, running, listener = ChatSoFar([]), "", Running(), ""
    others: dict[str, str] = {}
    pronoun = "" if pronoun == "they" else pronoun  # the voice backend says that when the voice has no gender
    try:
        chat = chat_so_far(service, bot_id=bot_id, bot_name=bot.name, user_id=user_id, session_id=session_id, said=said,
                           said_id=said_id, heard_since=memory.started if memory else 0.0)
        listener = known_user_name(service, user_id)
    except Exception as error:  # noqa: BLE001 - it can still tell what is new
        log.warning("Narrator starts without the chat: %s", type(error).__name__)
    try:
        if memory:
            memory.forget_unheard(chat.heard)
        if (turn := chat.turn) is not None:
            known, untold = str(turn.response_text or ""), ""
            written = len(known.encode("utf-16-le", "surrogatepass")) // 2
            if memory:
                known, untold = memory.split(turn.id, _epoch(turn.created_at), known)
            running = Running(untold, written, recorded_steps(service._turn_log_store.engine, turn.id))
        chosen = bot_pronouns(service.config)
        others = {other.name: chosen.get(other.slug, "") for other in bots.list_bots()}
        pronoun = chosen.get(bot.slug) or pronoun
    except Exception as error:  # noqa: BLE001 - as above
        log.warning("Narrator starts without what the bot does: %s", type(error).__name__)
    if (stream := _stream_for(service, bot_id, chat=chat.messages)) is None:
        return None
    return Narrator(bot=bot.name, pronoun=pronoun, others=others, listener=listener, named=spoke_lately(chat.messages),
                    history=[*chat.messages, *still_writing(bot.name, known)]), stream, running


def _epoch(when: datetime | None) -> float:
    """Stored in UTC, with or without saying so."""
    return 0.0 if when is None else (when if when.tzinfo else when.replace(tzinfo=timezone.utc)).timestamp()


async def start_narration(service: Any, request: Any, say: Callable[[str, int], None]) -> LiveNarration | None:
    """Narrator for this request, already told what the user said; None when it can't run,
    and then the call speaks the reply itself."""
    said = last_user_text(request.messages) or ""
    bot_id, session_id = request.bot_id or service._default_bot, request.session_id or None
    try:
        user_id = await request_user_id(service.config, request.user)
        memory = _memory((bot_id, user_id, session_id), asyncio.get_running_loop().time())
        made = await asyncio.to_thread(
            _narrator, service, bot_id=bot_id, user_id=user_id, session_id=session_id, pronoun=request.narrator_pronoun,
            said=said, said_id=request.user_message_id, memory=memory)
    except Exception as error:  # noqa: BLE001 - the reply matters more than its short version
        log.warning("Narrator can't start: %s", type(error).__name__)
        return None
    if made is None:
        return None
    narrator, stream, running = made
    now = asyncio.get_running_loop().time()
    narrator.lines, narrator.answers = memory.lines, memory.answers
    memory.started, memory.started_at = time.time(), now
    narration = LiveNarration(stream, say, narrator=narrator)
    if running.written is not None:
        narration.hand_over(running.untold, running.written)
    # The bot takes these words only once its step is over, a minute on.
    narration.feed(UserSaid(said, asks=asks(said), busy=running.written is not None))
    narrator.failed_before({id_: step for id_, step in running.steps.items() if step.error is not None})
    for id_, step in running.steps.items():
        if step.ended is None:
            narrator.feed(StepStarted(id_, step.tool, step.args), now - max(0.0, time.time() - step.since))
    return narration


async def retell(service: Any, *, bot_id: str, user_id: str, session_id: str | None, text: str,
                 pronoun: str, seconds: float) -> str | None:
    """One closing line for ``text``, which the bot wrote and the caller hasn't heard: they
    talked over it, or another turn wrote it. Empty when they were told all of it. None when
    the model failed, and why is logged."""
    def ask() -> str | None:
        made = _narrator(service, bot_id=bot_id, user_id=user_id, session_id=session_id, pronoun=pronoun)
        if made is None:
            raise LookupError("no model")
        narrator, stream, _ = made
        narrator.may_be_told = narrator.named
        narrator.feed(TextDelta(text), 0.0)
        narrator.feed(TurnEnded(), 0.0)
        due = narrator.poll(0.0)
        return "" if due is None else narrator.words("".join(stream(due.messages)))

    try:
        line = await asyncio.wait_for(asyncio.to_thread(ask), seconds)
        if line is None:
            raise ValueError("no words")
    except Exception as error:  # noqa: BLE001 - the call reads it out as written
        log.warning("Narrator couldn't retell what waited (bot=%s): %s", bot_id, str(error) or type(error).__name__)
        return None
    return "" if line == QUIET else line
