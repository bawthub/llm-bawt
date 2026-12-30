"""A call a live speech model answers (TASK-4246): what the voice backend needs, and what a bot's page offers.

* ``GET /v1/live-voice/options``: the model, its voices and its price.
* ``GET /v1/narrator-model``: what Narrator uses where no model is chosen, for a bot or for all.
* ``GET /v1/bots/{bot_id}/call-pickup``: what a call moved to this bot says at once.

The rest are for the voice backend, service bearer only:

* ``POST /v1/internal/live-voice/start``: who to be and the recent chat; 404 when
  the bot isn't set up for it and the call didn't ask with ``narrator: true``.
* ``POST /v1/internal/live-voice/lines``: keep one line no turn saved.
* ``POST /v1/internal/live-voice/screen/decide``: what the words ask to see, or what the bot
  is doing if they ask that, when the call can answer by itself. Changes nothing.
* ``POST /v1/internal/live-voice/screen/act``: do it, keep both lines, and give what to say.
* ``POST /v1/internal/live-voice/usage``: the call's running time, charged.
* ``POST /v1/internal/live-voice/hold``: any call, live model or not: keep new
  work from other bots back while the caller talks or waits for an answer.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import asdict
from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from llm_bawt.calls import handover, live_voice, live_voices, progress, screen
from llm_bawt.delivery import live_call_hold
from llm_bawt.memory.message_store import SessionOwnerDenied
from llm_bawt.service.dependencies import get_service, require_known_bot
from llm_bawt.service.calls.narration import Inherited, answer_once, inherited_model, is_connected, retell
from llm_bawt.service.usage.live_voice import ACCESS_PATH, USD_PER_MINUTE, charge_call
from llm_bawt.sessions.persistence import persistence_for_session
from llm_bawt.sessions.private_streams import NotListed, writing_turn

from .service_auth import read_body, require_service_token

log = logging.getLogger(__name__)

DECIDE_SECONDS = 1.5  # then the bot has the words
RETELL_SECONDS = 5.0
ACT_WITHIN_SECONDS = 4.0  # a move that starts later could undo what they asked for since

router = APIRouter(prefix="/v1/internal/live-voice", dependencies=[Depends(require_service_token)],
                   tags=["Internal"])
options_router = APIRouter(tags=["System"])


@options_router.get("/v1/live-voice/options")
async def options():
    """What a bot's calls can be switched to. ``provider`` is the connection it needs."""
    rate = USD_PER_MINUTE.get(live_voices.MODEL)
    return {
        "model": live_voices.MODEL,
        "provider": ACCESS_PATH,
        "usd_per_minute": None if rate is None else float(rate),
        "default_voice": live_voices.DEFAULT_VOICE,
        "voices": [asdict(voice) for voice in live_voices.VOICES],
    }


@options_router.get("/v1/narrator-model")
def narrator_model(bot_id: str | None = None, model: str | None = None):
    """What Narrator would use for the bot, or for all: its own ``model``, else the inherited one.
    ``model`` names its account too; ``why_none`` says why there is none."""
    service = get_service()
    slug = (bot_id or "").strip().lower() or None
    require_known_bot(slug, service.config)
    if model:
        return asdict(Inherited(model, "own") if is_connected(service.config, model) else Inherited(None, why_none="disconnected"))
    return asdict(inherited_model(service, slug))


@options_router.get("/v1/bots/{bot_id}/call-pickup")
def call_pickup(bot_id: str):
    """What a call says when it is moved to this bot, by whether the bot is in a turn."""
    service = get_service()
    slug = bot_id.strip().lower()
    require_known_bot(slug, service.config)
    turns = service._turn_log_store
    busy = turns.active_turn_for_bot(slug) is not None
    name = handover.display_names(turns.engine, [slug]).get(slug)
    return {"line": handover.pickup_line(slug, name, busy=busy), "in_turn": busy}


class CallScope(BaseModel):
    bot_id: str = Field(min_length=1, max_length=128)
    user_id: str = Field(min_length=1, max_length=128)
    session_id: str | None = Field(None, max_length=36)


class CallStart(CallScope):
    narrator: bool = False  # the call asked for Narrator, whatever the bot's setting
    pronoun: Literal["she", "he", "they"] = "they"  # by the bot's own voice


class CallLine(CallScope):
    id: str = Field(pattern=live_voice.LINE_ID)
    role: Literal["user", "assistant"]
    content: str = Field(min_length=1, max_length=20_000)
    timestamp: float = Field(gt=0, allow_inf_nan=False)
    after: str | None = Field(None, max_length=64)
    tells: str | None = Field(None, max_length=36)  # the message whose reply it tells


class ScreenWords(CallScope):
    text: str = Field(min_length=1, max_length=20_000)


class Unheard(CallScope):
    text: str = Field(min_length=1, max_length=65_536)
    pronoun: Literal["she", "he", "they"] = "they"


class ScreenAct(ScreenWords):
    id: str = Field(pattern=r"^[0-9a-f]{27}$")  # both lines' ids come from it, so a repeat saves nothing twice
    choice: screen.Choice


class CallUsage(BaseModel):
    call_id: str = Field(min_length=1, max_length=58)
    bot_id: str = Field(min_length=1, max_length=128)
    model: str = Field(min_length=1, max_length=128)
    seconds: float = Field(ge=0, le=86_400, allow_inf_nan=False)
    started_at: float = Field(gt=0, allow_inf_nan=False)


class CallHold(BaseModel):
    bot_id: str = Field(min_length=1, max_length=128)
    call_id: str = Field(min_length=1, max_length=64)
    seconds: float = Field(ge=0, le=live_call_hold.MAX_SECONDS, allow_inf_nan=False)  # 0 lets go


async def _checked(scope: CallScope) -> dict:
    """The scope as arguments, once its bot is known and its thread is the caller's."""
    from .sessions import _owned_session_or_404

    bot_id = scope.bot_id.strip().lower()
    await run_in_threadpool(require_known_bot, bot_id, get_service().config)
    if scope.session_id:
        await _owned_session_or_404(scope.session_id, bot_id, scope.user_id)
    return {"bot_id": bot_id, "user_id": scope.user_id, "session_id": scope.session_id or None}


@router.post("/start")
async def start(request: Request):
    body = await read_body(request, CallStart)
    scope = await _checked(body)
    info = await run_in_threadpool(lambda: live_voice.start_info(
        get_service(), **scope, asked=body.narrator, pronoun=body.pronoun))
    if info is None:
        raise HTTPException(404, "live_voice_off")
    return info


@router.post("/lines")
async def save_line(request: Request):
    line = await read_body(request, CallLine)
    await _keep(await _checked(line), message_id=line.id, role=line.role, content=line.content,
                timestamp=min(line.timestamp, time.time()), after=line.after, tells=line.tells)
    return {"id": line.id}


async def _keep(scope: dict, **line) -> None:
    sink = await run_in_threadpool(persistence_for_session, scope["session_id"])
    try:
        async with writing_turn(sink, live_voice.call_turn(scope["session_id"])) as is_open:
            if is_open:  # a private session that has ended keeps nothing more
                await run_in_threadpool(lambda: live_voice.save_line(
                    get_service(), **scope, **line))
    except SessionOwnerDenied:
        raise HTTPException(404, "Session not found") from None
    except NotListed:
        raise HTTPException(503, "Try again") from None


def _listed(scope: dict, rows: list, pages: list) -> list[screen.Item]:
    """What this caller could mean. Other private bots are left out."""
    from llm_bawt.bot_tags import BotTags
    from llm_bawt.playground.store import PlaygroundStore

    bot_id, engine = scope["bot_id"], get_service()._turn_log_store.engine
    tags = BotTags(engine).snapshot()
    return screen.listed(
        rows, bot_id=bot_id, pages=pages,
        artifacts=PlaygroundStore(engine).list(scope["user_id"], bot_id=bot_id, limit=screen.MAX_ARTIFACTS),
        bots=handover.display_names(engine, (tags.known_bots - tags.private_bots) | {bot_id}))


async def _doing(scope: dict, rows: list, said: str) -> screen.Choice | None:
    """What the bot is doing, when that is asked while it is at work here."""
    def work() -> str | None:
        turns = get_service()._turn_log_store
        turn = progress.running_turn(turns, rows, bot_id=scope["bot_id"], user_id=scope["user_id"])
        return turn and progress.question(said, turn, progress.recorded_steps(turns.engine, turn.id))

    if not progress.may_ask(said) or not (asked := await run_in_threadpool(work)):
        return None
    line = progress.parse(await answer_once(
        get_service(), scope["bot_id"], progress.PROMPT_KEY, asked, seconds=DECIDE_SECONDS))
    return screen.Choice(do="tell", line=line[:400]) if line else None


async def _to_show(scope: dict, rows: list, said: str) -> screen.Choice | None:
    """What they want on the screen, if that is what they ask."""
    rows = [row for row in rows if screen.from_the_bot(row)]
    if not screen.may_ask(said, rows):
        return None
    items = await run_in_threadpool(_listed, scope, rows, await screen.app_pages())
    answer = await answer_once(get_service(), scope["bot_id"], screen.PROMPT_KEY,
                               screen.question(said, rows, items), seconds=DECIDE_SECONDS)
    return screen.parse(answer, items)


@router.post("/retell")
async def retell_unheard(request: Request):
    """Narrator's line for something the bot wrote that a call has yet to tell."""
    body = await read_body(request, Unheard)
    line = await retell(get_service(), **await _checked(body), text=body.text, pronoun=body.pronoun,
                        seconds=RETELL_SECONDS)
    if line is None:
        raise HTTPException(503, "Narrator's model gave no line")
    return {"say": line}


@router.post("/screen/decide")
async def decide_screen(request: Request):
    body = await read_body(request, ScreenWords)
    scope = await _checked(body)
    rows = await run_in_threadpool(lambda: live_voice.chat_rows(get_service(), **scope))
    # Side by side: the caller waits for one answer's time, also when words like
    # "show me the progress report" could be either.
    line, shown = await asyncio.gather(_doing(scope, rows, body.text), _to_show(scope, rows, body.text))
    choice = line or shown
    return {"choice": choice.model_dump() if choice else None}


@router.post("/screen/act")
async def act_on_screen(request: Request):
    body = await read_body(request, ScreenAct)
    scope = await _checked(body)

    async def keep(number: int, role: str, content: str, **where) -> None:
        try:
            await _keep(scope, message_id=f"lv-app-{body.id}{number}", role=role, content=content,
                        timestamp=time.time(), **where)
        except Exception as error:  # noqa: BLE001 - the caller must still get, and hear, what they asked for
            log.warning("What was asked of a call was not kept: %s", type(error).__name__)

    began = time.monotonic()
    joins = await _reply_in_progress(scope)
    await keep(0, "user", body.text, joins=joins)
    if time.monotonic() - began > ACT_WITHIN_SECONDS:
        raise HTTPException(503, "Too late")
    said, kept = await screen.act(body.choice, bot_id=scope["bot_id"], user_id=scope["user_id"])
    await keep(1, "assistant", kept, tells=joins and joins[0])
    return {"say": said}


async def _reply_in_progress(scope: dict) -> tuple[str, int | None] | None:
    """The message whose reply the bot is writing in this chat, and how much there is of it."""
    service = get_service()
    try:
        rows = await run_in_threadpool(lambda: live_voice.chat_rows(service, **scope))
        turn = await run_in_threadpool(lambda: progress.running_turn(
            service._turn_log_store, rows, bot_id=scope["bot_id"], user_id=scope["user_id"]))
        if turn is None:
            return None
        subscriber = service._redis_subscriber
        offset = subscriber and await subscriber.turn_text_offset(turn.bot_id, turn.user_id, turn.id)
        return turn.trigger_message_id, offset
    except Exception as error:  # noqa: BLE001 - only where the lines are shown depends on it
        log.warning("Not known which reply a call's line belongs to: %s", type(error).__name__)
        return None


@router.post("/usage")
async def report_usage(request: Request):
    usage = await read_body(request, CallUsage)
    engine = get_service()._turn_log_store.engine
    facts = {**usage.model_dump(), "bot_id": usage.bot_id.strip().lower()}
    cost = await run_in_threadpool(lambda: charge_call(engine, **facts))
    return {"cost_usd": None if cost is None else float(cost)}


@router.post("/hold")
async def hold_deliveries(request: Request):
    body = await read_body(request, CallHold)
    bot_id = body.bot_id.strip().lower()
    free = live_call_hold.hold(bot_id, body.call_id, body.seconds)
    if free:
        get_service().dispatcher.wake(bot_id)
    return {"held": not free}
