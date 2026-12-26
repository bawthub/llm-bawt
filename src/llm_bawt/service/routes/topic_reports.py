"""A user's topic report and its controls (TASK-4073).

Every write answers with the same view the live ``topic_report`` event
carries, so the page and the chat card show one state.
"""
from __future__ import annotations

from datetime import UTC, datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Path, Query
from pydantic import BaseModel, ConfigDict, Field

from ...topic_reports import news, store
from ...topic_reports.sources import resolve
from ...user_time_zone import user_time_zone
from ...utils.db import get_shared_engine
from ..dependencies import get_service
from ..jobs.topic_reports import WINDOW, headlines_now, publish, run_soon

router = APIRouter(prefix="/v1/topic-reports", tags=["Topic reports"])
Bot = Annotated[str, Path(min_length=1, max_length=64)]
User = Annotated[str, Query(min_length=1, max_length=100)]


class WatchWrite(BaseModel):
    """Only what changes. Starting needs a topic and time, in the user's own zone unless given."""
    model_config = ConfigDict(extra="forbid")
    state: Literal["on", "paused", "stopped"] | None = None
    topic: str | None = None
    local_time: str | None = None
    timezone: str | None = Field(default=None, max_length=64)
    cadence: Literal["daily", "weekly"] | None = None
    #: Make a report right away, also when the watch was only stopped.
    run_now: bool = False


class PhoneOffer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    declined: bool


def _known(bot_id: str) -> None:
    from ...bots import BotManager

    if BotManager(get_service().config).get_bot(bot_id) is None:
        raise HTTPException(404, "That bot doesn't exist")


@router.get("/topics/check")
def check(topic: Annotated[str, Query(max_length=200)]) -> dict:
    """What a typed topic would find today, before anyone waits a day to learn it finds nothing."""
    try:
        chosen = resolve(store.check_topic(topic))
    except store.WatchError as error:
        raise HTTPException(422, str(error)) from error
    known = {"topic": chosen.id, "label": chosen.label}
    if chosen.sources:
        return {**known, "ready_made": True}
    found = news.check(get_service().config, chosen, now=datetime.now(UTC), window=WINDOW["daily"])
    return {**known, "ready_made": False, "answered": found.answered, "count": len(found.stories)}


@router.get("/{bot_id}")
def read(bot_id: Bot, user_id: User) -> dict:
    with get_shared_engine(get_service().config).connect() as conn:
        return {"report": store.view(conn, bot_id, user_id)}


@router.get("/{bot_id}/headlines")
def headlines(bot_id: Bot, user_id: User) -> dict:
    """What is new since the last report, for someone who asks before the next one."""
    if (found := headlines_now(get_service(), bot_id, user_id)) is None:
        raise HTTPException(422, "There are no daily reports yet.")
    return found


@router.put("/{bot_id}")
def write(bot_id: Bot, user_id: User, body: WatchWrite) -> dict:
    _known(bot_id)
    service = get_service()
    return apply(service, bot_id, user_id, **body.model_dump())


def apply(service, bot_id: str, user_id: str, *, run_now: bool = False, **chosen) -> dict:
    """Start or change a watch; shared with the bot's own tool."""
    engine, now = get_shared_engine(service.config), datetime.now(UTC)
    own_zone = None if chosen.get("timezone") else user_time_zone(service.config, user_id)
    try:
        with engine.begin() as conn:
            if store.get(conn, bot_id, user_id, lock=True) is None:
                if not chosen.get("topic") or not chosen.get("local_time"):
                    raise store.WatchError("Starting reports needs a topic and a time.")
                chosen["timezone"] = chosen.get("timezone") or own_zone
                if not chosen["timezone"]:
                    raise store.WatchError("The user's time zone isn't known yet. Say which one to use.")
                store.start(conn, bot_id=bot_id, user_id=user_id, now=now,
                            **{key: chosen[key] for key in ("topic", "local_time", "timezone")})
                run_now = True
            else:
                store.change(conn, bot_id, user_id, now=now, **chosen)
                if run_now:
                    store.make_due(conn, bot_id, user_id, now=now)
    except store.WatchError as error:
        raise HTTPException(422, str(error)) from error
    if run_now:
        run_soon(service, bot_id, user_id)
    return {"report": publish(engine, bot_id, user_id)}


@router.post("/{bot_id}/retry")
def retry(bot_id: Bot, user_id: User) -> dict:
    """Try now, under a report no source answered."""
    service = get_service()
    engine = get_shared_engine(service.config)
    with engine.begin() as conn:
        store.make_due(conn, bot_id, user_id, now=datetime.now(UTC), only_unanswered=True)
        shown = store.view(conn, bot_id, user_id)
    run_soon(service, bot_id, user_id)
    return {"report": shown}


@router.post("/{bot_id}/opened/{report_id}", status_code=204)
def opened(bot_id: Bot, report_id: Annotated[str, Path(max_length=36)], user_id: User) -> None:
    with get_shared_engine(get_service().config).begin() as conn:
        store.mark_opened(conn, bot_id, user_id, report_id)


@router.put("/{bot_id}/phone-offer")
def phone_offer(bot_id: Bot, user_id: User, body: PhoneOffer) -> dict:
    engine = get_shared_engine(get_service().config)
    with engine.begin() as conn:
        store.set_phone_declined(conn, bot_id, user_id, body.declined)
    return {"report": publish(engine, bot_id, user_id)}
