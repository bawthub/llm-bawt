"""Usage-only read contract for BawtHub task retros (TASK-2019)."""
from datetime import timedelta
from typing import Literal

from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, model_validator
from sqlalchemy.exc import SQLAlchemyError

from ...bot_tags import BehaviorTag, BotTags
from ...utils.db import get_shared_engine
from ..dependencies import get_service
from ..task_retro_read import (
    MAX_RETRO_LINKS, cached_claude_quota, read_quota_fleet, read_retro_messages, read_retro_turns,
    window_datetime,
)

router = APIRouter()


class RetroLink(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bot_id: str = Field(min_length=1, max_length=128)
    trigger_message_id: str = Field(min_length=1, max_length=128)
    task_ref: str = Field(min_length=1, max_length=128)


class RetroRead(BaseModel):
    model_config = ConfigDict(extra="forbid")
    user_id: str = Field(min_length=1, max_length=128)
    links: list[RetroLink] = Field(default_factory=list, max_length=MAX_RETRO_LINKS)
    task_refs: list[str] | None = Field(default=None, min_length=1, max_length=2)
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    # A caller reading a long range in weekly slices needs the quota week once.
    # "totals" returns the week's fleet spend instead of every one of its turns.
    include_quota: bool | Literal["totals"] = True

    @model_validator(mode="after")
    def bounded_window(self):
        if (self.start is None) != (self.end is None):
            raise ValueError("start and end must be supplied together")
        if self.start is not None and (self.end <= self.start or self.end - self.start > timedelta(days=7)):
            raise ValueError("window must be positive and at most seven days")
        if self.start is None and self.task_refs is None:
            raise ValueError("a task or bounded week is required")
        if not self.user_id.strip():
            raise ValueError("user_id must not be blank")
        return self


@router.post("/v1/task-retros/read", tags=["System"])
def task_retro_read(body: RetroRead) -> JSONResponse:
    tags = BotTags().snapshot()
    if not tags.available:
        raise HTTPException(503, "Bot visibility unavailable")
    bots = sorted(bot for bot in tags.known_bots if not tags.has(bot, BehaviorTag.PRIVATE))
    links = [link.model_dump() for link in body.links if link.bot_id in bots]
    try:
        with get_shared_engine(get_service().config).connect() as conn:
            # Bound query runtime as well as returned rows; no full-turn detail
            # or provider call is hidden behind this aggregate read. A busy week
            # on a cold cache takes over 4 s; BawtHub gives up at 20 s.
            from sqlalchemy import text
            conn.execute(text("SET LOCAL statement_timeout = '15000ms'"))
            result = read_retro_turns(
                conn, user=body.user_id, bots=bots, links=links, refs=body.task_refs,
                start=body.start, end=body.end,
            )
            result.update(read_retro_messages(
                conn, user=body.user_id, bots=bots, refs=body.task_refs,
                start=body.start, end=body.end,
            ))
            snapshot = cached_claude_quota() if body.include_quota else None
            result["claude_quota"] = None
            if snapshot is not None:
                week = {"start": window_datetime(snapshot["start"]),
                        "end": window_datetime(snapshot["fetched_at"])}
                if body.include_quota == "totals":
                    whole = body.start is not None and body.task_refs is None
                    quota = read_quota_fleet(
                        conn, user=body.user_id, bots=bots, **week,
                        access_path=snapshot["access_path"],
                        window=(body.start, body.end, result) if whole else None,
                    )
                else:
                    quota = read_retro_turns(conn, user=body.user_id, bots=bots, links=links, **week)
                result["claude_quota"] = {**snapshot, **quota, "basis": "recorded_visible_user_fleet"}
    except SQLAlchemyError as exc:
        raise HTTPException(503, "Task usage temporarily unavailable") from exc
    # The payload is large: render it here, in the threadpool this sync handler
    # runs in, so FastAPI doesn't serialize it on the event loop. The reads
    # return plain JSON values, so it needs no encoding pass first.
    return JSONResponse(result, headers={"Cache-Control": "no-store"})
