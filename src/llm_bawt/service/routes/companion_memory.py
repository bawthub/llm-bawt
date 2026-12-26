"""The Memories page: what a bot remembers, how its updates went, and the user's changes.

Switch memory on or off, edit, mute ("don't bring this up"), forget, restore, go
back to an earlier wording, see the messages one came from, have the bot update
now, or decide an update on hold. Forgetting retires a memory; only one already
forgotten can be deleted for good. No chat history is ever touched. Paths sit under ``/v1/memory`` so BawtHub's
voice proxy admits them for operators only; mutations take the same
service-token switch as other memory writes.

Everything is one person's: ``user_id`` is required, and BawtHub's proxy fills it
in from the sign-in and refuses any other (``upstreamUserBinding.ts``). Someone
else's memory is answered like one that doesn't exist.

Every change is also sent to that person's open windows as a
``companion_memory`` event with the changed memories and the new status
(``jobs.memory_update.publish``).
"""
from __future__ import annotations

import re
import time
from typing import Any, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from pydantic import BaseModel, Field, field_validator, model_validator
from starlette.concurrency import run_in_threadpool

from ...memory import companion_memories as memories
from ...memory import memory_pauses
from ...memory import memory_update as updates
from ..dependencies import get_service
from ..jobs import memory_update as job
from .service_auth import read_body, require_mutation_service_token

router = APIRouter()
_MUTATION = [Depends(require_mutation_service_token)]
_BOT = Query(..., min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")
_USER = Query(..., min_length=1, max_length=128, pattern=r"\S", description="Whose memories")
_ID = r"^[A-Za-z0-9-]{1,36}$"
BASE = "/v1/memory/companion/moments"
UPDATE = "/v1/memory/companion/update"
SWITCH = "/v1/memory/companion/switch"


class MomentPatch(BaseModel):
    what: str | None = Field(default=None, max_length=500)
    status: Literal["active", "muted"] | None = None

    @field_validator("what")
    @classmethod
    def _tidy(cls, value: str | None) -> str | None:
        if value is None:
            return None
        value = " ".join(value.split())
        if not value:
            raise ValueError("what must not be blank")
        return value

    @model_validator(mode="after")
    def _something(self) -> MomentPatch:
        if self.what is None and self.status is None:
            raise ValueError("nothing to change")
        return self


class Switch(BaseModel):
    on: bool


def _engine():
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(get_service().config)
    if engine is None:
        raise HTTPException(status_code=503, detail="Memory store unavailable")
    return engine


def _bot(bot_id: str):
    from ...bots import BotManager

    bot = BotManager(get_service().config).get_bot(bot_id)
    if bot is None:
        raise HTTPException(status_code=404, detail="Bot not found")
    return bot


def _known_id(moment_id: str) -> str:
    if not re.fullmatch(_ID, moment_id):
        raise HTTPException(status_code=404, detail="Memory not found")
    return moment_id


def _change(bot_id: str, user_id: str, moment_id: str, make) -> dict[str, Any]:
    """Make the user's change to one memory, show it in open windows and return it."""
    moment_id = _known_id(moment_id)
    with _engine().begin() as conn:
        row = make(conn, bot_id, user_id, moment_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    job.publish(get_service(), _bot(bot_id), user_id, [row])
    return job.for_json(row)


@router.get(BASE, tags=["Memory"])
def list_moments(bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    status = job.status(get_service(), _bot(bot_id), user_id)
    with _engine().connect() as conn:
        rows = [job.for_json(r) for r in memories.for_page(conn, bot_id, user_id)]
    return {"bot_id": bot_id, "status": status,
            "moments": [r for r in rows if r["status"] != "retired"],
            "retired": [r for r in rows if r["status"] == "retired"]}


@router.get(BASE + "/{moment_id}/sources", tags=["Memory"])
def moment_sources(moment_id: str, bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    """The messages it came from that are still in the history."""
    with _engine().connect() as conn:
        found = memories.sources(conn, bot_id, user_id, _known_id(moment_id))
    if found is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return {"id": moment_id, "messages": found}


@router.patch(BASE + "/{moment_id}", tags=["Memory"], dependencies=_MUTATION)
async def patch_moment(moment_id: str, request: Request, bot_id: str = _BOT,
                       user_id: str = _USER) -> dict[str, Any]:
    body = await read_body(request, MomentPatch)
    return await run_in_threadpool(_change, bot_id, user_id, moment_id,
                                   lambda conn, bot, user, mid: memories.edit(
                                       conn, bot, user, mid, what=body.what, status=body.status))


@router.delete(BASE + "/{moment_id}", tags=["Memory"], dependencies=_MUTATION)
def forget_moment(moment_id: str, bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    return _change(bot_id, user_id, moment_id,
                   lambda conn, bot, user, mid: memories.retire(conn, bot, user, mid, by="user"))


@router.post(BASE + "/{moment_id}/restore", tags=["Memory"], dependencies=_MUTATION)
def restore_moment(moment_id: str, bot_id: str = _BOT, user_id: str = _USER,
                   muted: bool = Query(False, description="Bring it back muted")) -> dict[str, Any]:
    return _change(bot_id, user_id, moment_id,
                   lambda conn, bot, user, mid: memories.restore(conn, bot, user, mid, muted=muted))


@router.post(BASE + "/{moment_id}/revert", tags=["Memory"], dependencies=_MUTATION)
def revert_moment(moment_id: str, bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    """Use the wording from before its last change."""
    return _change(bot_id, user_id, moment_id, memories.revert)


@router.delete(BASE + "/{moment_id}/forever", tags=["Memory"], dependencies=_MUTATION)
def delete_moment(moment_id: str, bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    """Delete a forgotten memory for good."""
    moment_id = _known_id(moment_id)
    with _engine().begin() as conn:
        said = memories.delete(conn, bot_id, user_id, moment_id, now=time.time())
        if said is not None:
            updates.drop_from_held(conn, bot_id, user_id, moment_id, said)
    if said is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    job.publish(get_service(), _bot(bot_id), user_id, [], deleted=[moment_id])
    return {"id": moment_id, "deleted": True}


@router.post(UPDATE, tags=["Memory"], status_code=202, dependencies=_MUTATION)
def update_now(bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    """Have the bot go over everything this person and it said until now.

    Progress arrives as ``companion_memory`` events. ``started`` is false while
    one runs, or when they have said nothing since the last.
    """
    from ..tasks import create_memory_update_task

    status = job.status(get_service(), _bot(bot_id), user_id)
    if not status["on"]:
        raise HTTPException(status_code=409, detail="Memory is off for this bot.")
    if not status["can_update"]:
        raise HTTPException(status_code=409, detail=status["cannot_update_reason"])
    start = not status["updating"] and (status["waiting"]["from_you"] > 0 or status["problem"] is not None)
    if start:
        get_service().submit_task(create_memory_update_task(bot_id, user_id, person=user_id, now_too=True))
    return {"bot_id": bot_id, "started": start, "status": status}


@router.post(UPDATE + "/{update_id}/{decision}", tags=["Memory"], dependencies=_MUTATION)
def decide_update(update_id: str, decision: Literal["apply", "discard"], bot_id: str = _BOT,
                  user_id: str = _USER) -> dict[str, Any]:
    """Make exactly the changes an update on hold showed, or none of them."""
    bot = _bot(bot_id)
    with _engine().begin() as conn:
        changes = updates.decide(conn, bot_id, user_id, update_id, go_ahead=decision == "apply", now=time.time())
        changed = memories.for_page(conn, bot_id, user_id, changes.ids) if changes else []
    if changes is None:
        raise HTTPException(status_code=409, detail="This update is no longer on hold.")
    job.publish(get_service(), bot, user_id, changed)
    return {"bot_id": bot_id, "status": job.status(get_service(), bot, user_id),
            "moments": [job.for_json(m) for m in changed]}


@router.put(SWITCH, tags=["Memory"], dependencies=_MUTATION)
async def switch_memory(request: Request, bot_id: str = _BOT, user_id: str = _USER) -> dict[str, Any]:
    """Turn this chat bot's memory on or off, for everyone who talks with it.

    What is said while it is off is never read later.
    """
    from ..schemas import BotProfilePatchRequest, RuntimeSettingUpsertRequest
    from .settings import patch_bot_profile, upsert_runtime_setting

    body = await read_body(request, Switch)
    bot = await run_in_threadpool(_bot, bot_id)
    if bot.bot_type != "chat":
        raise HTTPException(status_code=409, detail="Only chat bots keep memories.")
    await run_in_threadpool(upsert_runtime_setting, RuntimeSettingUpsertRequest(
        scope_type="bot", scope_id=bot.slug, key=memory_pauses.SETTING, value=body.on))
    if body.on and not bot.requires_memory:
        await patch_bot_profile(bot.slug, BotProfilePatchRequest(requires_memory=True), request, user_id)

    def shown() -> dict[str, Any]:
        bot = _bot(bot_id)
        job.publish(get_service(), bot, user_id, [])
        return job.status(get_service(), bot, user_id)

    return {"bot_id": bot_id, "status": await run_in_threadpool(shown)}
