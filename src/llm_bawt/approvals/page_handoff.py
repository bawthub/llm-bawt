"""A page that asks "are you human" is shown live to the user, who answers it himself (TASK-4620).

The tool process holds the browser and the web process holds the user's connection,
so what passes between them goes through Redis:

- the record ``page-handoff:<id>``: whose it is, which site, until when, how it ended;
- pictures on one channel, the user's taps and typing on another. Both are only
  published: nothing he types, and no picture, is ever stored or logged.

The first end wins. ``OPEN`` keeps the id until the bot was told how it ended
(:mod:`llm_bawt.service.user_requests.page_handoffs`).
"""
from __future__ import annotations

import json
import re
import time
from collections.abc import Mapping
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from .needs_you import Question

#: ``part`` is BawtHub's ``PAGE_PART``.
QUESTION = Question(label="Show you're human", part="page-handoff",
                    step="Tap the check in the picture. The bot carries on by itself.")

WAIT_SECONDS = 15 * 60
#: How long after its time a record still says how it ended.
KEEP_SECONDS = 24 * 3600
#: A page whose browser process never ended it is ended for it after this.
GRACE_SECONDS = 30

WAITING = "waiting"
CLEARED, DONE, CANCELLED, EXPIRED, LOST = "cleared", "done", "cancelled", "expired", "lost"

OPEN = "page-handoff:open"
ENDED = "page-handoff:ended"
_ID = re.compile(r"^[0-9a-f]{32}$")

KEYS = ("Enter", "Backspace", "Delete", "Tab", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight")
Share = Annotated[float, Field(ge=0, lt=1, allow_inf_nan=False)]


class Input(BaseModel):
    """One thing the user did. ``x`` and ``y`` are shares of the picture's width and height;
    ``t`` is when a pointer did it, in milliseconds on the clock of their window."""

    model_config = ConfigDict(extra="forbid")

    type: Literal["down", "move", "up", "wheel", "text", "key"]
    x: Share | None = None
    y: Share | None = None
    t: Annotated[float, Field(ge=0, allow_inf_nan=False)] | None = None
    dy: Annotated[float, Field(ge=-3, le=3, allow_inf_nan=False)] | None = None
    text: Annotated[str, StringConstraints(min_length=1, max_length=500)] | None = None
    key: Literal[KEYS] | None = None

    @model_validator(mode="after")
    def _complete(self) -> Input:
        needs = {"wheel": ("x", "y", "dy"), "text": ("text",), "key": ("key",)}.get(self.type, ("x", "y", "t"))
        given = {name for name in ("x", "y", "t", "dy", "text", "key") if getattr(self, name) is not None}
        if given != set(needs):
            raise ValueError(f"{self.type} takes {', '.join(needs)}")
        if self.text and not self.text.isprintable():
            raise ValueError("text must be printable")
        return self


def valid_id(value: str) -> bool:
    return bool(_ID.match(value or ""))


def record_key(handoff_id: str) -> str:
    return f"page-handoff:{handoff_id}"


def view_channel(handoff_id: str) -> str:
    return f"page-handoff:{handoff_id}:view"


def input_channel(handoff_id: str) -> str:
    return f"page-handoff:{handoff_id}:input"


async def create(client: Any, handoff_id: str, record: Mapping[str, str | int]) -> None:
    async with client.pipeline(transaction=True) as pipe:
        pipe.hset(record_key(handoff_id), mapping=dict(record))
        pipe.expire(record_key(handoff_id), int(record["until"] - time.time()) + KEEP_SECONDS)
        pipe.sadd(OPEN, handoff_id)
        await pipe.execute()


async def read(client: Any, handoff_id: str) -> dict[str, str] | None:
    return await client.hgetall(record_key(handoff_id)) or None


def state_of(record: Mapping[str, str]) -> str:
    return record.get("ended") or WAITING


async def finish(client: Any, handoff_id: str, state: str) -> bool:
    """End it. False when it already had ended, or is unknown."""
    if not await client.exists(record_key(handoff_id)):
        return False
    if not await client.hsetnx(record_key(handoff_id), "ended", state):
        return False
    await client.publish(view_channel(handoff_id), json.dumps({"type": "state", "state": state}))
    await client.rpush(ENDED, handoff_id)
    return True


async def send(client: Any, handoff_id: str, message: Mapping[str, Any]) -> bool:
    """Pass something to the browser. False when nothing holds the page any more."""
    if await client.publish(input_channel(handoff_id), json.dumps(message)):
        return True
    await finish(client, handoff_id, LOST)
    return False
