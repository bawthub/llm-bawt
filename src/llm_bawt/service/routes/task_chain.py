"""Chain-check inputs from outside the app (TASK-2700).

* ``POST /v1/task-chain/holds``: a runner the app can't see (a host job
  queue, a CI run) registers that it is working on a card until it finishes or
  ``ttl_seconds`` pass. Idempotent per ``(source, ref)``.
* ``POST /v1/task-chain/holds/release``: the runner finished. Its own result
  delivery is the card's next event from here on.
* ``POST /v1/task-chain/events``: a release or restart happened outside the
  ops catalog; every card WAITING on that kind is woken once per ``id``.
"""
from __future__ import annotations

import uuid
from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from ...task_chain.schema import ensure_schema
from ...turn_task import normalize_task_ref
from ..commit_wake import notify_in_transaction

router = APIRouter()

MAX_TTL_SECONDS = 7 * 24 * 3600


class HoldCreate(BaseModel):
    task_id: str = Field(min_length=1, max_length=128)
    source: str = Field(min_length=1, max_length=64)
    ref: str = Field(min_length=1, max_length=200)
    ttl_seconds: int = Field(ge=60, le=MAX_TTL_SECONDS)
    bot_id: str | None = Field(default=None, max_length=128)
    note: str | None = Field(default=None, max_length=500)


class HoldRelease(BaseModel):
    source: str = Field(min_length=1, max_length=64)
    ref: str = Field(min_length=1, max_length=200)


class ChainEvent(BaseModel):
    id: str = Field(min_length=1, max_length=150)
    kind: Literal["release", "restart"]
    note: str | None = Field(default=None, max_length=500)


def _engine():
    from ..dependencies import get_service

    dispatcher = getattr(get_service(), "_inter_bot_dispatcher", None)
    engine = getattr(getattr(dispatcher, "store", None), "engine", None)
    if engine is None or engine.dialect.name != "postgresql":
        raise HTTPException(status_code=503, detail="chain check unavailable")
    ensure_schema(engine)
    return engine


@router.post("/v1/task-chain/holds", tags=["Tasks"])
async def create_hold(body: HoldCreate):
    """Register (or extend) a runner's hold on a card."""
    task_ref = normalize_task_ref(body.task_id)
    if not task_ref:
        raise HTTPException(status_code=422, detail="task_id is required")
    with _engine().begin() as conn:
        row = conn.execute(text("""
            INSERT INTO task_chain_holds (id, task_ref, bot_id, source, ref, note, expires_at)
            VALUES (:id, :task, :bot, :source, :ref, :note, now() + make_interval(secs => :ttl))
            ON CONFLICT (source, ref) DO UPDATE SET
              expires_at = EXCLUDED.expires_at, note = COALESCE(EXCLUDED.note, task_chain_holds.note),
              expiry_checked_at = NULL
            WHERE task_chain_holds.released_at IS NULL
            RETURNING id, task_ref, expires_at, released_at
        """), {"id": uuid.uuid4().hex, "task": task_ref, "bot": (body.bot_id or "").strip().lower() or None,
               "source": body.source, "ref": body.ref, "note": body.note, "ttl": body.ttl_seconds}).mappings().first()
        notify_in_transaction(conn, "task_chain")
    if row is None:
        raise HTTPException(status_code=409, detail="this hold was already released")
    return {"id": row["id"], "task_id": row["task_ref"], "expires_at": row["expires_at"].isoformat()}


@router.post("/v1/task-chain/holds/release", tags=["Tasks"])
async def release_hold(body: HoldRelease):
    """Mark a runner's hold finished. Releasing twice, or an unknown hold, is a no-op."""
    with _engine().begin() as conn:
        released = conn.execute(text(
            "UPDATE task_chain_holds SET released_at = now()"
            " WHERE source = :source AND ref = :ref AND released_at IS NULL"),
            {"source": body.source, "ref": body.ref}).rowcount
    return {"released": bool(released)}


@router.post("/v1/task-chain/events", tags=["Tasks"])
async def fire_event(body: ChainEvent):
    """Record a release or restart once; its WAITING cards are woken on the next pass."""
    with _engine().begin() as conn:
        created = conn.execute(text(
            "INSERT INTO task_chain_events (id, kind, note) VALUES (:id, :kind, :note)"
            " ON CONFLICT DO NOTHING"),
            {"id": f"api:{body.id}", "kind": body.kind, "note": body.note}).rowcount
        notify_in_transaction(conn, "task_chain")
    return {"id": f"api:{body.id}", "created": bool(created)}


__all__ = ["router"]
