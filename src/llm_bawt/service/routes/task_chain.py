"""Chain-check input from outside the app (TASK-2700).

``POST /v1/task-chain/events``: a release or restart happened outside the ops
catalog; every card WAITING on that kind is woken once per ``id``.
"""
from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field
from sqlalchemy import text

from ...task_chain.schema import ensure_schema
from ..commit_wake import notify_in_transaction

router = APIRouter()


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


@router.post("/v1/task-chain/events", tags=["Tasks"])
def fire_event(body: ChainEvent):
    """Record a release or restart once; its WAITING cards are woken on the next pass."""
    with _engine().begin() as conn:
        created = conn.execute(text(
            "INSERT INTO task_chain_events (id, kind, note) VALUES (:id, :kind, :note)"
            " ON CONFLICT DO NOTHING"),
            {"id": f"api:{body.id}", "kind": body.kind, "note": body.note}).rowcount
        notify_in_transaction(conn, "task_chain")
    return {"id": f"api:{body.id}", "created": bool(created)}


__all__ = ["router"]
