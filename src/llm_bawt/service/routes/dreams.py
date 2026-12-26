"""A dream on request (TASK-4517), for the ``dreams`` tool. It is returned, never saved."""
from __future__ import annotations

import logging

from fastapi import APIRouter, HTTPException, Request

from ...task_turn_context import TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context
from ..dependencies import get_service
from ..jobs.dreams import dream_on_request

log = logging.getLogger(__name__)
router = APIRouter(prefix="/v1/dreams", tags=["Dreams"])


@router.post("/now")
def dream_now(request: Request) -> dict[str, str]:
    """``{"dream"}``, or ``{"prompt"}`` for a bot whose model can't be called alone.

    The signed turn alone says which bot dreams about whom.
    """
    from ...memory.dream_recipe import DreamFailed

    try:
        turn = open_task_turn_context(request.headers.get(TASK_TURN_CONTEXT_HEADER))
    except TaskTurnContextError as error:
        raise HTTPException(403, "a signed turn is required") from error
    try:
        return dream_on_request(get_service(), turn.bot_id, turn.user_id)
    except DreamFailed as error:
        raise HTTPException(422, str(error)) from error
    except Exception as error:  # noqa: BLE001 - its text can carry the dream or the chat
        log.warning("Dream on request for bot %s failed: %s", turn.bot_id, type(error).__name__)
        raise HTTPException(502, "the bot's model didn't answer") from None
