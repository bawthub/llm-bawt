"""Which outside companies' AI this server uses, for the iPhone app's permission screen (TASK-4766)."""
from typing import Any

from fastapi import APIRouter

from ..dependencies import get_service
from ..jobs.outside_ai import outside_ai

router = APIRouter()


@router.get("/v1/outside-ai", tags=["System"])
def get_outside_ai() -> dict[str, Any]:
    """The same for everyone signed in: it names companies and bots, never accounts or private bots."""
    return {"companies": outside_ai(get_service().config)}
