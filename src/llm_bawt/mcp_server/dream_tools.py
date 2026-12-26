"""``dreams`` (TASK-4517): the caller's own dreams with its own user, and a new one on request.

Nothing here writes. A dream on request exists only in the call's result; the
nightly job (``service/jobs/dreams.py``) alone saves dreams.
"""
from __future__ import annotations

import asyncio
import logging
import os
from datetime import UTC, datetime
from typing import Any, Literal

import httpx
from mcp.types import ToolAnnotations

from ..bot_access import BotAccessError
from ..memory import dreams as store
from ..task_turn_context import TASK_TURN_CONTEXT_HEADER
from .bot_access_identity import signed_caller
from .registry import mcp
from .task_association import current_task_turn_capability
from .tool_access import Access

log = logging.getLogger(__name__)

_APP_BASE_URL = os.getenv("LLM_BAWT_APP_BASE_URL", "http://localhost:8642").rstrip("/")
#: A dream is several calls to the bot's model. The chat client waits a little
#: longer (``TOOL_TIMEOUT_SECONDS``), so this tool's own answer arrives.
DREAM_SECONDS = 150
LISTED = 20


def _read(bot_id: str, user_id: str, dream_id: str | None) -> dict[str, Any]:
    from ..user_time_zone import spoken_time, user_time_zone
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    config = Config()
    with get_shared_engine(config).connect() as conn:
        zone = user_time_zone(config, user_id, connection=conn) or "UTC"
        had = store.between(conn, bot_id, user_id)[::-1]

    def when(dream: store.Dream) -> str:
        return spoken_time(datetime.fromtimestamp(dream.at, UTC), zone)

    if dream_id is None:
        return {"total": len(had), "dreams": [
            {"id": d.id[:8], "dreamed": when(d), "gist": d.gist} for d in had[:LISTED]]}
    wanted = dream_id.strip().lower()
    dream = next((d for d in had if wanted == "latest" or len(wanted) >= 8 and d.id.startswith(wanted)), None)
    if dream is None:
        return {"error": "You have had no dreams yet." if not had else "No dream has that id; list them first."}
    return {"id": dream.id[:8], "dreamed": when(dream), "dream": dream.content}


def _dream_now(capability: str | None) -> dict[str, Any]:
    # The app process holds the bot's model; the signed turn says whose dream it is.
    reply = httpx.post(f"{_APP_BASE_URL}/v1/dreams/now", timeout=DREAM_SECONDS,
                       headers={TASK_TURN_CONTEXT_HEADER: capability} if capability else None)
    if reply.status_code == 422:
        return {"error": f"No dream came: {reply.json().get('detail')}."}
    reply.raise_for_status()
    made = reply.json()
    if "prompt" in made:
        return {"write_it_yourself": made["prompt"],
                "message": "Write that dream now and tell it in your reply. It is not saved anywhere."}
    return {"dream": store.told(made["dream"]),
            "message": "You just dreamed this. Tell it now: it is not saved, and you won't have it next turn."}


@mcp.tool(
    access=Access.SELF,  # TASK-4517: the signed caller's own dreams with its own user
    description=(
        "Your night dreams: list them, or read one by id. dream_now: have a new one, only when the "
        "user asks. It can take a minute, so say you're dozing off first; it isn't saved."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
)
async def dreams(
    action: Literal["list", "read", "dream_now"] = "list",
    id: str = "latest",
) -> dict[str, Any]:
    """List or read the caller's night dreams, or have one now."""
    try:
        caller = signed_caller()
    except BotAccessError as error:
        return {"error": f"refused:{error.code}"}
    try:
        if action == "dream_now":
            return await asyncio.to_thread(_dream_now, current_task_turn_capability())
        return await asyncio.to_thread(
            _read, caller.bot_id, caller.user_id, id if action == "read" else None)
    except httpx.TimeoutException:
        return {"error": "The dream took too long and was given up. Say so; the user can ask again."}
    except Exception as error:  # noqa: BLE001 - a database error can carry a dream in its parameters
        log.warning("dreams %s failed: %s", action, type(error).__name__)
        return {"error": "Your dreams can't be reached right now."}
