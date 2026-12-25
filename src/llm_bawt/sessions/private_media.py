"""A private session's pictures and files, and deleting them when it ends.

TASK-4167. A screenshot, generated picture or upload has to be stored to be
shown and passed between tools, so a private session's go to their own place in
the media store (``media/assets.py`` ``PRIVATE_PREFIX``): unlisted, uncaptioned
and never shared with an ordinary asset. The app's private sweep deletes them
once ``PRIVATE_HISTORY`` no longer holds the session, however it ended.
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta, timezone
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    from ..task_turn_context import TaskTurnContext

logger = logging.getLogger(__name__)

#: A picture is uploaded before the message that carries it starts a turn, so
#: a new conversation's first upload is kept this long without one.
UNSENT_UPLOAD_GRACE = timedelta(minutes=30)


def private_session_of(context: TaskTurnContext, engine: Any = None) -> str | None:
    """The private session a signed turn runs in, or None for an ordinary one.

    An identity-only turn's own session id is a placeholder, so its turn is
    looked up. Raises when the answer can't be read.
    """
    from .persistence import is_private_session
    from .private_prompts import private_session_of_turn

    if not context.identity_only:
        return context.session_id if is_private_session(context.session_id) else None
    if engine is None:
        from ..utils.config import Config
        from ..utils.db import get_shared_engine

        engine = get_shared_engine(Config())
    return private_session_of_turn(engine, context.turn_id)


def _held(session_id: str) -> bool:
    from .persistence import PRIVATE_HISTORY
    from .private_prompts import PRIVATE_PROMPTS

    return PRIVATE_HISTORY.holds(session_id) or PRIVATE_PROMPTS.waiting(session_id)


def sweep(store: Any = None, *, holds: Callable[[str], bool] = _held, now: datetime | None = None) -> int:
    """Delete the files of every private session that has ended.

    Returns how many were deleted. One that can't be deleted keeps its row, so
    the next sweep tries it again; the others still go, then the error is raised.
    """
    if store is None:
        from ..media import get_media_store

        store = get_media_store()
    if store.db is None:
        return 0
    now = now or datetime.now(timezone.utc)
    deleted, failure = 0, None
    for row in store.db.private_assets():
        session_id = row["storage_key"].split("/")[1]
        if holds(session_id):
            continue
        if row["source"] == "chat_upload" and now - row["created_at"] < UNSENT_UPLOAD_GRACE:
            continue
        try:
            store.delete(row["id"])
            deleted += 1
        except Exception as error:  # noqa: BLE001 - raised below
            failure = error
    if deleted:
        logger.info("Deleted %d files of ended private sessions", deleted)
    if failure is not None:
        raise failure
    return deleted
