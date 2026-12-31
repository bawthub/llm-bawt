"""``bug_report`` (TASK-4919): draft a bug report about BawtHub for the user to send, or not.

Nothing leaves this install here. The chat shows the draft in a popup, and only the signed-in person's
Send there (``service/routes/bug_report_drafts.py``) sends it.
"""
from __future__ import annotations

import asyncio
import logging
from typing import Any

from mcp.types import ToolAnnotations
from sqlalchemy.exc import SQLAlchemyError

from ..bot_access import BotAccessError
from .bot_access_identity import signed_caller
from .registry import mcp
from .tool_access import Access

log = logging.getLogger(__name__)


def _state(row: dict[str, Any]) -> str:
    known = {"received": "sent, not looked at yet", "reproduced": "sent, confirmed as a bug", "planned": "sent, a fix is planned",
             "fixed": "sent, fixed" + (f" in BawtHub {row['fixed_in']}" if row.get("fixed_in") else ""),
             "closed": "sent, closed without a fix"}
    return known.get(row["known_state"] or "", "sent") if row["state"] == "sent" else {
        "draft": "waiting for the user", "declined": "the user said no", "unsure": "sent, but not confirmed yet"}[row["state"]]


def _list(user_id: str, bot_id: str) -> dict[str, Any]:
    from ..bug_reports import drafts
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    with get_shared_engine(Config()).connect() as conn:
        rows = drafts.listing(conn, user_id, bot_id)
    return {"reports": [{"receipt": row["receipt"], "title": row["title"], "state": _state(row),
                         "written": row["created_at"].date().isoformat()} for row in rows]}


def _draft(user_id: str, bot_id: str, texts: dict[str, str], user_asked: bool) -> dict[str, Any]:
    from ..agent_backends.installation_context import installation_origin
    from ..bug_reports import clean, drafts
    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    engine = get_shared_engine(Config())
    with engine.begin() as conn:
        cleaner = clean.cleaner(conn, installation_origin())
        cleaned = {name: cleaner.field(name, value) for name, value in texts.items()}
        before = None if user_asked else drafts.earlier(conn, user_id, cleaned)
        if before:
            if before["state"] == "declined":
                return {"status": "declined", "message": "The user already said no to reporting this. Don't bring it up again."}
            return {"status": "already_reported", "message": "This bug already has a report. Don't write another."}
        try:
            receipt = drafts.draft(conn, cleaner, user_id=user_id, bot_id=bot_id, texts=cleaned)
        except drafts.DraftError:
            return {"error": "A report needs a title and what happened."}
    drafts.announce(engine, receipt, new=True)
    return {"status": "drafted", "receipt": receipt, "message":
            "The user now has it in a popup to edit, send or refuse. It is not sent. Say so in a sentence and carry on; don't ask again."}


@mcp.tool(
    access=Access.SELF,  # TASK-4919: the signed caller's own reports, for its own user
    description=(
        "Draft a BawtHub bug report; the user sends or refuses. Offer once, only for "
        "its own faults; never quote chat. No arguments: past reports."
    ),
    annotations=ToolAnnotations(readOnlyHint=False, destructiveHint=False, openWorldHint=False),
)
async def bug_report(
    title: str = "",
    happened: str = "",
    asked: str = "",
    expected: str = "",
    error: str = "",
    user_asked: bool = False,
) -> dict[str, Any]:
    """Draft a BawtHub bug report, or list earlier ones."""
    try:
        caller = signed_caller()
    except BotAccessError as refused:
        return {"error": f"refused:{refused.code}"}
    texts = {"title": title, "asked": asked, "happened": happened, "expected": expected, "error": error}
    try:
        if not any(value.strip() for value in texts.values()):
            return await asyncio.to_thread(_list, caller.user_id, caller.bot_id)
        return await asyncio.to_thread(_draft, caller.user_id, caller.bot_id, texts, user_asked)
    except SQLAlchemyError as failed:
        log.warning("bug_report failed: %s", type(failed).__name__)
        return {"error": "Bug reports can't be reached right now."}
