"""``ui_navigate``: move the user's open app view to a page (TASK-2626).

The caller is the signed caller, never the ``bot_id`` argument alone; the
request goes only to that caller's user. See :mod:`llm_bawt.ui_navigation` for
the event and acknowledgement contract.
"""
from __future__ import annotations

import logging

from llm_bawt import ui_navigation as nav
from llm_bawt.bot_access import BotAccessError
from llm_bawt.task_refs import task_ref

from .bot_access_identity import signed_caller
from .call_tools import asked_in, on_call
from .registry import mcp
from .tool_access import Access
from ..redis_clients import connect_async, redis_url

log = logging.getLogger(__name__)

_RESULTS = {
    nav.NAVIGATED: "The user's app view now shows {path}.",
    nav.OFFERED: "The user was not moved; your chat shows them a link to {path}.",
    nav.NO_CLIENT: "No open app window took the request; the user was not moved. "
                   "The link stays in your chat.",
    nav.UNCONFIRMED: "An app window accepted the request but did not confirm the move; "
                     "don't assume the user now sees {path}. The link stays in your chat.",
    nav.NO_PAGE: "The app has no page at {path}, so nothing opened and the user was not moved. "
                 "Use the page's real address.",
}
#: Bare, these mean the calling bot's own page (TASK-4510).
_OWN_PAGES = ("/avatar", "/chat")


async def _publish(event: dict) -> tuple[str, str | None]:
    url = redis_url()
    if not url:
        raise RuntimeError("live events unavailable")
    client = connect_async(url, read_timeout=None)  # waits for the window's answer
    try:
        return await nav.publish_and_wait(client, event)
    finally:
        await client.aclose()


@mcp.tool(
    access=Access.NOT_HISTORY,
    description=(
        "Move the user's app view to an in-app path beside your chat; /avatar shows your avatar, "
        "/chat your chat, /chat/<bot> another bot's. task=TASK-N (no path) opens that card's popup over their page. "
        "Phones move only in a live call with you, else get a link. outcome says if it happened, path where they ended up."
    ),
)
async def ui_navigate(bot_id: str, path: str | None = None, reason: str | None = None,
                      task: str | None = None) -> dict:
    """Move the user's app view to an in-app page beside your chat, or open a task card's popup in place."""
    bot_id = (bot_id or "").strip().lower()
    reason = (reason or "").strip() or None
    if not bot_id or len(bot_id) > 64:
        return {"error": "bot_id must be your bot slug"}
    ref = None
    if task is not None and str(task).strip():
        # A card opens as its popup over the user's current page (TASK-3705);
        # any path is ignored so the page under it stays.
        ref = task_ref(task)
        if ref is None:
            return {"error": "task must be a TASK-N or task id"}
        clean = ""
    else:
        clean = nav.clean_path(path or "")
        if clean is None:
            return {"error": "give task=TASK-N for a card, or path as an in-app path such as /tasks?view=board"}
        if clean in _OWN_PAGES:
            clean = f"{clean}/{bot_id}"
    if reason and len(reason) > nav.MAX_REASON:
        return {"error": f"reason must be at most {nav.MAX_REASON} characters"}
    try:
        caller = signed_caller(bot_id)
    except BotAccessError as error:
        return {"error": error.code}
    try:
        live = bool(caller.user_id) and await on_call(caller.user_id, bot_id)
        _, message_id = await asked_in(caller, live) if caller.user_id else (None, None)
        event = nav.new_event(bot_id=bot_id, user_id=caller.user_id, path=clean, reason=reason, task=ref,
                              on_call=live, message_id=message_id)
        outcome, page = await _publish(event)
    except Exception:
        log.warning("ui_navigate: live publish failed", exc_info=True)
        return {"error": "live events unavailable; the user was not moved"}
    if not ref:
        clean = page or clean  # the page the window ended on, after any redirect
    target = f"the {ref} popup" if ref else clean
    result = {"outcome": outcome, "path": clean or None, "reason": reason,
              "message": _RESULTS[outcome].format(path=target)}
    if ref:
        result["task"] = ref
    return result
