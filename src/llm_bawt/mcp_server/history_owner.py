"""User ownership for ordinary history tools, independent of bot visibility."""
from __future__ import annotations

from llm_bawt.bot_access import BotAccessError
from llm_bawt.bot_access.context import current_bot_access


def history_caller_user(bot_id: str, user_id: str | None) -> str:
    """Resolve only from registered-call authority, never a tool's asserted user."""
    access = current_bot_access()
    if access is None or access.caller is None:
        raise BotAccessError("caller_unavailable")
    access.require_target(bot_id)
    caller = access.caller
    caller.validate()
    if not caller.user_id:
        raise BotAccessError("caller_unavailable")
    if user_id is not None and user_id != caller.user_id:
        raise BotAccessError("access_denied")
    return caller.user_id
