"""Which user an MCP tool call belongs to when it doesn't name one (TASK-3807)."""

from __future__ import annotations

from llm_bawt.bot_access import BotAccessError

from ..default_user import default_user_id
from .bot_access_identity import calling_turn, matching_caller


def current_user_id() -> str:
    """The verified caller's user, else the configured default, else ``""``.

    The caller comes first: on an install with several people, the person being
    served owns the result. An install need not configure a default at all.
    """
    try:
        caller = matching_caller()
    except BotAccessError:
        caller = None
    return (caller.user_id if caller else None) or default_user_id()


def current_bot_id() -> str | None:
    """The verified calling bot, if there is one."""
    try:
        caller = matching_caller()
    except BotAccessError:
        return None
    return caller.bot_id if caller else None


def current_private_session() -> str | None:
    """The private session the calling turn runs in, whose files must end with
    it (TASK-4167). None for an ordinary turn or a client without one. Raises
    when it can't be told, so nothing is stored by mistake. Blocking.
    """
    from llm_bawt.sessions.private_media import private_session_of

    context = calling_turn()
    return private_session_of(context) if context is not None else None


def resolve_user_id(user_id: str | None) -> str:
    """Who owns what this call makes: the caller's user, or for a client with no
    signed turn the ``user_id`` it names. Raises when that leaves nobody, or when
    a verified caller names someone else.
    """
    named = (user_id or "").strip() or None
    try:
        caller = matching_caller(user_id=named)
    except BotAccessError as error:
        if error.code == "caller_mismatch":
            raise ValueError("user_id is not the person this turn serves. Leave it out.") from None
        raise ValueError("This request's sign-in could not be verified. Try again in a new turn.") from None
    resolved = (caller.user_id if caller else named) or default_user_id()
    if not resolved:
        raise ValueError(
            "This request isn't linked to a signed-in user. Pass user_id, "
            "or run the tool from a BawtHub chat."
        )
    return resolved
