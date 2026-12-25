"""Trusted MCP identity adapters; supplied bad credentials never become anonymous."""
from __future__ import annotations

from contextvars import ContextVar

from agent_bridge.mcp_call_context import LOCAL_MODEL_HEADER

from llm_bawt.bot_access import BotAccessError, TrustedCaller
from llm_bawt.task_turn_context import (
    TASK_TURN_CONTEXT_HEADER, TASK_TURN_CONTEXT_TTL_SECONDS,
    open_task_turn_context,
)
from .approval_interceptor import current_approved_caller_context
from .task_association import current_task_turn_capability

_raw_turn_capability: ContextVar[str | None] = ContextVar("mcp_raw_turn_capability", default=None)
#: Whether the calling turn's model runs locally (LOCAL_MODEL_HEADER).
local_model_turn: ContextVar[bool] = ContextVar("mcp_local_model_turn", default=False)


def calling_turn():
    """The turn this call carries, or None. Raises when its proof doesn't open."""
    raw = _raw_turn_capability.get()
    if raw is None:
        raw = current_task_turn_capability()
    return None if raw is None else open_task_turn_context(raw)


def _current_turn(bot_id: str, user_id: str | None):
    """The calling turn, if this call carries one for that bot/user."""
    try:
        turn = calling_turn()
    except Exception:
        return None
    return turn if turn and turn.bot_id == bot_id and turn.user_id == user_id else None


def current_turn_id(bot_id: str, user_id: str | None) -> str | None:
    """The calling turn's id. An identity-only turn's id is real, only its session isn't."""
    turn = _current_turn(bot_id, user_id)
    return turn.turn_id if turn else None


def current_turn_trigger_message_id(bot_id: str, user_id: str | None) -> str | None:
    """The message that started the calling turn. Real for an identity-only turn, like its id."""
    turn = _current_turn(bot_id, user_id)
    return turn.trigger_message_id if turn else None


def trusted_caller() -> TrustedCaller | None:
    identities: list[TrustedCaller] = []
    try:
        approved = current_approved_caller_context()
        if approved is not None:
            identities.append(TrustedCaller(approved.bot_id, approved.user_id, "approved"))
        # The transport copy preserves malformed/blank/duplicate headers that
        # the older association adapter historically discarded.
        raw = _raw_turn_capability.get()
        if raw is None:
            raw = current_task_turn_capability()
        if raw is not None:
            turn = open_task_turn_context(raw)
            identities.append(TrustedCaller(turn.bot_id, turn.user_id, "turn",
                                             turn.issued_at + TASK_TURN_CONTEXT_TTL_SECONDS))
        for identity in identities:
            identity.validate()
        if len({(identity.bot_id, identity.user_id) for identity in identities}) > 1:
            raise BotAccessError("caller_unavailable")
        return identities[0] if identities else None
    except Exception:
        raise BotAccessError("caller_unavailable") from None


def matching_caller(bot_id: str | None = None, user_id: str | None = None) -> TrustedCaller | None:
    """The verified caller, or None for a client that sent no credential.

    An identity a tool takes as an argument is only a claim. A verified caller
    claiming another bot or user is refused with ``caller_mismatch``, and a
    credential that doesn't open with ``caller_unverified``.
    """
    try:
        caller = trusted_caller()
    except BotAccessError:
        raise BotAccessError("caller_unverified") from None
    if caller is not None and ((bot_id is not None and bot_id != caller.bot_id)
                               or (user_id is not None and user_id != caller.user_id)):
        raise BotAccessError("caller_mismatch")
    return caller


def signed_caller(bot_id: str | None = None, user_id: str | None = None) -> TrustedCaller:
    """:func:`matching_caller` for tools only a verified caller with a user may use."""
    caller = matching_caller(bot_id, user_id)
    if caller is None or not caller.user_id:
        raise BotAccessError("caller_unverified")
    return caller


def identity_only_turn() -> bool:
    """Whether this request's turn capability is a regular chat bot's identity-only one.

    Those turns stand for exactly one signed user, so user-scoped targets must
    be that user. A capability that does not open fails closed.
    """
    raw = _raw_turn_capability.get()
    if raw is None:
        raw = current_task_turn_capability()
    if raw is None:
        return False
    try:
        return bool(open_task_turn_context(raw).identity_only)
    except Exception:
        raise BotAccessError("caller_unavailable") from None


def trusted_session_owner(session_id: str, caller: TrustedCaller | None):
    """Existing verified conversation capability, never an SDK session key.

    trusted_caller() has already checked all supplied identities agree. This
    shortcut proves only the exact conversation the app bound before minting.
    """
    if caller is None:
        return None
    raw = _raw_turn_capability.get()
    if raw is None:
        raw = current_task_turn_capability()
    if raw is None:
        return None
    try:
        turn = open_task_turn_context(raw)
    except Exception:
        raise BotAccessError("caller_unavailable") from None
    if turn.identity_only:  # proves identity, owns no conversation
        return None
    if (session_id == turn.session_id and caller.bot_id == turn.bot_id
            and caller.user_id == turn.user_id):
        return turn.bot_id, turn.user_id
    return None


def strict_header(scope: dict, header: str) -> str | None:
    values = [value for key, value in scope.get("headers", [])
              if key.lower() == header.lower().encode("ascii")]
    if not values:
        return None
    if len(values) != 1:
        return "invalid-duplicate-header"
    try:
        return values[0].decode("ascii")  # blank is supplied, not absent
    except UnicodeDecodeError:
        return "invalid-nonascii-header"


class BotAccessMiddleware:
    """Bind the request's signed turn capability exactly as it was sent."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        turn = _raw_turn_capability.set(strict_header(scope, TASK_TURN_CONTEXT_HEADER))
        local = local_model_turn.set(strict_header(scope, LOCAL_MODEL_HEADER) == "1")
        try:
            await self.app(scope, receive, send)
        finally:
            local_model_turn.reset(local)
            _raw_turn_capability.reset(turn)
