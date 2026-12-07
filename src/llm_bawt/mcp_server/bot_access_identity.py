"""Trusted MCP identity adapters; supplied bad credentials never become anonymous."""
from __future__ import annotations

from contextvars import ContextVar

from llm_bawt.bot_access import BotAccessError, TrustedCaller
from llm_bawt.bot_access.service import (
    SERVICE_HEADER, open_service_capability, open_service_session_owner,
    open_service_native_selected, open_service_runtime_history,
)
from llm_bawt.task_turn_context import (
    TASK_TURN_CONTEXT_HEADER, TASK_TURN_CONTEXT_TTL_SECONDS,
    open_task_turn_context,
)
from .approval_interceptor import current_approved_caller_context
from .task_association import current_task_turn_capability

_service_capability: ContextVar[str | None] = ContextVar("mcp_service_capability", default=None)
_raw_turn_capability: ContextVar[str | None] = ContextVar("mcp_raw_turn_capability", default=None)


def current_turn_trigger_message_id(bot_id: str, user_id: str | None) -> str | None:
    """The calling turn's trigger message, if this call carries a turn for that bot/user."""
    raw = _raw_turn_capability.get()
    if raw is None:
        raw = current_task_turn_capability()
    if raw is None:
        return None
    try:
        turn = open_task_turn_context(raw)
    except Exception:
        return None
    if turn.identity_only or turn.bot_id != bot_id or turn.user_id != user_id:
        return None
    return turn.trigger_message_id or None


def trusted_caller(name: str, arguments: dict) -> TrustedCaller | None:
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
        service = _service_capability.get()
        if service is not None:
            identities.append(open_service_capability(service, name, arguments))
            if open_service_runtime_history(service, name, arguments) and len(identities) != 1:
                # Even matching approved/turn identities cannot launder this
                # runtime-only proof into another caller class.
                raise BotAccessError("caller_unavailable")
        for identity in identities:
            identity.validate()
        if len({(identity.bot_id, identity.user_id) for identity in identities}) > 1:
            raise BotAccessError("caller_unavailable")
        return identities[0] if identities else None
    except Exception:
        raise BotAccessError("caller_unavailable") from None


def service_request() -> bool:
    """Whether this HTTP request carries the app's service capability header.

    Presence only; the tool call itself still opens and verifies it.
    """
    return _service_capability.get() is not None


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


def trusted_session_owner(session_id: str, caller: TrustedCaller | None, *,
                          name: str | None = None, arguments: dict | None = None):
    """Existing verified conversation capability, never an SDK session key.

    trusted_caller() has already checked all supplied identities agree. This
    shortcut proves only the exact conversation the app bound before minting;
    a signed service invocation alone does not prove arbitrary row ownership.
    """
    if caller is None:
        return None
    service = _service_capability.get()
    if (caller.kind == "service" and service is not None and name == "messages_add"
            and arguments is not None and session_id == arguments.get("session_id")):
        owner = open_service_session_owner(service, name, arguments)
        if owner is not None:
            if owner != (caller.bot_id, caller.user_id):
                raise BotAccessError("caller_unavailable")
            return owner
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


def native_selected_constraint(name: str, arguments: dict, access):
    """Private delivery only, after the same authorization used by both guards."""
    service = _service_capability.get()
    if service is None or not open_service_native_selected(service, name, arguments):
        return None
    caller = trusted_caller(name, arguments)  # revalidate class mixing/expiry
    if caller is None or caller.kind != "service" or caller != access.caller:
        raise BotAccessError("caller_unavailable")
    from llm_bawt.memory.message_store import _NativeSelectedOwnerConstraint

    return _NativeSelectedOwnerConstraint(
        arguments["session_id"], caller.bot_id, caller.user_id,
        caller.bot_id in access.private_bots,
    )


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
    """Separate purpose-bound service envelope; no approval/capability bypass."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return
        service = _service_capability.set(strict_header(scope, SERVICE_HEADER))
        turn = _raw_turn_capability.set(strict_header(scope, TASK_TURN_CONTEXT_HEADER))
        try:
            await self.app(scope, receive, send)
        finally:
            _raw_turn_capability.reset(turn)
            _service_capability.reset(service)
