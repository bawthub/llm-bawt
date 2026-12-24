"""Who is sending an inter-bot message (TASK-1241).

The sender is an identity claim, so it comes from server-signed context
whenever one exists, never from a model-supplied argument. ``sender_bot_id``
is only a fallback for callers that have no signed turn (external MCP clients,
backends that do not forward the capability). Those callers must name
themselves explicitly, and the delivery route still has to resolve that name
to a real bot.

TASK-4114: a signed caller naming another bot is never an error. The write goes
under the signed caller and the tool's result says so in ``identity_note``.

TASK-1362: an agent outside the family (no signed turn, no bot of its own to
name) is represented by a bot tagged ``external`` AND ``inactive``. When the
caller opts in (``bots_send_message`` only) and there is no capability header
at all, exactly one such bot becomes the default sender. A header that is
present but does not open never reaches that default: the caller had a turn
and lost it, so guessing an identity for it would be wrong.
"""

from __future__ import annotations

import inspect
import logging
from collections.abc import Callable
from contextvars import ContextVar
from dataclasses import dataclass
from functools import wraps
from typing import Any

from ..task_turn_context import TaskTurnContextError

logger = logging.getLogger(__name__)

# Placeholders that mean "nobody". They never count as an explicit sender.
_UNATTRIBUTED = frozenset({"", "unknown"})

_REQUIRED_MESSAGE = (
    "No signed caller context is available, so sender_bot_id is "
    "required and must be your bot id; the message was not sent"
)


class SenderIdentityError(ValueError):
    """The call has no trustworthy bot to record it under."""


_ID_FIELDS = frozenset({"bot_id", "sender_bot_id"})
# The running tool call's note; a one-key dict so nested tasks share it.
_call_note: ContextVar[dict[str, str] | None] = ContextVar("mcp_identity_note", default=None)


def set_identity_note(text: str) -> None:
    """Tell this tool call's caller how a wrong bot id was corrected."""
    if (note := _call_note.get()) is not None:
        note["identity_note"] = text


def with_identity_note(fn):
    """``fn``, with any identity note merged into its dict result."""
    signature = inspect.signature(fn, eval_str=True)
    if not _ID_FIELDS & set(signature.parameters):
        return fn

    @wraps(fn)
    async def noted(*args, **kwargs):
        note: dict[str, str] = {}
        token = _call_note.set(note)
        try:
            result = fn(*args, **kwargs)
            if inspect.isawaitable(result):
                result = await result
        finally:
            _call_note.reset(token)
        return {**result, **note} if note and isinstance(result, dict) else result

    noted.__signature__ = signature
    noted.__annotations__ = inspect.get_annotations(fn, eval_str=True)
    return noted


@dataclass(frozen=True)
class _SignedCaller:
    """What server-owned context says about the caller."""

    bot_id: str | None
    # A capability header arrived but did not open (invalid, expired, malformed).
    capability_rejected: bool = False


def _normalize(value: str | None) -> str:
    return str(value or "").strip().lower()


def _signed_caller() -> _SignedCaller:
    """The calling bot from server-owned context, if any.

    An approved call replays later in the app process with no turn-scoped
    capability, so its original caller travels in the approval context.
    """
    from .approval_interceptor import current_approved_caller_context
    from .task_association import current_task_turn_context, task_turn_capability_header_present

    approved = current_approved_caller_context()
    if approved is not None and _normalize(approved.bot_id):
        return _SignedCaller(_normalize(approved.bot_id))
    try:
        return _SignedCaller(_normalize(current_task_turn_context().bot_id) or None)
    except TaskTurnContextError:
        # A blank or undecodable header binds as no capability but still
        # counts as presented.
        return _SignedCaller(None, capability_rejected=task_turn_capability_header_present())


def _external_default_from(tags) -> str:
    """The one bot tagged external AND inactive in ``tags``, or SenderIdentityError.

    Chosen by tag from one validated snapshot, never by slug.
    """
    from ..bot_tags import BehaviorTag

    candidates = sorted(
        bot for bot in tags.known_bots
        if tags.has(bot, BehaviorTag.EXTERNAL) and tags.has(bot, BehaviorTag.INACTIVE)
    )
    if len(candidates) == 1:
        return candidates[0]
    if not candidates:
        raise SenderIdentityError(
            "No signed caller context is available and no outside-agent bot is "
            "set up, so the message was not sent. Pass sender_bot_id with your "
            "own bot id, or create a bot for outside agents and tag it both "
            "'external' and 'inactive'."
        )
    raise SenderIdentityError(
        "No signed caller context is available and several outside-agent bots "
        f"are tagged external and inactive ({', '.join(candidates)}); pass "
        "sender_bot_id with the one you are. The message was not sent."
    )


def _resolve(claimed: str | None, field: str = "sender_bot_id") -> tuple[str | None, bool]:
    """``(sender, may_default)``: the sender, or None with whether the
    outside-agent default may stand in. A signed caller always wins."""
    explicit = _normalize(claimed)
    caller = _signed_caller()
    if caller.bot_id:
        if explicit not in _UNATTRIBUTED and explicit != caller.bot_id:
            set_identity_note(f"{field} is always you ({caller.bot_id}); "
                              f"recorded under you, not {explicit}.")
        return caller.bot_id, False
    if explicit not in _UNATTRIBUTED:
        return explicit, False
    # A header that arrived but did not open means the caller had a turn and
    # lost it; never guess an identity for it.
    return None, not caller.capability_rejected


def settle_bot_id(claimed: str | None) -> tuple[str | None, str | None]:
    """``(bot_id, other)``: the signed caller and the other bot it named, if any.

    With no signed caller the claim comes back as given, for the later checks.
    """
    signed, explicit = _signed_caller().bot_id, _normalize(claimed)
    if not signed or explicit in _UNATTRIBUTED or explicit == signed:
        return claimed, None
    return _resolve(claimed, "bot_id")[0], explicit


def signed_actor(claimed: str | None) -> str | None:
    """The bot a BawtHub write is recorded under: the signed caller, else the claim, else None.

    Unlike a message sender, a claim is refused when the caller's own turn
    evidence arrived and did not open: the board would record it as fact.
    """
    if _normalize(claimed) not in _UNATTRIBUTED and _signed_caller().capability_rejected:
        raise SenderIdentityError(
            "This turn's signed identity is invalid or expired, so the write can't be "
            "recorded under bot_id; it was not sent. Try again in a new turn"
        )
    return _resolve(claimed, "bot_id")[0]


def resolve_sender_bot_id(claimed: str | None) -> str:
    """Return the sender to stamp on a delivery, or raise SenderIdentityError."""
    sender, _ = _resolve(claimed)
    if sender is None:
        raise SenderIdentityError(_REQUIRED_MESSAGE)
    return sender


async def resolve_message_sender(claimed: str | None, policy: Callable[[], Any]) -> str:
    """``resolve_sender_bot_id`` plus the outside-agent default (TASK-1362).

    Only ``bots_send_message`` uses this. ``policy`` returns a
    ``BotPolicyResolver``; it is called only when the default is needed. An
    unreadable policy fails closed with the ordinary "name yourself" error.
    """
    from llm_bawt.bot_access import BotAccessError

    sender, may_default = _resolve(claimed)
    if sender is not None:
        return sender
    if not may_default:
        raise SenderIdentityError(_REQUIRED_MESSAGE)
    try:
        access = await policy().resolve()
    except BotAccessError:
        raise SenderIdentityError(_REQUIRED_MESSAGE) from None
    sender = _external_default_from(access.tags)
    # Never silent: a family bot that lost its header path would otherwise be
    # stamped as the outside agent without a trace.
    logger.info("bots_send_message: no capability header and no sender_bot_id; "
                "sending as outside-agent bot %r", sender)
    return sender
