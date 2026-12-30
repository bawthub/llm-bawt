"""One send path for durable inter-bot deliveries.

``DeliverySender`` admits every producer's sends. ``admit`` is the existing
single-target route, byte-compatible; ``submit`` is a fan-out batch: one
normal delivery per resolved target, each in its own target-locked
transaction, in sorted target order. A refusal is a :class:`DeliveryRefused`, an
``HTTPException`` with its status and detail.
"""
from __future__ import annotations

import asyncio
import logging
import re
from collections.abc import Iterable
from typing import Any, Callable, Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..agent_context import (
    AgentContextStore,
    normalize_session_policy,
    preventive_session_policy,
    validate_session_policy,
)
from ..bot_types import NATIVE_TURN, accepts_delivery, durable_agent_backend
from ..bot_identities import SYSTEM_BOT_ID
from ..bots import BotManager
from ..renaming import renamed_bots
from .store import CANCELLED, submission_result
from .user import resolve_delivery_user
from .fanout_batch import FanoutBatch
from .send_targets import Expansion, SelectorError, TargetExpander, TargetSelector
from .send_types import DeliveryRefused, Principal  # noqa: F401  (re-exported)
from .wait_admission import WaitAdmissionRefused
from .auto import (
    ALIASES_KEY, AUTO, AUTO_KEY, requested_auto, resolve_task_aliases,
)
from .steer_only import (
    INTERRUPT, INTERRUPT_KEY, NOT_NEEDED_PREFIX, STEER_ONLY, STEER_ONLY_KEY, STEER_OR_IDLE, WHEN_IDLE,
    is_interrupt,
)
from ..message_authorship import AuthorReference, normalize_author
from ..model_catalog import bot_model_ref
from ..request_identity import AdmissionUnavailable, IdentityConflict, InvalidIdentity
from .turn_admission import SystemGateRefused

logger = logging.getLogger(__name__)

SendModeName = Literal["auto", "steer_or_idle", "when_idle", "steer_only", "interrupt"]

# A message that is only a slash command ("/new", "/clear"); prose mentioning one is fine.
_BARE_SLASH_COMMAND = re.compile(r"/[A-Za-z][\w-]*")

# Fields a bot tool must never set: each changes another bot's turn. The real
# fence is the MCP tool schema (bots_send_message builds a fixed body without
# them). The route additionally refuses them on any request carrying a bot turn
# capability. Neither stops a direct HTTP call: /v1/* has no service auth, the
# same as /v1/chat/completions (TASK-1420 adds it).
PRIVILEGED_FIELDS = ("session_id", "augment_memory", "raw_message", "owner_user_id")


def admission_refusals(target: str) -> tuple[str, str]:
    """Errors a row is failed with on arrival: it was recorded, never admitted."""
    return (f"Unknown target bot '{target}'",
            f"Target bot '{target}' does not support durable when-idle delivery")


# The only top-level metadata a caller may write. The rest of the stored object is
# the server's delivery state (batches, gates, resets, retries, steering), which
# the server writes itself through ``store.enqueue``.
CALLER_METADATA_KEYS = frozenset({
    "action", "card_event", "context_action", "group_id", "review_callback",
    "self_model", "session", "source", "suggested_bot_id",
})


class _DeliveryFields(BaseModel):
    """Fields every send carries, whatever its targets."""

    sender_bot_id: str = "unknown"
    author_entity_type: Literal["user", "bot"] | None = Field(
        default=None,
        description=("Automated notices to the owner's chat use sender_bot_id=system with author bot/system "
                     "(shown as System); a user named system is refused."),
    )
    author_entity_id: str | None = Field(default=None, max_length=128)
    message: str
    image_asset_ids: list[str] | None = Field(
        default=None,
        description="Media asset IDs (ma_…) the recipient sees as images (TASK-3620).",
    )
    max_tokens: int | None = None
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    timeout_seconds: float = Field(default=1800.0, ge=1.0, le=86400.0)
    idempotency_key: str | None = Field(default=None, max_length=256)
    project_id: str | None = Field(default=None, max_length=128)
    task_id: str | None = Field(default=None, max_length=128)
    message_kind: Literal["READY", "BLOCKED", "PROGRESS"] | str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    max_attempts: int = Field(default=5, ge=1, le=20)
    session_policy: Literal[
        "continue", "reset_retain_history", "reset_without_history"
    ] | None = Field(
        default=None,
        description="Pre-delivery SDK/durable-thread policy; default continue.",
    )
    reset_session_before_delivery: bool | None = Field(
        default=None,
        description="Compatibility field normalized into session_policy.",
    )
    retain_history: bool | None = Field(
        default=None,
        description="Compatibility reset-history choice; requires reset_session_before_delivery.",
    )
    reset_reason: str | None = Field(default=None, max_length=1000)

    @property
    def reset_requested(self) -> bool:
        return (self.session_policy or "continue") != "continue" or bool(
            self.reset_session_before_delivery
        )


class DeliveryCreate(_DeliveryFields):
    target_bot_id: str
    reply_mode: Literal["async", "waited"] = "async"
    prefer_steer: bool = Field(
        default=True,
        description="Steer a running turn; false waits for one safe idle turn.",
    )
    steer_only: bool = Field(
        default=False,
        description="Steer a running turn or do nothing; never starts a turn.",
    )
    interrupt: bool = Field(
        default=False,
        description=("The user's own message only: stop what a busy target is running and give it "
                     "this now; an idle target starts a turn."),
    )
    auto_delivery: bool | None = Field(
        default=None,
        description=("Steer only a running turn on the same task_id; otherwise start the "
                     "target's next turn. Unset: auto unless prefer_steer or steer_only is given."),
    )
    from_selector: bool = Field(
        default=False,
        description=("The target came from a one-bot `targets` selector: refuse it as a "
                     "fan-out would (private, inactive, not durable)."),
    )
    user_message_id: str | None = Field(
        default=None, max_length=64,
        description="Caller-minted trigger UUID; also the default idempotency key.",
    )
    # Privileged (see PRIVILEGED_FIELDS): they change what the target's turn sees.
    session_id: str | None = Field(
        default=None, max_length=36,
        description="Deliver into this (target bot, user) thread instead of the active one.",
    )
    augment_memory: bool | None = Field(
        default=None, description="Memory retrieval for the turn; default true.",
    )
    raw_message: bool | None = Field(
        default=None, description="Store the message verbatim, without sender attribution.",
    )
    # TASK-2946: set only by remote_mail when it admits mail from a bot on a
    # connected install; refused on a request carrying a bot turn capability.
    remote_sender: str | None = Field(
        default=None, max_length=128,
        description="bot@install of a bot on a connected install; it authors the delivery.",
    )
    owner_user_id: str | None = Field(
        default=None, min_length=1, max_length=128,
        description="Bot-authored or System deliveries: the chat owner (default: the sending turn's user, else DEFAULT_USER); echoed on the receipt.",
    )

    @model_validator(mode="after")
    def _steer_only_is_a_steer(self) -> DeliveryCreate:
        if self.steer_only and not self.prefer_steer:
            raise ValueError("steer_only requires prefer_steer=true")
        if self.steer_only and self.reset_requested:
            raise ValueError("steer_only never resets a session; use session_policy=continue")
        if self.interrupt and (self.steer_only or self.auto_delivery or not self.prefer_steer
                               or self.reset_requested):
            raise ValueError("interrupt cannot be combined with another delivery mode or a session reset")
        if self.auto_delivery and (self.steer_only or not self.prefer_steer):
            raise ValueError("auto_delivery cannot be combined with steer_only or prefer_steer=false")
        return self

    @property
    def is_auto(self) -> bool:
        """TASK-2773: a send that names no delivery mode is ``auto``."""
        if self.auto_delivery is not None:
            return self.auto_delivery
        return (self.prefer_steer and not self.steer_only and not self.interrupt
                and "prefer_steer" not in self.model_fields_set)


class BatchDeliveryCreate(_DeliveryFields):
    """``POST /v1/inter-bot-deliveries/batch``. Unknown fields are refused.

    There is deliberately no ``lane``, ``target_run`` or ``control`` field:
    until service auth exists, no HTTP body may carry them.
    """

    model_config = ConfigDict(extra="forbid")

    targets: dict[str, Any] | list[str]
    exclude: list[str] = Field(default_factory=list)
    include_self: bool = False
    mode: SendModeName = AUTO
    reply_mode: Literal["async", "waited"] = "async"

    def for_target(self, target: str, metadata: dict[str, Any]) -> DeliveryCreate:
        common = self.model_dump(
            exclude={"targets", "exclude", "include_self", "mode", "metadata"},
            exclude_unset=True,
        )
        return DeliveryCreate(
            **common, target_bot_id=target, metadata=metadata,
            prefer_steer=self.mode != WHEN_IDLE, steer_only=self.mode == STEER_ONLY,
            auto_delivery=self.mode == AUTO, interrupt=self.mode == INTERRUPT,
        )


def caller_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Caller metadata as stored: unknown keys move under ``caller``, where nothing reads them."""
    known = {key: value for key, value in metadata.items() if key in CALLER_METADATA_KEYS}
    extra = {key: value for key, value in metadata.items() if key not in CALLER_METADATA_KEYS}
    return {**known, "caller": extra} if extra else known


def _privileged_fields(body: DeliveryCreate) -> list[str]:
    return [name for name in PRIVILEGED_FIELDS if name in body.model_fields_set]


def _refuse_bot_privileged(request: Any, fields: list[str]) -> None:
    from ..task_turn_context import TASK_TURN_CONTEXT_HEADER

    # Presence, not validity: a bot turn's request is refused even if its
    # capability has expired or is forged.
    if fields and request is not None and request.headers.get(TASK_TURN_CONTEXT_HEADER):
        raise DeliveryRefused(status_code=403, detail={
            "error": "privileged_field", "fields": fields,
            "detail": "These fields are for service callers, not bot tools.",
        })


def _format_delivery_message(message: str, author: AuthorReference) -> str:
    """The stored delivery text: sender attribution plus the message, nothing else.

    The reply-channel note is instruction text, so it is never stored here; it
    is added to the outbound copy only (see ``delivery.reply_channel``).
    """
    if author.entity_type == "bot" and author.entity_id != "unknown":
        return f"Message from bot '{author.entity_id}': {message}"
    return message


def _remote_author(request: Any, body: DeliveryCreate) -> tuple[str, AuthorReference]:
    """``(sender, author)`` for mail from a bot on a connected install (TASK-2946).

    Only remote_mail sets ``remote_sender``; a bot tool request is refused.
    The address authors an async delivery, so the recipient's reply goes back
    to it with bots_send_message.
    """
    from ..remote_mail.address import AddressError, parse_address

    _refuse_bot_privileged(request, ["remote_sender"])
    try:
        address = str(parse_address(body.remote_sender))
    except AddressError as exc:
        raise DeliveryRefused(status_code=422, detail=str(exc)) from exc
    if body.reply_mode != "async" or body.author_entity_type is not None or body.author_entity_id is not None:
        raise DeliveryRefused(status_code=422, detail="remote_sender sends one async bot-authored delivery")
    return address, AuthorReference.bot(address)


def _is_real_bot(bots: BotManager, bot_id: str | None) -> bool:
    slug = (bot_id or "").strip().lower()
    return slug not in ("", "unknown") and bots.get_bot(slug) is not None


def _target_context_window(config: Any, target_bot: Any) -> int | None:
    """Resolve context health from the bot's pinned catalog endpoint."""
    model_ref = bot_model_ref(config, target_bot)
    return config.get_model_context_window(model_ref) if model_ref else None


def _gate_disposition(request: Any, body: DeliveryCreate, sender: str, target: str) -> str:
    """``hold`` only for a trusted self-model continuation; every send is ``deny``.

    Trust is the signed turn capability (minted server-side, forwarded only by
    the self_model tool), never a body field: bots_send_message cannot set it.
    A continuation is the signed bot's own follow-up turn (sender == target).
    """
    from .system_gate_admission import ON_GATE_DENY, ON_GATE_HOLD
    from ..task_turn_context import (
        TASK_TURN_CONTEXT_HEADER, TaskTurnContextError, open_task_turn_context,
    )

    capability = request.headers.get(TASK_TURN_CONTEXT_HEADER) if request is not None else None
    if not capability or (body.message_kind or "").upper() != "MODEL_SWITCH_CONTINUE":
        return ON_GATE_DENY
    try:
        caller = open_task_turn_context(capability)
    except TaskTurnContextError:
        return ON_GATE_DENY
    own = caller.bot_id.strip().lower() == sender == target
    return ON_GATE_HOLD if own else ON_GATE_DENY


def _signed_sender_context(request: Any, sender: str):
    """The sender's verified initiating context, or None (TASK-1249/1946).

    Provenance only: a missing, invalid or expired capability, one signed for
    another bot, or an unreadable signing key records nothing and never
    refuses the send.
    """
    from ..task_turn_context import (
        SENDER_TURN_CONTEXT_HEADER, TASK_TURN_CONTEXT_HEADER, open_task_turn_context,
    )

    if request is None:
        return None
    capability = (request.headers.get(SENDER_TURN_CONTEXT_HEADER)
                  or request.headers.get(TASK_TURN_CONTEXT_HEADER))
    if not capability:
        return None
    try:
        caller = open_task_turn_context(capability)
    except Exception as exc:  # noqa: BLE001 - see docstring
        logger.debug("Sender turn not recorded: %s", exc)
        return None
    return caller if caller.bot_id.strip().lower() == sender else None


def _steer_only_receipt(
    current: Any, status_code: int, result: dict[str, Any],
) -> tuple[int, dict[str, Any]]:
    """A steer_only receipt: settling as not needed is its success, not a failure."""
    result = {**result, "delivery": STEER_ONLY}
    if current.status == CANCELLED and str(current.last_error or "").startswith(NOT_NEEDED_PREFIX):
        result.update(success=True, note=(
            "The target had no executing turn to steer, so nothing was delivered "
            f"({current.last_error}). steer_only never starts a turn."))
        return 202, result
    if result.get("success"):
        result["note"] = (
            "Delivery is durable and will steer the target's running turn; "
            "if none is running it settles as not needed and never starts a turn.")
    return status_code, result


def _author(request: Any, body: DeliveryCreate, sender: str) -> tuple[str, AuthorReference, bool]:
    """(sender slug, author, is a System notice), or refused."""
    try:
        explicit_author = normalize_author(
            body.author_entity_type,
            body.author_entity_id,
        )
    except ValueError as exc:
        raise DeliveryRefused(status_code=422, detail=str(exc)) from exc
    author = explicit_author or AuthorReference.bot(sender)
    if author.entity_type == "user" and (author.entity_id or "").strip().lower() == SYSTEM_BOT_ID:
        # TASK-4861: System is nobody's chat. A turn run for it locks the
        # owner out: nothing of theirs can queue into, steer or show it.
        raise DeliveryRefused(status_code=422, detail=(
            "System is not a user: send an automated notice with sender_bot_id=system, "
            "author_entity_type=bot and author_entity_id=system"))
    if body.remote_sender is not None:
        sender, author = _remote_author(request, body)
    system_notice = author.entity_type == "bot" and author.entity_id == SYSTEM_BOT_ID
    if system_notice:
        # TASK-2927: an automated notice (GitHub failure, monitor wake) lands
        # in the owner's chat with the target, shown as System rather than
        # as the owner. System is a presentation identity, not a runnable
        # bot: service callers only, and only for a plain one-way notice.
        _refuse_bot_privileged(request, ["author_entity_id"])
        if (sender != SYSTEM_BOT_ID or body.reply_mode != "async" or body.from_selector
                or body.reset_requested or body.steer_only):
            raise DeliveryRefused(status_code=422, detail="System authors are only for plain service notices")
    elif body.owner_user_id is not None and body.remote_sender is None and author.entity_type != "bot":
        # Remote mail also names its owner: the person whose connection carried it.
        # A bot-authored service dispatch (a card one bot assigned another,
        # TASK-3136) names the owner whose chat it lands in; owner_user_id
        # is privileged, so a bot-capability caller is refused above.
        raise DeliveryRefused(status_code=422, detail="owner_user_id is only for bot-authored or System deliveries")
    return sender, author, system_notice


def _refuse_unusable_pins(body: DeliveryCreate, bot: Any, target: str, privileged: list[str],
                          *, remote: bool) -> None:
    """Refuse a service dispatch, or a pinned field, that this send can't honour."""
    # A service dispatch: fail typed before admission rather than leaving a
    # FAILED row that also burns the caller's pinned UUID.
    # Remote mail's owner only picks whose chat it lands in; it is ordinary
    # bot mail, so chat bots take it like any local delivery.
    dispatch_fields = [f for f in privileged if not (remote and f == "owner_user_id")]
    service_dispatch = bool(dispatch_fields) or body.user_message_id is not None
    if service_dispatch and bot is None:
        raise DeliveryRefused(status_code=404, detail={
            "error": "unknown_target", "detail": f"Unknown target bot {target!r}",
        })
    if service_dispatch and not (bot and durable_agent_backend(bot)):
        # Service dispatch needs a durable agent turn; say so instead of
        # leaving a FAILED row the caller would have to discover.
        raise DeliveryRefused(status_code=422, detail={
            "error": "target_not_durable",
            "detail": f"Target bot {target!r} does not support durable agent delivery",
        })
    # A reset admits through NewSessionLifecycle, which mints its own identity
    # and rotates the active thread, so neither pinned field survives it.
    reset_requested = body.reset_requested
    for pinned in ("session_id", "user_message_id"):
        if getattr(body, pinned) is not None and reset_requested:
            raise DeliveryRefused(status_code=422, detail=f"{pinned} cannot be combined with a session reset")
    # Steering joins whatever turn is running, in the active thread, whose
    # capability signs that turn's trigger, not the caller's pinned UUID.
    for pinned in ("session_id", "user_message_id"):
        if getattr(body, pinned) is not None and body.prefer_steer:
            raise DeliveryRefused(status_code=422, detail=f"{pinned} requires prefer_steer=false")


def _wire_text(body: DeliveryCreate, author: AuthorReference, backend: str | None) -> str:
    """What the target reads: the message with its sender's line, or a verbatim command."""
    # Maintenance is a harness command, not a conversational bot callback.
    # Prefixing it with sender attribution prevents the CLI recognizing /compact.
    # Keep author metadata on the durable row; never unwrap ordinary messages.
    compact_maintenance = (
        body.message_kind == "CONTEXT_MAINTENANCE"
        and body.metadata.get("context_action") == "compact"
    )
    if compact_maintenance and (
        backend != "claude-code"
        or body.prefer_steer
        or body.reply_mode == "waited"
        or body.message.split(maxsplit=1)[0] != "/compact"
    ):
        raise DeliveryRefused(status_code=422, detail="Compaction maintenance requires an idle Claude /compact command")
    if not compact_maintenance and _BARE_SLASH_COMMAND.fullmatch(body.message.strip()):
        # A delivered "/new" arrives as sender-attributed text and resets nothing (TASK-1594).
        raise DeliveryRefused(status_code=422, detail=(
            f"A bare {body.message.strip()!r} is delivered as plain text, not run as a command. "
            "To reset the target session, send your follow-up message with "
            "session_policy='reset_retain_history' (or 'reset_without_history') and delivery='when_idle'."
        ))
    if compact_maintenance or body.raw_message:
        return body.message
    return _format_delivery_message(body.message, author)


class DeliverySender:
    """Admits durable sends for every producer."""

    def __init__(self, service: Callable[[], Any], *, dispatcher: Callable[[], Any]):
        # Both are looked up on use, so request validation never needs a live service.
        self._service = service
        self._dispatcher = dispatcher

    @property
    def service(self) -> Any:
        return self._service()

    async def admit(self, body: DeliveryCreate, request: Any = None) -> tuple[int, dict[str, Any]]:
        """The single-target route: one call to ``_admit_one``."""
        body = body.model_copy(update={"metadata": caller_metadata(body.metadata)})
        if "@" in body.target_bot_id:
            # The retired slug@install form (TASK-2517) is refused before admission, so it
            # never becomes a failed local delivery. Other installs are reached by MCP server.
            raise DeliveryRefused(status_code=422, detail={
                "error": "remote_addresses_retired",
                "detail": "slug@install addresses are no longer supported; "
                          "reach another install through an MCP server added in Settings."})
        return await self._admit_one(body, request)

    async def submit(self, body: BatchDeliveryCreate, request: Any = None) -> tuple[int, dict[str, Any]]:
        """A fan-out batch."""
        body = body.model_copy(update={"metadata": caller_metadata(body.metadata)})
        return await FanoutBatch(self, body, request).run()

    def expand_targets(
        self, selector: TargetSelector, *, sender: str, exclude: Iterable[str] = (),
        include_self: bool = False, bot_caller: bool,
    ) -> Expansion:
        """The one selector expansion: a batch's targets, or a one-bot ``targets`` send's check."""
        from ..bot_tags import BotTags

        snapshot = BotTags(self._dispatcher().store.engine).snapshot()
        if not snapshot.available:
            raise DeliveryRefused(status_code=503, detail={
                "error": "bot_tags_unavailable",
                "detail": "Bot tags could not be read, so no target can be resolved.",
            })
        expander = TargetExpander(BotManager(self.service.config).list_bots(), snapshot)
        try:
            expander.validate_tags(selector)
            return expander.expand(
                selector, sender=sender, exclude=exclude,
                include_self=include_self, bot_caller=bot_caller,
            )
        except SelectorError as exc:
            raise DeliveryRefused(status_code=422, detail=str(exc)) from exc

    def _refuse_unselectable(self, target: str, sender: str, *, bot_caller: bool) -> None:
        """A one-bot ``targets`` send obeys the selector rules a fan-out does."""
        expansion = self.expand_targets(
            TargetSelector.parse([target]), sender=sender, include_self=True,
            bot_caller=bot_caller,
        )
        for refusal in expansion.refused:
            raise DeliveryRefused(status_code=refusal.status_code, detail={
                "error": refusal.error, "detail": refusal.detail,
            })

    def _gate_refusal(self, refused: SystemGateRefused) -> dict[str, Any]:
        """The typed refusal detail, with the gate's owner resolved (TASK-2853)."""
        from .gate_refusal import refusal_detail_for

        engine = getattr(self._dispatcher().store, "engine", None)
        if engine is None:
            return refusal_detail_for(None, refused)
        with engine.connect() as conn:
            return refusal_detail_for(conn, refused)

    def _require_owned_session(self, session_id: str, bot_id: str, user_id: str) -> None:
        """Never deliver into another bot's or user's thread, or a deleted one.

        Archived threads are allowed: task dispatch mints them born-archived.
        """
        from sqlalchemy import text as sa_text

        engine = self._dispatcher().store.engine
        with engine.connect() as conn:
            owned = conn.execute(sa_text(
                "SELECT 1 FROM sessions WHERE id=:id AND bot_id=:bot AND user_id=:user"
                " AND status <> 'deleted'"
            ), {"id": session_id, "bot": bot_id, "user": user_id}).first()
        if owned is None:
            raise DeliveryRefused(status_code=404, detail={
                "error": "session_not_found",
                "detail": f"No session {session_id!r} for bot {bot_id!r} and this user",
            })

    async def _admit_one(self, body: DeliveryCreate, request: Any = None) -> tuple[int, dict[str, Any]]:
        """Persist one callback and dispatch it through the target's next idle turn.

        Service callers (BawtHub task dispatch) may also pin the trigger UUID, the
        target thread and memory retrieval. Those privileged fields are refused
        with 403 ``privileged_field`` on a request carrying a bot turn capability.
        That stops tool-level injection, not a direct call by a client that holds an
        API key.
        """
        target = renamed_bots.current(body.target_bot_id.strip().lower())
        sender = renamed_bots.current(body.sender_bot_id.strip().lower()) or "unknown"
        privileged = _privileged_fields(body)
        _refuse_bot_privileged(request, privileged)
        on_gate = _gate_disposition(request, body, sender, target)
        sender, author, system_notice = _author(request, body, sender)
        remote = body.remote_sender is not None
        if body.interrupt:
            _refuse_bot_privileged(request, ["interrupt"])
            if author.entity_type != "user":
                raise DeliveryRefused(status_code=403, detail={
                    "error": "interrupt_is_user_only",
                    "detail": "Only the user's own message can interrupt a bot; use steer_or_idle.",
                })
        if body.reply_mode == "waited" and (body.prefer_steer or author.entity_type != "bot" or sender == "unknown"):
            raise DeliveryRefused(status_code=422, detail="Waited replies require a bot-authored when-idle delivery")
        if not target:
            raise DeliveryRefused(status_code=422, detail="target_bot_id is required")
        if not body.message.strip():
            raise DeliveryRefused(status_code=422, detail="message is required")
        bots = BotManager(self.service.config)
        if author.entity_type == "bot" and not remote and not system_notice and not _is_real_bot(bots, author.entity_id):
            # A bot-authored row renders as that bot; "unknown" is not one (TASK-1241).
            raise DeliveryRefused(
                status_code=422,
                detail=f"Bot-authored deliveries need a real sender bot, got {author.entity_id!r}",
            )
        if body.from_selector:
            # expand_targets reads the tag snapshot from the DB: keep it off the loop.
            await asyncio.to_thread(
                self._refuse_unselectable, target, sender, bot_caller=author.entity_type == "bot",
            )
        caller = _signed_sender_context(request, sender) if author.entity_type == "bot" else None
        metadata = dict(body.metadata)
        if caller is not None and author.entity_id == sender == caller.bot_id:
            from .failure import ORIGIN, FailureOrigin

            metadata[ORIGIN] = FailureOrigin.capture(caller)
        bot = bots.get_bot(target)
        # Chat bots take deliveries as an ordinary chat turn (TASK-2817).
        deliverable = bool(bot and accepts_delivery(bot))
        if deliverable and not durable_agent_backend(bot):
            metadata[NATIVE_TURN] = True
        _refuse_unusable_pins(body, bot, target, privileged, remote=remote)
        backend = (bot.agent_backend or bot.harness) if bot else None
        try:
            user_id = await asyncio.to_thread(
                resolve_delivery_user,
                self.service.config,
                author.entity_id if author.entity_type == "user" else body.owner_user_id,
                caller.user_id if caller is not None else None,
            )
            policy, automatic_reason = await self._session_policy(
                body, bot, target, user_id=user_id, backend=backend, metadata=metadata)
        except ValueError as exc:
            raise DeliveryRefused(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise DeliveryRefused(status_code=503, detail=str(exc)) from exc
        payload, image_note = await self._payload(body, bot, target, user_id, _wire_text(body, author, backend))
        dispatcher = self._dispatcher()  # refuses here, before anything is written
        unknown, not_durable = admission_refusals(target)
        record, duplicate = await self._enqueue(
            dispatcher.store, body, payload, target=target, sender=sender, author=author, user_id=user_id, policy=policy,
            metadata=metadata, reset_reason=body.reset_reason or automatic_reason, on_gate=on_gate,
            sender_turn_id=caller.turn_id if caller else None,
            refusal=unknown if bot is None else (None if deliverable else not_durable),
        )
        if not duplicate:
            await dispatcher._emit(record)
        if deliverable:
            dispatcher.wake(target)
        current = await asyncio.to_thread(dispatcher.store.get, record.id) or record
        stored_payload = await asyncio.to_thread(dispatcher.store.payload, current.id) or {}
        status_code, result = submission_result(
            current,
            duplicate=duplicate,
            target_exists=bot is not None,
            requested_delivery=(
                AUTO if requested_auto(stored_payload)
                else INTERRUPT if is_interrupt(stored_payload)
                else STEER_OR_IDLE if stored_payload.get("prefer_steer", True) else WHEN_IDLE
            ),
        )
        if stored_payload.get(STEER_ONLY_KEY):
            status_code, result = _steer_only_receipt(current, status_code, result)
        if system_notice or (body.owner_user_id is not None and author.entity_type == "bot"):
            # TASK-2927/3136: the owner whose chat it reached, for the caller to verify.
            result["owner_user_id"] = stored_payload.get("user")
        if image_note:
            result["image_warning"] = image_note
        return status_code, result

    async def _session_policy(self, body: DeliveryCreate, bot: Any, target: str, *, user_id: str,
                              backend: str | None, metadata: dict[str, Any]) -> tuple[Any, str | None]:
        """The session the send runs in, and why when the server chose a fresh one."""
        from .session_choice import routes_to_card

        asked = (body.session_policy, body.reset_session_before_delivery, body.retain_history)
        policy = normalize_session_policy(
            body.session_policy,
            reset_session_before_delivery=body.reset_session_before_delivery,
            retain_history=body.retain_history,
        )
        explicit = any(value is not None for value in asked)
        # TASK-3303: an explicit "continue" keeps the session even when an
        # automatic fresh session would be due. Server-owned: always
        # overwritten, so caller metadata cannot claim or hide it.
        metadata["_session_policy_explicit"] = explicit
        automatic_reason = None
        # A pinned thread is not the active one, so active-thread health must
        # not reset anything on its behalf; and an automatic reset would drop
        # a caller's pinned trigger UUID. A steer_only send never starts a
        # turn, so it never takes the reset turn either.
        if (bot and policy.value == "continue" and not explicit
                and body.session_id is None and body.user_message_id is None
                and not body.steer_only
                # TASK-3261: a send asking for another session (task or
                # fresh) never takes the current session's health reset.
                and not routes_to_card(body.task_id, body.message_kind, metadata)):
            policy, automatic_reason = await self._preventive_policy(bot, target, user_id, backend, policy)
        if bot:
            validate_session_policy(backend, policy)
        return policy, automatic_reason

    async def _preventive_policy(self, bot: Any, target: str, user_id: str, backend: str | None,
                                 policy: Any) -> tuple[Any, str | None]:
        """Reset first when the target's context is nearly full (its own settings decide)."""
        from ..runtime_settings import RuntimeSettingsResolver

        def thresholds() -> tuple[int, int, str, Any]:
            resolver = RuntimeSettingsResolver(
                self.service.config, bot=bot
            )
            warning = max(1, min(99, int(resolver.resolve("agent_context_warning_percent"))))
            critical = max(warning + 1, min(100, int(resolver.resolve("agent_context_critical_percent"))))
            critical_policy = str(resolver.resolve("agent_context_critical_policy"))
            # The window can fall back to a global settings read too.
            window = _target_context_window(self.service.config, bot)
            return warning, critical, critical_policy, window

        # TASK-2819: the settings read hits the DB on a cache miss.
        warning_percent, critical_percent, critical_policy, ceiling = (
            await asyncio.to_thread(thresholds)
        )
        # A sync DB read; keep it off the serving loop (TASK-2672 soak).
        health = await asyncio.to_thread(
            AgentContextStore(self.service.config).health,
            bot_id=target,
            user_id=user_id,
            backend=backend,
            configured_ceiling=ceiling,
            warning_ratio=warning_percent / 100,
            critical_ratio=critical_percent / 100,
        )
        return preventive_session_policy(
            requested=policy,
            health_state=health["state"],
            configured_critical_policy=critical_policy,
            backend=backend,
        )

    async def _payload(self, body: DeliveryCreate, bot: Any, target: str, user_id: str,
                       text: str) -> tuple[dict[str, Any], str | None]:
        """The turn request this delivery stores, and any warning about its images."""
        user_message: dict[str, Any] = {"role": "user", "content": text}
        image_note = None
        if body.image_asset_ids:
            image_ids, image_note = await self._delivery_images(body.image_asset_ids, target, bot)
            if image_ids:
                user_message["attachment_ids"] = image_ids
        payload = {
            "messages": [user_message],
            "reply_mode": body.reply_mode,
            "prefer_steer": body.prefer_steer,
            "bot_id": target,
            "user": user_id,
            "max_tokens": body.max_tokens,
            "temperature": body.temperature,
            "augment_memory": True if body.augment_memory is None else body.augment_memory,
            "stream": False,
            "inter_bot_timeout_seconds": body.timeout_seconds,
        }
        if body.steer_only:
            payload[STEER_ONLY_KEY] = True
        if body.interrupt:
            payload[INTERRUPT_KEY] = True
        if body.is_auto:
            payload[AUTO_KEY] = True
            if body.task_id:
                # Both names of the card, resolved here, never under the claim lock.
                aliases = await resolve_task_aliases(
                    body.task_id, engine=getattr(self._dispatcher().store, "engine", None))
                if aliases:
                    payload[ALIASES_KEY] = aliases
        if body.session_id is not None:
            await asyncio.to_thread(
                self._require_owned_session, body.session_id, target, user_id)
            payload["session_id"] = body.session_id
        return payload, image_note

    async def _enqueue(self, store: Any, body: DeliveryCreate, payload: dict[str, Any], *, target: str,
                       sender: str, author: AuthorReference, user_id: str, policy: Any, metadata: dict[str, Any],
                       reset_reason: str | None, **admission: Any) -> tuple[Any, bool]:
        """Write the row (a reset through its own lifecycle); (record, already there)."""
        common = {
            "payload": payload, "metadata": metadata, "sender_bot_id": sender,
            "project_id": body.project_id, "task_id": body.task_id, "message_kind": body.message_kind,
            "max_attempts": body.max_attempts, "reset_reason": reset_reason, "producer": "bot",
            **admission,
        }

        def write() -> tuple[Any, bool]:
            if policy.value == "continue":
                return store.enqueue(
                    target_bot_id=target, message=body.message, author=author,
                    idempotency_key=body.idempotency_key or body.user_message_id,
                    user_message_id=body.user_message_id, session_policy=policy, **common,
                )
            from ..service.session_lifecycle.intent import (
                Admission, Continuity, NewSessionIntent, Origin,
            )
            from ..service.session_lifecycle.lifecycle import NewSessionLifecycle

            intent = NewSessionIntent(
                bot_id=target, user_id=user_id, author=author,
                continuity=(Continuity.RETAIN if policy.value == "reset_retain_history"
                            else Continuity.CLEAN),
                admission=Admission.WAIT, origin=Origin.BOT_DELIVERY,
                idempotency_key=body.idempotency_key or f"bot-reset:{uuid4()}",
                follow_up=body.message, reason=reset_reason,
            )
            return NewSessionLifecycle(self.service).admit_bot_delivery(intent, **common)

        try:
            # Admission is a synchronous DB transaction (target lock, row write, the
            # commit-time delivery ledger); run it off the event loop (TASK-2552).
            return await asyncio.to_thread(write)
        except SystemGateRefused as exc:
            # TASK-2853: a definite, typed refusal (reason, owner, expiry), never a bare 503.
            raise DeliveryRefused(status_code=exc.status_code,
                                  detail=await asyncio.to_thread(self._gate_refusal, exc)) from exc
        except (IdentityConflict, InvalidIdentity, AdmissionUnavailable) as exc:
            raise DeliveryRefused(status_code=exc.status_code, detail=str(exc)) from exc
        except WaitAdmissionRefused as exc:
            raise DeliveryRefused(status_code=exc.status_code, detail=exc.detail) from exc
        except ValueError as exc:
            raise DeliveryRefused(status_code=409, detail=str(exc)) from exc

    async def _delivery_images(
        self, asset_ids: list[str], target: str, target_bot: Any,
    ) -> tuple[list[str], str | None]:
        """Validated image IDs plus a warning when the target may not see them."""
        from .images import (
            ImageRefError, accepts_images, clean_asset_ids, image_warning, require_images,
        )
        from ..media import MediaRegistryUnavailable, get_media_store

        try:
            ids = clean_asset_ids(asset_ids)
            if ids:
                await asyncio.to_thread(require_images, ids, get_media_store())
        except ImageRefError as exc:
            raise DeliveryRefused(status_code=422, detail=str(exc)) from exc
        except MediaRegistryUnavailable as exc:
            raise DeliveryRefused(status_code=503, detail=str(exc)) from exc
        if not ids or target_bot is None:
            return ids, None
        accepts = await asyncio.to_thread(accepts_images, self.service.config, target_bot)
        return ids, image_warning(target, accepts)
