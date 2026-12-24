"""MCP tools for immediate and durable inter-bot communication."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.bot_access.context import current_bot_access
from llm_bawt.bot_tags import BehaviorTag
from .bot_access_deliveries import ScopedDeliveryReader
from .delivery_receipt_compact import compact_send_receipt
from llm_bawt.delivery.send_targets import SelectorError, TargetSelector
from llm_bawt.remote_mail.address import is_remote_address
from .inter_bot_fanout import (
    gate_refusal_receipt, selector_error, send_batch, send_outcome_unknown, single_explicit_target,
    uncertain_receipt,
)
from .inter_bot_send_mode import (
    AUTO, STEER_ONLY, STEER_OR_IDLE, WHEN_IDLE, SendMode, SendModeError,
    require_one_recipient, resolve_send_mode,
)
from .inter_bot_sender import SenderIdentityError, resolve_message_sender, resolve_sender_bot_id
from .registry import mcp
from .tool_access import Access
from .storage import get_storage
from ..task_turn_context import TaskTurnContextError, is_delivery_turn_id
from .task_association import with_sender_turn
from .turn_user import current_user_id
from .task_api import path_id
from mcp.types import ToolAnnotations

logger = logging.getLogger(__name__)
_APP_BASE_URL = "http://localhost:8642"
# bots_deliveries_list is a bounded diagnostic list (TASK-1239).
_DELIVERY_LIST_DEFAULT_LIMIT = 10
_DELIVERY_LIST_MAX_LIMIT = 50


_BOT_SEND_WAIT_SETTING = "bot_send_wait_seconds"
_bot_send_settings_resolver = None


def _bot_send_wait_ceiling_seconds() -> float:
    global _bot_send_settings_resolver
    try:
        if _bot_send_settings_resolver is None:
            from llm_bawt.runtime_settings import RuntimeSettingsResolver
            _bot_send_settings_resolver = RuntimeSettingsResolver(
                config=get_storage().config, bot=None,
            )
        value = float(_bot_send_settings_resolver.resolve(
            _BOT_SEND_WAIT_SETTING, fallback=300,
        ))
        return value if value > 0 else 300.0
    except Exception:
        logger.warning("Could not resolve %s; using 300s", _BOT_SEND_WAIT_SETTING)
        return 300.0


async def _owner_params() -> dict[str, str]:
    """Scope a delivery read or cancel to the person this call serves (TASK-4018).

    An unsigned caller (another backend, an external MCP client) sends as the
    default user, so it reads that person's rows and nobody else's.
    """
    user_id = await asyncio.to_thread(current_user_id)
    return {"user_id": user_id} if user_id else {}


async def _find_delivery_by_key(
    sender_bot_id: str, target_bot_id: str, idempotency_key: str,
) -> dict | None:
    """Return the durable row already owning this key, if any (read-only)."""
    owner = await _owner_params()
    if not owner:
        return None  # whose receipt it is can't be told; the send itself dedupes
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.get(
            f"{_APP_BASE_URL}/v1/inter-bot-deliveries",
            params={
                "sender_bot_id": sender_bot_id,
                "target_bot_id": target_bot_id,
                "idempotency_key": idempotency_key,
                "limit": 5,
                **owner,
            },
            timeout=10.0,
        )
        response.raise_for_status()
        rows = response.json().get("deliveries") or []
    for row in rows:
        author = row.get("author") or {}
        if author.get("entity_type", "bot") == "bot":
            return row
    return None


async def _get_json(path: str) -> dict | None:
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.get(f"{_APP_BASE_URL}{path}", timeout=10.0)
        if response.status_code == 404:
            return None
        response.raise_for_status()
        return response.json()


_TERMINAL_DELIVERY = {"DELIVERED", "FAILED", "CANCELLED"}
_now = time.monotonic  # patch point; never patch time.monotonic (event loop)


async def _waited_reply_origin(sender_bot_id: str, target_bot_id: str) -> str | None:
    """The awaited inbound delivery whose sender is ``target_bot_id``, if any."""
    origin = await _waited_inbound(sender_bot_id)
    if origin and origin[1] == target_bot_id.strip().lower():
        return origin[0]
    return None


async def _waited_inbound(sender_bot_id: str) -> tuple[str, str] | None:
    """``(delivery_id, waiting sender)`` of this awaited inbound turn, if any.

    Read from signed, request-local context only.
    """
    from .task_association import current_task_turn_context

    try:
        context = current_task_turn_context()
    except TaskTurnContextError:
        return None  # Other backends and external MCP callers have no signed turn.
    if context.bot_id != sender_bot_id.strip().lower() or not is_delivery_turn_id(context.turn_id):
        return None
    delivery_id = context.turn_id.replace("turn-delivery-", "delivery-", 1)
    try:
        record = await _get_json(
            f"/v1/inter-bot-deliveries/{path_id(delivery_id)}"
        )
    except Exception as exc:
        logger.warning("Cannot check waited callback origin %s: %s", delivery_id, exc)
        return None
    if (record and record.get("turn_id") == context.turn_id
            and record.get("user_message_id") == context.trigger_message_id
            and record.get("target_bot_id") == context.bot_id
            and record.get("sender_bot_id")
            and record.get("reply_mode") == "waited"):
        return delivery_id, str(record["sender_bot_id"])
    return None


async def _await_delivery(receipt: dict, wait_seconds: float) -> dict:
    """Bounded wait on ONE durable delivery; never re-sends anything.

    The receipt is already persisted before this runs, so a caller interrupted
    mid-wait (steer, Stop, timeout) can retry with the same idempotency key and
    re-attach to the same delivery/turn instead of creating another.
    """
    delivery_id = receipt.get("delivery_id")
    deadline = _now() + max(1.0, wait_seconds)
    current = receipt
    delay = 0.5
    while str(current.get("status") or "").upper() not in _TERMINAL_DELIVERY:
        remaining = deadline - _now()
        if remaining <= 0:
            return {
                **current,
                "success": False,
                "dispatched": True,
                "error": "timeout",
                "in_flight": True,
                "warning": (
                    f"Target bot did not finish within {wait_seconds:.0f}s. The delivery "
                    "is durable and still progressing. DO NOT send a new message; inspect "
                    f"bots_delivery_get('{delivery_id}') or retry with the SAME "
                    "idempotency_key to re-attach."
                ),
                "content": "",
            }
        await asyncio.sleep(min(delay, remaining))
        delay = min(delay * 2, 3.0)
        fetched = await _get_json(f"/v1/inter-bot-deliveries/{path_id(delivery_id)}")
        if fetched is None:
            return {**current, "success": False, "dispatched": True,
                    "error": "delivery disappeared", "content": ""}
        current = {**current, **fetched}

    status = str(current.get("status")).upper()
    if status != "DELIVERED":
        return {**current, "success": False, "dispatched": True,
                "error": current.get("last_error") or f"delivery {status.lower()}",
                "content": ""}
    turn = await _get_json(f"/v1/turn-logs/{path_id(current.get('turn_id'))}") or {}
    if (current.get("metadata") or {}).get("stopped_after_start") is True:
        partial = turn.get("response") or ""
        return {
            **current,
            "success": False, "dispatched": True,
            "error": current.get("last_error") or "Stopped by user after it ran",
            "content": "", "partial": bool(partial), "partial_content": partial,
            "response_model": current.get("response_model") or turn.get("model"),
            "turn_status": turn.get("status"),
        }
    return {
        **current,
        "success": True,
        "dispatched": True,
        "content": turn.get("response") or "",
        "response_model": current.get("response_model") or turn.get("model"),
        "turn_status": turn.get("status"),
    }


async def _check_bot_in_turn(target_bot_id: str) -> dict | None:
    """Return active-turn data, failing open for legacy immediate sends."""
    try:
        async with httpx.AsyncClient(verify=shared_tls()) as client:
            response = await client.get(
                f"{_APP_BASE_URL}/v1/bots/{path_id(target_bot_id)}/in-turn", timeout=5.0
            )
            response.raise_for_status()
            data = response.json()
        return data if data.get("in_turn") else None
    except Exception as exc:
        logger.warning("in-turn check for %s failed (allowing send): %s", target_bot_id, exc)
        return None


def _policy_resolver() -> BotPolicyResolver:
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    return BotPolicyResolver(get_shared_engine(Config()))


async def _target_refusal(target_bot_id: str) -> dict | None:
    """A new send to an ``inactive`` bot is refused and never queued (TASK-1329)."""
    try:
        access = await _policy_resolver().resolve()
    except BotAccessError as exc:
        return {"error": exc.code}
    target = (target_bot_id or "").strip().lower()
    if access.has_tag(target, BehaviorTag.INACTIVE):
        return {"error": "target_inactive",
                "detail": f"'{target}' is inactive; it must be reactivated before it can receive messages."}
    return None


async def _enqueue_durable(
    *,
    prefer_steer: bool,
    target_bot_id: str,
    message: str,
    sender_bot_id: str,
    max_tokens: int | None,
    temperature: float,
    timeout_seconds: float,
    idempotency_key: str | None,
    project_id: str | None,
    task_id: str | None,
    message_kind: str | None,
    metadata: dict[str, Any] | None,
    session_policy: str | None,
    reset_session_before_delivery: bool | None,
    retain_history: bool | None,
    reset_reason: str | None,
    reply_mode: str = "async",
    headers: dict[str, str] | None = None,
    steer_only: bool = False,
    from_selector: bool = False,
    auto: bool = False,
    image_asset_ids: list[str] | None = None,
) -> dict:
    """``headers`` is for first-party tool code only (the self-model continue
    forwards its signed turn capability); bots_send_message never sets it.
    Every send forwards the caller's capability under the separate sender
    header, which the route uses only to record the sending turn (TASK-1249).

    ``steer_only`` and ``from_selector`` are sent only when set, so every other
    body is unchanged. ``auto`` (TASK-2773) steers only a turn on the same task.
    """
    delivery_name = (STEER_ONLY if steer_only else AUTO if auto
                     else STEER_OR_IDLE if prefer_steer else WHEN_IDLE)
    body = {
        "reply_mode": reply_mode,
        "target_bot_id": target_bot_id,
        "message": message,
        "sender_bot_id": sender_bot_id,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "timeout_seconds": timeout_seconds,
        "idempotency_key": idempotency_key,
        "project_id": project_id,
        "task_id": task_id,
        "message_kind": message_kind,
        "metadata": metadata or {},
        "prefer_steer": prefer_steer,
        "session_policy": session_policy,
        "reset_session_before_delivery": reset_session_before_delivery,
        "retain_history": retain_history,
        "reset_reason": reset_reason,
    }
    if image_asset_ids:
        body["image_asset_ids"] = image_asset_ids
    if steer_only:
        body["steer_only"] = True
    elif auto and prefer_steer:
        body["auto_delivery"] = True
    if from_selector:
        body["from_selector"] = True
    try:
        async with httpx.AsyncClient(verify=shared_tls()) as client:
            response = await client.post(
                f"{_APP_BASE_URL}/v1/inter-bot-deliveries",
                json=body,
                headers=with_sender_turn(headers),
                timeout=15.0,
            )
            response.raise_for_status()
            return response.json()
    except httpx.HTTPStatusError as exc:
        try:
            body = exc.response.json()
        except Exception:
            body = None
        if isinstance(body, dict) and body.get("delivery_id"):
            return {**body, "status_code": exc.response.status_code}
        gated = gate_refusal_receipt(
            body.get("detail") if isinstance(body, dict) else None, exc.response.status_code,
            delivery=delivery_name, bot_id=target_bot_id, sender=sender_bot_id,
        )
        if gated is not None:
            # TASK-2853: a freeze/hold refusal is definite, never "may have been accepted".
            return gated
        if exc.response.status_code >= 500:
            # No delivery receipt, and a server error can follow the committed enqueue.
            return uncertain_receipt(exc, idempotency_key, queued=None, delivery=delivery_name,
                                     bot_id=target_bot_id, sender=sender_bot_id,
                                     status_code=exc.response.status_code)
        detail: Any = body.get("detail") if isinstance(body, dict) else exc.response.text
        refused = {
            "success": False,
            "queued": False,
            "delivery": delivery_name,
            "bot_id": target_bot_id,
            "sender": sender_bot_id,
            "error": str(detail),
            "status_code": exc.response.status_code,
        }
        if isinstance(detail, dict) and detail.get("message"):
            # Typed refusals (e.g. TASK-1253 target_wait_in_progress) keep their code.
            refused.update(detail, error=str(detail["message"]), error_code=detail.get("error"))
        return refused
    except Exception as exc:
        if send_outcome_unknown(exc):
            return uncertain_receipt(exc, idempotency_key, queued=None, delivery=delivery_name,
                                     bot_id=target_bot_id, sender=sender_bot_id)
        return {
            "success": False,
            "queued": False,
            "delivery": delivery_name,
            "bot_id": target_bot_id,
            "sender": sender_bot_id,
            "error": str(exc) or exc.__class__.__name__,
        }


async def _send_fanout(
    targets: Any, mode: SendMode, common: dict[str, Any], *, separate: bool,
) -> dict:
    """One batch to every bot ``targets`` selects (TASK-1431 design r3 §7).

    In an awaited inbound turn the waiting sender already gets this turn's
    final answer, so it is left out of the batch and reported as skipped.
    """
    exclude: list[str] = []
    skipped: list[dict[str, str]] = []
    if not separate:
        origin = await _waited_inbound(common["sender_bot_id"])
        if origin:
            exclude.append(origin[1])
            skipped.append({
                "target": origin[1], "in_reply_to_delivery_id": origin[0],
                "reason": "awaiting this turn's final answer",
            })
    fields = {key: value for key, value in common.items() if value is not None}
    result = await send_batch(
        _APP_BASE_URL, targets=targets, mode=mode, exclude=exclude, fields=fields,
    )
    return {**result, "skipped": skipped} if skipped else result


async def _send_remote(sender_bot_id: str, target: str, message: str, idempotency_key: str | None,
                       *, waited: bool, resets: bool) -> dict:
    """TASK-2946: one async message to ``bot@install`` over the install connection."""
    from llm_bawt.remote_mail.mail import MailError, send
    from llm_bawt.utils.config import Config

    if waited or resets:
        return {"success": False, "dispatched": False, "bot_id": target, "sender": sender_bot_id,
                "error": ("A bot on another install gets one async message: no wait_for_reply "
                          "or session reset. Its reply arrives in your chat as a new message.")}
    if is_remote_address(sender_bot_id):
        return {"success": False, "dispatched": False, "bot_id": target,
                "error": "A remote bot's message cannot be relayed to a third install"}
    try:
        receipt = await send(Config(), sender_bot_id, target, message, idempotency_key)
    except MailError as exc:
        return {"success": False, "dispatched": False, "bot_id": target, "sender": sender_bot_id,
                "error": str(exc)}
    return {**receipt, "bot_id": target, "sender": sender_bot_id, "mode": "remote"}


_SELF_SEND_ERROR = (
    "You can't message yourself. Put it on the task card (tasks_update) or set a "
    "wake-up (schedule_wakeup); your next turn on the task reads the card."
)


def _names_only_sender(targets: Any, sender_bot_id: str) -> bool:
    """A selector whose explicit bots are just the sender (TASK-3132).

    Fan-outs already leave the sender out; this refuses the case where that
    would leave nobody, instead of sending an empty batch.
    """
    try:
        bots = TargetSelector.parse(targets).bots
    except SelectorError:
        return False
    sender = sender_bot_id.strip().lower()
    return bool(bots) and all(b == sender for b in bots)


@mcp.tool(
    name="bots_send_message",
    access=Access.ACTS_ON_BOT,
    description=(
        "Send a message to another bot (durable, async). Default auto steers the running "
        "turn only on the same task_id, else waits for its next turn. steer_or_idle always "
        "steers; when_idle never; steer_only never starts a turn; wait_for_reply blocks. "
        "targets fans out (key required). force never permits concurrent turns. bot@install: "
        "connected install's bot (async)."
    ),
    published_fields=(
        "message", "target_bot_id", "targets", "task_id", "idempotency_key", "message_kind",
        "delivery", "wait_for_reply", "timeout_seconds", "separate_message_reason", "session",
    ),
)
async def send_message_to_bot(
    target_bot_id: str = "",
    *,
    message: str,
    sender_bot_id: str = "",
    max_tokens: int | None = None,
    temperature: float = 0.7,
    fire_and_forget: bool | None = None,
    timeout_seconds: float = 300.0,
    force: bool = False,
    wait_for_reply: bool = False,
    queue_if_busy: bool = False,
    delivery: str | None = None,
    idempotency_key: str | None = None,
    project_id: str | None = None,
    task_id: str | None = None,
    message_kind: str | None = None,
    metadata: dict[str, Any] | None = None,
    session_policy: str | None = None,
    reset_session_before_delivery: bool | None = None,
    retain_history: bool | None = None,
    reset_reason: str | None = None,
    separate_message_reason: str | None = None,
    session: str | None = None,
    targets: dict[str, Any] | list[str] | None = None,
    image_asset_ids: list[str] | None = None,
) -> dict:
    """Send a message to another bot without creating concurrent agent turns.

    ``image_asset_ids`` (ma_… media asset IDs, up to 8) reach the recipient as
    real images, like a chat upload; a Markdown link in ``message`` does not.
    The receipt's ``image_warning`` says when its model may not read them.

    Every send is durable and returns a stable ``delivery_id``; an
    ``idempotency_key`` deduplicates across ALL modes, so retrying the same key
    re-attaches to the original delivery and can never start a second turn.

    Mode flags (validated together before any side effect; contradictions are
    rejected with ``dispatched: false``):

    * default (``delivery`` unset, or ``"auto"``) — steer the target's running
      turn only when that turn is on the same card as ``task_id``; otherwise
      the message starts the target's next turn, after the current one ends.
      An idle target starts one turn now. Leave it unset unless you have a
      specific reason. Returns immediately.
    * ``delivery="steer_or_idle"`` — steer any active Claude Code turn in
      place, else start one safe idle turn. Returns immediately.
    * ``delivery="when_idle"`` (or ``queue_if_busy=True``) — never steer; wait
      for one separate idle turn. Returns immediately.
    * ``delivery="steer_only"`` — steer an executing Claude Code turn, else
      settle as not needed; never starts a turn. Cannot be waited.
    * ``wait_for_reply=True`` (or ``fire_and_forget=False``) — when_idle delivery
      plus a bounded wait for the reply. A busy target is rejected without side
      effects unless the key already owns a delivery. Cannot be combined with
      ``delivery="steer_or_idle"``; task handoffs (``task_id``) require a key.

    ``target_bot_id="bot@install"`` (TASK-2946) reaches a bot on another install
    this one is connected to. It is always one async message: its reply arrives
    later in your chat as a message from that address, which you answer the
    same way.

    Name the recipient with exactly one of ``target_bot_id`` or ``targets``.
    ``targets`` is ``{"bots": [...]}`` (or a bare list), ``{"all_agents": true}``,
    ``{"backends": [...]}`` or ``{"tags": [...]}``; you are left out. One
    explicit bot returns the usual receipt. More returns ``{batch_id,
    deliveries, refused}``, needs an ``idempotency_key``, never waits or
    resets, and is limited to 3 new batches per 10 minutes.

    ``session`` (with ``task_id``) picks where the target's turn runs:
    ``auto`` (default) runs in the target's current session, or in the
    session that last worked the card while its prompt cache is warm (~5
    min); ``task`` resumes the session that last worked the card (else the
    current one); ``fresh`` starts a new session for the card; ``current``
    keeps the current session. Switching re-reads a whole context at full
    price, so leave ``auto`` unless a switch is clearly worth it. A turn that
    runs in another session makes it the target's active session.

    ``force=True`` with no ``delivery`` means ``steer_or_idle`` (steer any
    running turn); it never permits concurrency.
    In a signed inbound waited turn, a callback to that sender is redundant:
    answer in this turn's final response instead. Pass ``separate_message_reason``
    only for an intentional, distinct follow-up to the waiting sender.
    Results carry ``mode`` and ``dispatched`` so a caller can tell whether the
    target received anything.

    ``sender_bot_id`` is optional: the sender is taken from your signed turn.
    Passing a different bot id is rejected. Callers without a signed turn pass
    their own bot id; an agent outside the family with no bot of its own may
    omit it, and the one bot tagged ``external`` and ``inactive`` sends for it.
    """
    try:
        sender_bot_id = await resolve_message_sender(sender_bot_id, _policy_resolver)
    except SenderIdentityError as exc:
        return {
            "success": False,
            "dispatched": False,
            "error": str(exc),
            "bot_id": target_bot_id,
        }
    if targets is None and is_remote_address(target_bot_id):
        return await _send_remote(
            sender_bot_id, target_bot_id, message, idempotency_key,
            waited=bool(wait_for_reply or fire_and_forget is False),
            resets=any(v is not None for v in (session_policy, reset_session_before_delivery, retain_history)),
        )
    try:
        require_one_recipient(target_bot_id, targets)
        mode = resolve_send_mode(
            delivery=delivery,
            queue_if_busy=queue_if_busy,
            fire_and_forget=fire_and_forget,
            wait_for_reply=wait_for_reply,
            task_id=task_id,
            idempotency_key=idempotency_key,
            force=force,
        )
    except SendModeError as exc:
        return {
            "success": False,
            "dispatched": False,
            "error": str(exc),
            "bot_id": target_bot_id,
            "sender": sender_bot_id,
        }

    if session is not None and session not in ("auto", "task", "current", "fresh"):
        return {"success": False, "dispatched": False,
                "error": "session must be auto, task, current or fresh"}
    if separate_message_reason is not None and len(separate_message_reason.strip()) > 500:
        return {"success": False, "dispatched": False,
                "error": "separate_message_reason must be at most 500 characters"}
    common = dict(
        message=message,
        sender_bot_id=sender_bot_id,
        max_tokens=max_tokens,
        temperature=temperature,
        # The target turn's own bridge budget; never the caller's wait budget.
        timeout_seconds=max(timeout_seconds, 1800.0),
        idempotency_key=idempotency_key,
        project_id=project_id,
        task_id=task_id,
        message_kind=message_kind,
        metadata=({**(metadata or {}), "session": session} if session else metadata),
        session_policy=session_policy,
        reset_session_before_delivery=reset_session_before_delivery,
        retain_history=retain_history,
        reset_reason=reset_reason,
        **({"image_asset_ids": image_asset_ids} if image_asset_ids else {}),
    )
    self_named = (
        target_bot_id.strip().lower() == sender_bot_id.strip().lower()
        if targets is None else _names_only_sender(targets, sender_bot_id)
    )
    if self_named:
        return {"success": False, "dispatched": False, "mode": mode.label,
                "sender": sender_bot_id, "error": _SELF_SEND_ERROR}
    if targets is not None:
        try:
            single = single_explicit_target(targets, sender_bot_id)
        except SelectorError as exc:
            return selector_error(exc, sender_bot_id)
        if single is None:
            return await _send_fanout(
                targets, mode, common, separate=bool((separate_message_reason or "").strip()))
        target_bot_id = single
        # The route applies the selector's target rules to this one bot (r3 §1.1).
        common["from_selector"] = True
    if not (separate_message_reason or "").strip():
        origin_id = await _waited_reply_origin(sender_bot_id, target_bot_id)
        if origin_id:
            return {
                "success": False,
                "dispatched": False,
                "mode": mode.label,
                "in_reply_to_delivery_id": origin_id,
                "error": (
                    "The sender receives this awaited turn's final answer through its "
                    "original tool call or durable receipt. Put the answer in your final "
                    "response instead of sending a duplicate callback. For an intentional "
                    "distinct follow-up, set separate_message_reason."
                ),
            }

    key = (idempotency_key or "").strip()
    existing = None
    refusal = await _target_refusal(target_bot_id)
    if refusal is not None:
        # A same-key retry reattaches to the delivery accepted before the
        # target went inactive; only genuinely new sends are refused.
        if key:
            try:
                existing = await _find_delivery_by_key(
                    sender_bot_id, target_bot_id.strip().lower(), key)
            except Exception as exc:
                logger.warning("key lookup for refused send failed: %s", exc)
        if existing is None:
            return {"success": False, "dispatched": False, "mode": mode.label,
                    "bot_id": target_bot_id, "sender": sender_bot_id, **refusal}

    durable_kwargs = dict(common, target_bot_id=target_bot_id, reply_mode=mode.label)
    if not mode.wait:
        if existing is not None:
            receipt = {**existing, "duplicate": True}
        else:
            receipt = await _enqueue_durable(
                prefer_steer=mode.prefer_steer,
                **({"steer_only": True} if mode.steer_only else {}),
                **({"auto": True} if mode.auto else {}),
                **durable_kwargs,
            )
        dispatched = (None if receipt.get("outcome") == "uncertain"
                      else bool(receipt.get("delivery_id")))
        return compact_send_receipt({**receipt, "mode": mode.label, "dispatched": dispatched})

    # A cold resolver cache reads settings from the DB (TASK-3313).
    ceiling = await asyncio.to_thread(_bot_send_wait_ceiling_seconds)
    wait_seconds = min(timeout_seconds, ceiling)
    clamp = (
        {
            "timeout_clamped": True,
            "requested_timeout_seconds": timeout_seconds,
            "effective_timeout_seconds": wait_seconds,
        }
        if timeout_seconds > ceiling else {}
    )

    if existing is None and key:
        existing = await _find_delivery_by_key(sender_bot_id, target_bot_id.strip().lower(), key)
    if existing is None:
        active = await _check_bot_in_turn(target_bot_id)
        if active is not None:
            return {
                "success": False,
                "dispatched": False,
                "mode": mode.label,
                "in_turn": True,
                "bot_id": target_bot_id,
                "sender": sender_bot_id,
                "content": "",
                "turn_id": active.get("turn_id"),
                "turn_status": active.get("status"),
                "note": (
                    f"Agent '{target_bot_id}' is in turn — waited send not started. "
                    "Use the default asynchronous mode to durably steer or safely queue it."
                ),
                **clamp,
            }
        receipt = await _enqueue_durable(prefer_steer=False, **durable_kwargs)
        if not receipt.get("delivery_id"):
            dispatched = None if receipt.get("outcome") == "uncertain" else False
            return {**receipt, "mode": mode.label, "dispatched": dispatched, **clamp}
    else:
        receipt = {**existing, "duplicate": True}

    result = await _await_delivery(receipt, wait_seconds)
    return compact_send_receipt({
        **result,
        "mode": mode.label,
        "bot_id": target_bot_id,
        "sender": sender_bot_id,
        **clamp,
    })


@mcp.tool(
    name="bots_delivery_get",
    access=Access.DELIVERIES,
    description=(
        "Read durable delivery status/error by delivery_id; accepted or queued is not "
        "completed."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def get_delivery(delivery_id: str) -> dict:
    """Inspect one durable inter-bot delivery by stable delivery ID."""
    if access := current_bot_access():
        return await ScopedDeliveryReader(access).get(delivery_id)
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.get(
            f"{_APP_BASE_URL}/v1/inter-bot-deliveries/{path_id(delivery_id)}",
            params=await _owner_params(), timeout=10.0,
        )
        if response.status_code == 404:
            return {"delivery_id": delivery_id, "error": "not found"}
        response.raise_for_status()
        return response.json()


@mcp.tool(
    name="bots_deliveries_list",
    access=Access.DELIVERIES,
    description=(
        "Compact delivery rows, newest first; bots_delivery_get reads one full receipt. "
        "bot_id matches either side; active_only=in flight; status takes a comma list; "
        "chat/self rows hidden unless include_chat. Limit ≤50."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def list_deliveries(
    bot_id: str | None = None,
    sender_bot_id: str | None = None,
    target_bot_id: str | None = None,
    status: str | None = None,
    active_only: bool = False,
    task_id: str | None = None,
    since_minutes: int | None = None,
    include_chat: bool = False,
    limit: int = _DELIVERY_LIST_DEFAULT_LIMIT,
) -> dict:
    """List compact delivery rows; full receipts via bots_delivery_get."""
    if access := current_bot_access():
        return await ScopedDeliveryReader(access).list(
            bot_id=bot_id, sender_bot_id=sender_bot_id, target_bot_id=target_bot_id,
            status=status, active_only=active_only, task_id=task_id,
            since_minutes=since_minutes, include_chat=include_chat,
            limit=min(max(int(limit), 1), _DELIVERY_LIST_MAX_LIMIT),
        )
    params: dict[str, Any] = {
        key: value for key, value in {
            "bot_id": bot_id,
            "sender_bot_id": sender_bot_id,
            "target_bot_id": target_bot_id,
            "status": status,
            "task_id": task_id,
        }.items() if value
    }
    if active_only:
        params["active_only"] = "true"
    if since_minutes is not None and since_minutes > 0:
        since = datetime.now(timezone.utc) - timedelta(minutes=since_minutes)
        params["since"] = since.isoformat()
    params.update(await _owner_params())
    params["include_chat"] = "true" if include_chat else "false"
    params["view"] = "compact"
    params["limit"] = min(max(int(limit), 1), _DELIVERY_LIST_MAX_LIMIT)
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.get(
            f"{_APP_BASE_URL}/v1/inter-bot-deliveries", params=params, timeout=10.0,
        )
        if response.status_code == 422:
            try:
                detail = response.json().get("detail")
            except ValueError:
                detail = response.text
            return {"error": detail}
        response.raise_for_status()
        return response.json()


@mcp.tool(
    name="bots_delivery_cancel",
    access=Access.ACTS_ON_BOT,
    description="Cancel a durable delivery only while QUEUED; cannot abort an active turn.",
)
async def cancel_delivery(delivery_id: str) -> dict:
    """Cancel a durable delivery while it is still QUEUED."""
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.post(
            f"{_APP_BASE_URL}/v1/inter-bot-deliveries/{path_id(delivery_id)}/cancel",
            params=await _owner_params(),
            timeout=10.0,
        )
        if response.status_code in (404, 409):
            try:
                detail = response.json().get("detail")
            except Exception:
                detail = response.text
            return {"delivery_id": delivery_id, "error": detail, "status_code": response.status_code}
        response.raise_for_status()
        return response.json()


@mcp.tool(
    name="agent_context_health",
    access=Access.BOT,
    description=(
        "Read context headroom, estimates, and supported reset/compaction capabilities for a "
        "bot."
    ),
    annotations=ToolAnnotations(readOnlyHint=True),
)
async def agent_context_health(
    bot_id: str,
    user_id: str | None = None,
) -> dict:
    """Inspect resident context estimate, headroom, thresholds, and capabilities."""
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.get(
            f"{_APP_BASE_URL}/v1/agent-context/health",
            params={k: v for k, v in {"bot_id": bot_id, "user": user_id or current_user_id()}.items() if v},
            timeout=10.0,
        )
        response.raise_for_status()
        return response.json()


@mcp.tool(
    name="agent_context_reset",
    access=Access.ACTS_ON_BOT,
    description=(
        "Reset an idle provider session, preserving durable history. session_policy: "
        "reset_retain_history|reset_without_history; inspect capabilities first."
    ),
)
async def agent_context_reset(
    bot_id: str,
    session_policy: str,
    reason: str = "agent-requested context maintenance",
    user_id: str | None = None,
) -> dict:
    """Safely reset an idle agent session without deleting durable history."""
    async with httpx.AsyncClient(verify=shared_tls()) as client:
        response = await client.post(
            f"{_APP_BASE_URL}/v1/agent-context/reset",
            json={
                "bot_id": bot_id,
                "user": user_id or current_user_id() or None,
                "session_policy": session_policy,
                "reason": reason,
            },
            timeout=15.0,
        )
        if response.status_code in (409, 422):
            return {"success": False, "status_code": response.status_code, "error": response.json().get("detail")}
        response.raise_for_status()
        return response.json()


@mcp.tool(
    name="agent_context_compact",
    access=Access.ACTS_ON_BOT,
    description=(
        "Queue one Claude /compact turn for idle execution; use a stable idempotency_key and "
        "your sender_bot_id."
    ),
)
async def agent_context_compact(
    bot_id: str,
    idempotency_key: str,
    sender_bot_id: str = "",
) -> dict:
    """Queue one durable Claude /compact maintenance turn when the bot is idle.

    The sender comes from your signed turn; ``sender_bot_id`` is only needed
    by callers without one and must match it otherwise.
    """
    key = (idempotency_key or "").strip()
    if not key:
        return {"success": False, "error": "idempotency_key is required"}
    try:
        sender_bot_id = resolve_sender_bot_id(sender_bot_id)
    except SenderIdentityError as exc:
        return {"success": False, "error": str(exc)}
    health = await agent_context_health(bot_id)
    if not (health.get("capabilities") or {}).get("compact"):
        return {
            "success": False,
            "error": f"Backend {health.get('backend')!r} does not support compact",
        }
    return await _enqueue_durable(
        prefer_steer=False,
        target_bot_id=bot_id,
        message="/compact",
        sender_bot_id=sender_bot_id,
        max_tokens=None,
        temperature=0.0,
        timeout_seconds=1800.0,
        idempotency_key=key,
        project_id=None,
        task_id=None,
        message_kind="CONTEXT_MAINTENANCE",
        metadata={"context_action": "compact"},
        session_policy="continue",
        reset_session_before_delivery=None,
        retain_history=None,
        reset_reason=None,
    )
