"""MCP tools for immediate and durable inter-bot communication."""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timedelta, timezone
from typing import Annotated, Any, Literal

import httpx
from agent_bridge.shared_tls import shared_tls
from pydantic import Field

from llm_bawt.bot_access import BotAccessError, BotPolicyResolver
from llm_bawt.bot_access.context import current_bot_access
from llm_bawt.bot_tags import BehaviorTag
from llm_bawt.bot_types import normalize_bot_type
from .bot_access_deliveries import ScopedDeliveryReader
from .delivery_receipt_compact import compact_send_receipt
from llm_bawt.inter_bot_send_targets import SelectorError, TargetSelector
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
from .server import _get_storage, mcp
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


def _compat_hook(name: str, default):
    """Honor legacy tests/importers that monkeypatch helpers on server.py."""
    from . import server

    candidate = getattr(server, name, default)
    return candidate if candidate is not default else default
_BOT_SEND_WAIT_SETTING = "bot_send_wait_seconds"
_bot_send_settings_resolver = None


def _bot_send_wait_ceiling_seconds() -> float:
    global _bot_send_settings_resolver
    try:
        if _bot_send_settings_resolver is None:
            from llm_bawt.runtime_settings import RuntimeSettingsResolver
            _bot_send_settings_resolver = RuntimeSettingsResolver(
                config=_get_storage().config, bot=None,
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
        record = await _compat_hook("_get_json", _get_json)(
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
    get_json = _compat_hook("_get_json", _get_json)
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
        fetched = await get_json(f"/v1/inter-bot-deliveries/{path_id(delivery_id)}")
        if fetched is None:
            return {**current, "success": False, "dispatched": True,
                    "error": "delivery disappeared", "content": ""}
        current = {**current, **fetched}

    status = str(current.get("status")).upper()
    if status != "DELIVERED":
        return {**current, "success": False, "dispatched": True,
                "error": current.get("last_error") or f"delivery {status.lower()}",
                "content": ""}
    turn = await get_json(f"/v1/turn-logs/{path_id(current.get('turn_id'))}") or {}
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


@mcp.tool(name="bots_send_message")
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
    find_existing = _compat_hook("_find_delivery_by_key", _find_delivery_by_key)
    existing = None
    refusal = await _target_refusal(target_bot_id)
    if refusal is not None:
        # A same-key retry reattaches to the delivery accepted before the
        # target went inactive; only genuinely new sends are refused.
        if key:
            try:
                existing = await find_existing(
                    sender_bot_id, target_bot_id.strip().lower(), key)
            except Exception as exc:
                logger.warning("key lookup for refused send failed: %s", exc)
        if existing is None:
            return {"success": False, "dispatched": False, "mode": mode.label,
                    "bot_id": target_bot_id, "sender": sender_bot_id, **refusal}

    durable_kwargs = dict(common, target_bot_id=target_bot_id, reply_mode=mode.label)
    enqueue = _compat_hook("_enqueue_durable", _enqueue_durable)
    if not mode.wait:
        if existing is not None:
            receipt = {**existing, "duplicate": True}
        else:
            receipt = await enqueue(
                prefer_steer=mode.prefer_steer,
                **({"steer_only": True} if mode.steer_only else {}),
                **({"auto": True} if mode.auto else {}),
                **durable_kwargs,
            )
        dispatched = (None if receipt.get("outcome") == "uncertain"
                      else bool(receipt.get("delivery_id")))
        return compact_send_receipt({**receipt, "mode": mode.label, "dispatched": dispatched})

    # A cold resolver cache reads settings from the DB (TASK-3313).
    ceiling = await asyncio.to_thread(_compat_hook(
        "_bot_send_wait_ceiling_seconds", _bot_send_wait_ceiling_seconds
    ))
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
        existing = await find_existing(sender_bot_id, target_bot_id.strip().lower(), key)
    if existing is None:
        active = await _compat_hook("_check_bot_in_turn", _check_bot_in_turn)(target_bot_id)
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
        receipt = await enqueue(prefer_steer=False, **durable_kwargs)
        if not receipt.get("delivery_id"):
            dispatched = None if receipt.get("outcome") == "uncertain" else False
            return {**receipt, "mode": mode.label, "dispatched": dispatched, **clamp}
    else:
        receipt = {**existing, "duplicate": True}

    result = await _compat_hook("_await_delivery", _await_delivery)(receipt, wait_seconds)
    return compact_send_receipt({
        **result,
        "mode": mode.label,
        "bot_id": target_bot_id,
        "sender": sender_bot_id,
        **clamp,
    })


@mcp.tool(name="bots_delivery_get", annotations=ToolAnnotations(readOnlyHint=True))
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


@mcp.tool(name="bots_deliveries_list", annotations=ToolAnnotations(readOnlyHint=True))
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


@mcp.tool(name="bots_delivery_cancel")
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


@mcp.tool(name="agent_context_health", annotations=ToolAnnotations(readOnlyHint=True))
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


@mcp.tool(name="agent_context_reset")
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


@mcp.tool(name="agent_context_compact")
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


def _profile_rows() -> list:
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.utils.config import Config

    try:
        store = BotProfileStore(Config())
        if store.engine is None:
            raise RuntimeError("bot profiles unavailable")
        return store.list_all()
    except Exception:
        raise BotAccessError("policy_unavailable") from None


def _role_capabilities() -> dict[str, tuple[str, ...]]:
    """Each role tag's capability tokens (TASK-1249); an unreadable catalog fails closed."""
    from llm_bawt.bot_tags.store import BotTagStore
    from llm_bawt.runtime_settings import BotProfileStore
    from llm_bawt.utils.config import Config

    try:
        engine = BotProfileStore(Config()).engine
        if engine is None:
            raise RuntimeError("bot profiles unavailable")
        return BotTagStore(engine).capabilities_by_tag()
    except Exception:
        raise BotAccessError("policy_unavailable") from None


def _live_states(profiles: list) -> dict[str, dict]:
    from llm_bawt.bot_live_state import BotIdentity, BotLiveStateReader
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    try:
        engine = get_shared_engine(Config())
    except Exception:
        logger.warning("bot live state: database unavailable", exc_info=True)
        engine = None
    return BotLiveStateReader(engine).read(
        BotIdentity(row.slug, row.bot_type, row.agent_backend) for row in profiles
    )


def _steerable(profiles: list) -> dict[str, bool | None]:
    """Whether a new run of each bot accepts a steer (TASK-1328).

    The dispatcher's own answer: ``bot_steer_caps`` of the bot as it loads it
    for a claim. A turn already running keeps the capabilities it bound with.
    A bot that can't be loaded is null (unknown), never false.
    """
    from llm_bawt.bots import BotManager, refresh_bots
    from llm_bawt.steer_capabilities import NEXT, bot_steer_caps
    from llm_bawt.utils.config import Config

    try:
        refresh_bots()
        manager = BotManager(Config())
    except Exception:
        logger.warning("bot steer capabilities: bot registry unavailable", exc_info=True)
        return {row.slug: None for row in profiles}
    out: dict[str, bool | None] = {}
    for row in profiles:
        try:
            bot = manager.get_bot(row.slug)
            out[row.slug] = None if bot is None else NEXT in bot_steer_caps(bot)
        except Exception:
            logger.warning("bot steer capabilities: %s unreadable", row.slug, exc_info=True)
            out[row.slug] = None
    return out


async def _add_task_titles(states: dict[str, dict]) -> None:
    """Fill ``title`` on each resolved turn task from BawtHub; null if unreadable."""
    from .task_api import api_get

    tasks = [
        turn["task"]
        for state in states.values()
        for key in ("turn", "last_turn")
        if isinstance(turn := state.get(key), dict) and isinstance(turn.get("task"), dict)
    ]
    if not tasks:
        return
    refs = sorted({task["task_ref"] for task in tasks})
    found: dict = {}
    try:
        payload = await api_get("/refs", {"ref": refs})
        found = payload.get("tasks", {}) if isinstance(payload, dict) else {}
    except Exception:
        logger.warning("bot live state: task titles unavailable", exc_info=True)
    for task in tasks:
        match = found.get(task["task_ref"]) if isinstance(found, dict) else None
        if isinstance(match, dict) and match.get("shortId"):
            task["task_ref"] = match["shortId"]
        task["title"] = match.get("title") if isinstance(match, dict) else None


def _discovery_caller(arguments: dict) -> tuple[str | None, str | None]:
    """(signed caller bot, its signed turn id) for discovery (TASK-1249).

    No credential is anonymous: (None, None). A supplied but bad or
    mismatched credential raises ``caller_unavailable``, never anonymous.
    """
    from .bot_access_identity import trusted_caller
    from .task_association import current_task_turn_context

    caller = trusted_caller("bots_list_available", arguments)
    if caller is None:
        return None, None
    if caller.kind != "turn":
        return caller.bot_id, None
    try:
        turn = current_task_turn_context()
    except Exception:
        raise BotAccessError("caller_unavailable") from None
    if (turn.bot_id, turn.user_id) != (caller.bot_id, caller.user_id):
        raise BotAccessError("caller_unavailable")
    return caller.bot_id, turn.turn_id


def _turn_model(turn_id: str, bot_id: str) -> str | None:
    """The endpoint ref a signed turn actually runs on, from its turn log."""
    from sqlalchemy import text

    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    try:
        with get_shared_engine(Config()).connect() as conn:
            return conn.execute(text(
                "SELECT model FROM turn_logs WHERE id = :id AND bot_id = :bot"
            ), {"id": turn_id, "bot": bot_id}).scalar()
    except Exception:
        logger.warning("bot discovery: turn log unavailable", exc_info=True)
        return None


def _route_facts(profiles: list, caller: str | None, turn_id: str | None
                 ) -> tuple[dict[str, dict], str | None]:
    """Per-bot model/provider/quota facts, plus the caller's provider (TASK-1249).

    The provider is the vendor of the bot's bound endpoint, never a guess from
    ``default_model``. Quota comes from the usage report that owns the
    endpoint's access path, read from cache only. A turn caller's provider is
    the model its signed turn runs on; any other caller's is its profile's.
    """
    from llm_bawt.service.usage import get_cached, usage_adapter_for_access_path
    from llm_bawt.service.usage.quota import QUOTA_UNKNOWN, Quota, quota_state
    from llm_bawt.utils.config import Config

    try:
        catalog = Config().ensure_model_catalog()
    except Exception:
        logger.warning("bot discovery: model catalog unavailable", exc_info=True)
        catalog = None

    def endpoint_of(row):
        if catalog is None or getattr(row, "endpoint_id", None) is None:
            return None
        try:
            return catalog.resolve_endpoint(int(row.endpoint_id))
        except Exception:
            return None

    facts: dict[str, dict] = {}
    caller_endpoint = None
    for row in profiles:
        endpoint = endpoint_of(row)
        if row.slug == caller:
            caller_endpoint = endpoint
        adapter = usage_adapter_for_access_path(endpoint.access_path.key) if endpoint else None
        quota = (quota_state(get_cached(adapter.provider), endpoint.model.key)
                 if adapter is not None else Quota(QUOTA_UNKNOWN))
        facts[row.slug] = {
            "endpoint_id": endpoint.id if endpoint else None,
            "model": endpoint.ref if endpoint else None,
            "provider": endpoint.model.vendor if endpoint else None,
            "quota": quota.state,
            "quota_checked_at": quota.checked_at,
        }
    if turn_id is not None and caller is not None:
        ref = _turn_model(turn_id, caller)
        caller_endpoint = catalog.endpoint_by_ref(ref) if catalog is not None and ref else None
    return facts, caller_endpoint.model.vendor if caller_endpoint else None


#: How much of a failed turn's error text a discovery row carries.
_LAST_ERROR_CHARS = 160


def _last_errors(slugs: list[str]) -> dict[str, dict]:
    """Each bot's last finished turn, when it failed (TASK-2910).

    A bot whose latest ended turn errored is likely still broken (an exhausted
    subscription, a dead credential), so discovery shows the code, a short
    text and when. A later successful turn clears it. Unreadable: empty.
    """
    from sqlalchemy import text

    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    try:
        with get_shared_engine(Config()).connect() as conn:
            rows = conn.execute(text(
                "SELECT p.slug, t.error_code, t.error_text, t.ended_at"
                " FROM unnest(CAST(:slugs AS text[])) AS p(slug)"
                " JOIN LATERAL (SELECT status, error_code, error_text, ended_at FROM turn_logs"
                "  WHERE bot_id = p.slug AND ended_at IS NOT NULL"
                "  ORDER BY created_at DESC LIMIT 1) t ON t.status = 'error'"
            ), {"slugs": slugs}).all()
    except Exception:
        logger.warning("bot discovery: last turn errors unavailable", exc_info=True)
        return {}
    return {slug: {k: v for k, v in (
        ("code", code),
        ("error", (error or "")[:_LAST_ERROR_CHARS] or None),
        ("at", ended.isoformat() if ended else None)) if v is not None}
        for slug, code, error, ended in rows}


async def _recent_work(slugs: list[str], limit: int) -> dict[str, dict]:
    """Each bot's recent cards and sessions (TASK-3261), refs as short ids; {} if unreadable."""
    from llm_bawt.bot_recent_work import merge_cards, recent_work as read_recent
    from llm_bawt.utils.config import Config
    from llm_bawt.utils.db import get_shared_engine

    from .task_api import api_get

    def read() -> dict[str, dict]:
        with get_shared_engine(Config()).connect() as conn:
            return read_recent(conn, slugs, limit)

    try:
        work = await asyncio.to_thread(read)
    except Exception:
        logger.warning("bot discovery: recent work unavailable", exc_info=True)
        return {}
    refs = sorted({card["task"] for entry in work.values() for card in entry["cards"]})
    aliases: dict[str, str] = {}
    if refs:
        try:
            payload = await api_get("/refs", {"ref": refs})
            found = payload.get("tasks", {}) if isinstance(payload, dict) else {}
            aliases = {ref: match["shortId"] for ref, match in found.items()
                       if isinstance(match, dict) and match.get("shortId")}
        except Exception:
            logger.warning("bot discovery: recent work refs unresolved", exc_info=True)
    merge_cards(work, aliases, limit)
    return work


def _task_ref(turn: Any) -> str | None:
    task = turn.get("task") if isinstance(turn, dict) else None
    return task.get("task_ref") if isinstance(task, dict) else None


def _compact_bot(entry: dict) -> dict:
    """One short discovery row (TASK-2249); ``detail="full"`` keeps the rest."""
    row: dict[str, Any] = {"slug": entry["slug"], "tags": entry["tags"],
                           "capabilities": entry["capabilities"]}
    if entry.get("model"):
        row["model"] = entry["model"]
        row["endpoint_id"] = entry.get("endpoint_id")
    if entry.get("last_error"):
        row["last_error"] = entry["last_error"]
    if entry.get("provider"):
        row["provider"] = entry["provider"]
    if entry.get("quota") not in (None, "unknown"):
        row["quota"] = entry["quota"]
    state = entry.get("state")
    if not isinstance(state, dict):
        return row
    turn = state.get("turn")
    if isinstance(turn, dict):
        row["turn"] = {k: v for k, v in (("kind", turn.get("kind")), ("task", _task_ref(turn)),
                                         ("started_at", turn.get("started_at"))) if v is not None}
    last = state.get("last_turn")
    if isinstance(last, dict):
        row["last_turn"] = {k: v for k, v in (("ended_at", last.get("ended_at")),
                                              ("task", _task_ref(last))) if v is not None}
    queued = state.get("queued_deliveries")
    if isinstance(queued, dict) and queued.get("count"):
        row["queued"] = queued["count"]
    if state.get("gated") is not False:  # true, or null when unreadable
        row["gated"] = state.get("gated")
        gate = state.get("gate")
        if isinstance(gate, dict):
            row["gate"] = {k: v for k, v in gate.items() if k != "id" and v is not None}
    if state.get("pending_approvals"):
        row["pending_approvals"] = state["pending_approvals"]
    location = state.get("location")
    if isinstance(location, dict):
        row["location"] = location.get("house") or location.get("runtime")
        if location.get("house") and location.get("house_live") is not True:
            status = "down" if location.get("house_live") is False else "lease unknown"
            row["location"] = f'{location.get("runtime")} ({location["house"]} {status})'
    session = state.get("session")
    if isinstance(session, dict) and session.get("prompt_stale"):
        row["prompt_stale"] = True
    if state.get("steerable") is not True:  # false, or null when unknown
        row["steerable"] = state.get("steerable")
    if state.get("unavailable"):
        row["unavailable"] = state["unavailable"]
    return row


@mcp.tool(name="bots_list_available", annotations=ToolAnnotations(readOnlyHint=True))
async def list_available_bots(
    tag: Annotated[str | None, Field(description="Only bots with this tag.")] = None,
    capability: Annotated[str | None, Field(
        description="Only bots whose tags grant this capability."
    )] = None,
    include_state: Annotated[bool, Field(
        description="Add state.turn.kind (idle/reserved/executing/ambiguous) and the other live fields."
    )] = True,
    location: Annotated[str | None, Field(
        description="Only bots on claude-code-bridge, house, hN or app."
    )] = None,
    detail: Annotated[Literal["compact", "full"], Field(
        description='"compact" (default): one short row per bot. "full": every route and state field.'
    )] = "compact",
    recent_work: Annotated[int, Field(
        ge=0, le=10,
        description="Add each bot's last N cards (0 = off): session, last progress, turns, resident context, compactions, and its main session.",
    )] = 0,
) -> list[dict]:
    """List bots available as inter-bot message targets, each with its tags.

    Read in-process (TASK-1329). Private and inactive bots are never listed. An
    unreadable policy or profile table raises ``policy_unavailable``, never an
    unfiltered or partial list. An unknown ``tag`` raises instead of matching
    nothing.

    ``capabilities`` (TASK-1249) is the sorted union of the capability tokens
    of the bot's tags; ``capability`` filters on it. Tokens are operator data
    and opaque here. An unknown ``capability`` raises like an unknown tag.

    Route facts (TASK-1249): ``model`` is the bound endpoint ref and
    ``provider`` its model vendor, null when unbound. ``quota`` is
    available/exhausted/unknown from cached usage for that access path, with
    ``quota_checked_at`` (unix seconds) of the snapshot. A signed caller is
    left out of the list, and ``same_provider_as_caller`` is a bool only when
    both providers are known; an unsigned caller gets null and is not excluded.

    ``state`` (TASK-1400) is an advisory, unlocked read: turn comes from the
    admission classifier, so it matches what a send would see at that moment.
    A source that can't be read is named in ``state.unavailable`` with null
    fields, never reported as idle. Task counts live in BawtHub (``tasks_list``).
    ``state.turn.task``/``state.last_turn.task`` (TASK-1754): the task that turn
    works on, ``{task_ref, title, source}``; source is association, delivery or
    mutation; null when none resolves.
    ``state.location`` (TASK-2116): where the bot's new turns run, resolved like
    the dispatcher (house lease, then the backend's bridge), never from the
    model; see ``llm_bawt.bot_location``. ``location`` filters on it.
    ``state.steerable`` (TASK-1328): whether a message sent while the bot is
    busy can steer its next run instead of queueing as a new turn; the
    dispatcher's own ``bot_steer_caps`` answer, null when unknown.

    ``detail`` (TASK-2249): "compact" (default) projects each bot to
    ``_compact_bot`` (slug, tags, capabilities, provider, non-unknown quota,
    turn/last turn kind, task ref and time, queued, gated/gate, approvals,
    location, prompt_stale, steerable only when not true, unavailable); empty
    and null fields are left out, except ``steerable: null`` (unknown).
    "full" returns every field above.

    ``recent_work`` (TASK-3261): with N > 0 each row gains ``recent_work``:
    ``main`` (the bot's active chat session) and ``cards``, its last N cards
    newest first as ``{task, session, last, turns, resident_k, compactions}``
    over the last 72 hours; see ``llm_bawt.bot_recent_work``. Off by default.
    """
    from llm_bawt.bot_location import location_runtimes, read_locations

    caller, turn_id = _discovery_caller(
        {"tag": tag, "capability": capability, "include_state": include_state,
         "location": location, "detail": detail, "recent_work": recent_work})
    # Policy first: a profile created after the snapshot is unknown, so hidden.
    access = await _policy_resolver().resolve()
    wanted = None
    if tag is not None:
        wanted = tag.strip().lower()
        if wanted not in access.tags.catalog:
            raise ValueError(f"unknown tag {tag!r}")
    by_tag = await asyncio.to_thread(_role_capabilities)

    def capabilities_of(slug: str) -> list[str]:
        return sorted({c for t in access.tags.tags.get(slug, ()) for c in by_tag.get(t, ())})

    wanted_capability = None
    if capability is not None:
        wanted_capability = capability.strip()
        if not any(wanted_capability in caps for caps in by_tag.values()):
            raise ValueError(f"unknown capability {capability!r}")
    every = await asyncio.to_thread(_profile_rows)
    profiles = [
        row for row in every
        if access.tags.excluded_reason(row.slug) is None
        and row.slug != caller
        and (wanted is None or wanted in access.tags.tags.get(row.slug, ()))
        and (wanted_capability is None or wanted_capability in capabilities_of(row.slug))
    ]
    wanted_location = (location or "").strip().lower() or None  # blank = no filter
    locations = await read_locations(profiles) if include_state or wanted_location else {}
    if wanted_location is not None:
        profiles = [row for row in profiles
                    if wanted_location in location_runtimes(locations[row.slug])]
    # The caller's own row may be hidden from the list but still names its route.
    routed = profiles + [row for row in every if row.slug == caller]
    facts, caller_provider = await asyncio.to_thread(_route_facts, routed, caller, turn_id)
    states = await asyncio.to_thread(_live_states, profiles) if include_state and profiles else {}
    steerable = await asyncio.to_thread(_steerable, profiles) if include_state and profiles else {}
    errors = (await asyncio.to_thread(_last_errors, [row.slug for row in profiles])
              if include_state and profiles else {})
    await _add_task_titles(states)
    work = await _recent_work([row.slug for row in profiles], recent_work) if recent_work else {}
    listed = []
    for row in profiles:
        route = facts[row.slug]
        known = caller is not None and None not in (route["provider"], caller_provider)
        same = route["provider"] == caller_provider if known else None
        entry = {
            "slug": row.slug,
            "name": row.name or row.slug,
            "bot_type": normalize_bot_type(row.bot_type, row.agent_backend),
            "description": row.description or "",
            "default_model": row.default_model or "",
            "agent_backend": row.agent_backend,
            "tags": sorted(access.tags.tags.get(row.slug, ())),
            "capabilities": capabilities_of(row.slug),
            **route,
            "same_provider_as_caller": same,
        }
        if include_state:
            entry["state"] = {**states[row.slug], "location": locations[row.slug],
                              "steerable": steerable.get(row.slug)}
            if errors.get(row.slug):
                entry["last_error"] = errors[row.slug]
        row_out = entry if detail == "full" else _compact_bot(entry)
        if row.slug in work:
            row_out["recent_work"] = work[row.slug]
        listed.append(row_out)
    return listed
