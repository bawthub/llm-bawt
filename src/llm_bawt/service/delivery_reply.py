"""Resolve an ordinary queued chat receipt against its exact durable turn.

Consumers must not mistake DELIVERED (transport completion) for an answer until
that delivery's finished turn and original message identity agree.
"""

from __future__ import annotations

import asyncio
from functools import partial
from typing import Any, Callable

from ..delivery.steer_fence import USER_CANCELLED
from ..statuses import DELIVERY_REPLY_PENDING, TURN_STOPPED, TURN_SUCCEEDED

# Ordinary agent admission never answers inline: it returns one of these
# receipts. Every consumer recognizes them through this single definition.
QUEUED_RECEIPT = "chat.completion.queued"
IN_FLIGHT_RECEIPT = "chat.completion.in_flight"
ACCEPTED_RECEIPTS = frozenset({QUEUED_RECEIPT, IN_FLIGHT_RECEIPT})

# TASK-2295: a stopped turn keeps its FAILED status for every existing
# consumer (it is not a verified answer), but carries ``stopped=True`` and its
# saved partial text so the public chat API can present it like a stopped
# chat turn. The CANCELLED notice is the one InterBotDeliveryStore stamps when
# the user stops a delivery before its run starts.
USER_STOP_BEFORE_RUN = "Stopped by user"


PRIVATE_REPLY_GONE = "This private conversation has ended, so its reply is no longer available"


def _reply_text(turns: Any, turn_id: str, turn: Any) -> str | None:
    """The turn's reply, or None when a private one is gone (TASK-4010).

    A private turn's row holds no text: its reply is only in app memory, until
    the conversation ends or the app restarts.
    """
    from ..sessions.persistence import persistence_for_turn
    from ..sessions.private_prompts import turn_is_private

    sink = persistence_for_turn(turn_id)
    text = sink.reply_text(turn)
    engine = getattr(turns, "engine", None)
    if text == "" and not sink.private and engine is not None and turn_is_private(engine, turn_id):
        return None
    return text


def _with_reply(receipt: dict[str, Any], turns: Any, turn: Any) -> dict[str, Any]:
    """Fill a finished turn's receipt; a lost reply is an error, never a blank answer."""
    text = _reply_text(turns, receipt["turn_id"], turn)
    if text is None:
        return {**receipt, "status": "UNRESOLVED", "error": PRIVATE_REPLY_GONE}
    receipt["response_text"] = text
    if animation := getattr(turn, "animation", None):
        receipt["animation"] = animation
    return receipt


def is_accepted_receipt(value: Any) -> bool:
    """True when a chat result is an admission receipt rather than a reply."""
    return isinstance(value, dict) and value.get("object") in ACCEPTED_RECEIPTS


def _same_user(stored: Any, requested: Any) -> bool:
    """User ids match case-insensitively, as stored authors are normalized."""
    return (str(stored or "").strip().lower() == str(requested or "").strip().lower()
            and bool(str(requested or "").strip()))


class DeliveryReplyMismatch(ValueError):
    """The receipt does not belong to the supplied original request."""


def resolve_delivery_reply(
    deliveries: Any,
    turns: Any,
    delivery_id: str,
    *,
    bot_id: str,
    user_id: str,
    user_message_id: str,
    include_voice_binding: bool = False,
) -> dict[str, Any] | None:
    """Return a pending/terminal receipt, or None for an unknown delivery.

    No partial output is exposed. A terminal delivery with missing or mismatched
    turn data remains explicitly unresolved instead of manufacturing a reply.
    A message that joined the user's other one at the start of a turn
    (TASK-5186) reports that turn, through the delivery that started it.
    A FAILED original that was retried (a restart retry after its host shut
    down, TASK-1231B) reports its verified child's progress and reply instead;
    the child is system-authored, so it is matched to the original by
    provenance rather than by author.
    """
    record = deliveries.get(delivery_id)
    if record is None:
        return None
    if (
        record.target_bot_id != bot_id
        or record.author_entity_type != "user"
        # Delivery authors are stored normalized (AuthorReference.user lowercases),
        # while callers pass the raw sign-in id, which may be mixed case.
        or not _same_user(record.author_entity_id, user_id)
        or record.user_message_id != user_message_id
        or not (record.metadata or {}).get("ordinary_chat")
    ):
        raise DeliveryReplyMismatch("delivery receipt does not match the original request")
    head = _batch_head(deliveries, record)
    speaker = _speaker(deliveries, record, head) if include_voice_binding else {}
    if record.status == "FAILED":
        from ..delivery.retry import verified_retry_child

        child = verified_retry_child(deliveries, head or record)
        if child is not None and child.target_bot_id == bot_id:
            receipt = _receipt(child, turns, bot_id=bot_id, user_id=user_id,
                               user_message_id=child.user_message_id)
            receipt["delivery_id"] = record.id  # the identity the caller waits on
            receipt["retry_delivery_id"] = child.id
            if include_voice_binding:
                receipt.update(voice_direct_reply=True, **speaker)
            return receipt
    if record.status == "DELIVERED" and record.delivery_mode == "steer":
        return _merged_reply(deliveries, record, turns, bot_id=bot_id, user_id=user_id,
                             include_binding=include_voice_binding)
    receipt = _receipt(record, turns, bot_id=bot_id, user_id=user_id,
                       user_message_id=head.user_message_id if head else user_message_id,
                       turn_id=head.turn_id if head else None)
    if head is not None:
        receipt["merged_into_message_id"] = head.user_message_id
    if include_voice_binding:
        receipt.update(voice_direct_reply=record.delivery_mode != "steer", **speaker)
        if record.status in DELIVERY_REPLY_PENDING and record.delivery_mode == "steer" and record.target_turn_id:
            receipt["joining_turn_id"] = record.target_turn_id
        if ((record.metadata.get("ordinary_chat") or {}).get("voice_input")
                and record.status == "CANCELLED" and record.last_error == USER_CANCELLED
                and record.delivery_mode == "steer" and record.target_turn_id):
            # TASK-3911: speaking it cut the running turn's speech, so the call
            # still owes that turn's reply. Its message row may be deleted.
            turn = turns.get_turn(record.target_turn_id)
            if turn is not None and turn.bot_id == bot_id and _same_user(turn.user_id, user_id):
                receipt["voice_binding"] = _voice_binding(record, turn)
    return receipt


def _batch_head(deliveries: Any, record: Any) -> Any:
    """The delivery whose turn carries this message, while it rides one; else None."""
    if record.delivery_mode != "batched" or not record.batch_head_id:
        return None
    return deliveries.get(record.batch_head_id)


def _speaker(deliveries: Any, record: Any, head: Any) -> dict[str, Any]:
    """Which message's call speaks a reply that several spoken ones share."""
    from ..delivery.user_batch import speaking_message

    if head is None and record.status != "FAILED" and not record.metadata.get("batch_member_ids"):
        return {}  # it has a turn, or a wait, of its own
    message_id = speaking_message(getattr(deliveries, "engine", None), (head or record).id)
    return {"voice_speaker_message_id": message_id} if message_id else {}


def _voice_binding(record: Any, turn: Any) -> dict[str, Any]:
    from ..delivery.dispatcher_steer import SteerGeneration

    return {"turn_id": turn.id, "run_request_id": turn.agent_request_id,
            "steer_rpc_id": SteerGeneration.of(record).request_id}


def _merged_reply(deliveries: Any, record: Any, turns: Any, *, bot_id: str, user_id: str,
                  include_binding: bool) -> dict[str, Any]:
    """The reply of the running turn this message was merged into (TASK-4014).

    ``merged_into_message_id`` names the message that started that turn: it
    gets the same reply.

    DELIVERED here acknowledges persisted transport acceptance, not a model
    answer. The injected message must still belong to the target's durable
    conversation. No heuristic latest-turn lookup or resubmission is allowed.
    """
    receipt = {"delivery_id": record.id, "status": "UNRESOLVED",
               "turn_id": record.target_turn_id, "user_message_id": record.user_message_id}
    engine = getattr(deliveries, "engine", None)
    turn = turns.get_turn(record.target_turn_id) if record.target_turn_id else None
    if (engine is None or record.transport_accepted_at is None or turn is None
            or turn.bot_id != bot_id or not _same_user(turn.user_id, user_id)):
        return receipt
    bound = _merged_session(engine, record, turn, bot_id=bot_id, user_id=user_id)
    selected = (record.metadata.get("ordinary_chat") or {}).get("session_id")
    if not bound or (selected is not None and str(bound) != selected.strip()):
        from ..sessions.private_prompts import turn_is_private

        if turn.ended_at is not None and turn_is_private(engine, turn.id):
            receipt["error"] = PRIVATE_REPLY_GONE
        return receipt
    receipt["merged_into_message_id"] = turn.trigger_message_id
    # This binding proves persisted acceptance, NOT consumption or an answer.
    # Voice's next-step observer must separately match an ordered started frame.
    if include_binding:
        receipt["voice_binding"] = {**_voice_binding(record, turn), "session_id": str(bound)}
    return _finished_reply(receipt, turns, turn)


def _merged_session(engine: Any, record: Any, turn: Any, *, bot_id: str, user_id: str) -> Any:
    """The conversation holding both the merged message and the turn's own."""
    from sqlalchemy import text

    from ..sessions.persistence import persistence_for_turn
    from ..utils.bot_partition import sanitize_table_name

    sink = persistence_for_turn(turn.id)
    if sink.private:  # its messages are only in app memory
        return sink.session_holding(turn.trigger_message_id, record.user_message_id)
    with engine.connect() as conn:
        return conn.execute(text("""
            SELECT s.id FROM messages injected
            JOIN messages original ON original.bot_id=injected.bot_id
              AND original.id=:trigger AND original.session_id=injected.session_id
            JOIN sessions s ON s.id=injected.session_id AND s.bot_id=:bot
              AND lower(trim(s.user_id))=:user
            WHERE injected.bot_id=:storage_bot AND injected.id=:message AND injected.role='user'
              AND injected.author_entity_type='user' AND injected.author_entity_id=:user
              AND (injected.interrupt_source_message_id IS NULL
                   OR injected.interrupt_source_message_id=:trigger)
              AND s.status <> 'deleted'
        """), {"bot": bot_id, "storage_bot": sanitize_table_name(bot_id),
                 "user": user_id.strip().lower(), "trigger": turn.trigger_message_id,
                 "message": record.user_message_id}).scalar_one_or_none()


def _receipt(
    record: Any, turns: Any, *, bot_id: str, user_id: str, user_message_id: str, turn_id: str | None = None,
) -> dict[str, Any]:
    """``user_message_id`` and ``turn_id`` name the turn that answers; its own unless it rides another's."""
    turn_id = turn_id or record.turn_id
    receipt: dict[str, Any] = {
        "delivery_id": record.id,
        "status": record.status,
        "turn_id": turn_id,
        "user_message_id": record.user_message_id,
    }
    if record.status != "DELIVERED":
        if record.status in {"FAILED", "CANCELLED"}:
            receipt["error"] = record.last_error or record.status.lower()
        if record.status == "CANCELLED" and record.last_error == USER_STOP_BEFORE_RUN:
            receipt.update(stopped=True, response_text="")
        return receipt

    turn = turns.get_turn(turn_id)
    if (
        turn is None
        or turn.bot_id != bot_id
        or not _same_user(turn.user_id, user_id)
        or turn.trigger_message_id != user_message_id
    ):
        receipt["status"] = "UNRESOLVED"
        return receipt
    return _finished_reply(receipt, turns, turn)


def _finished_reply(receipt: dict[str, Any], turns: Any, turn: Any) -> dict[str, Any]:
    """Fill the receipt from a turn already proven to answer its message."""
    receipt["status"] = "DELIVERED"
    if turn.ended_at is None:
        # TASK-2295: a user Stop settles the delivery before the turn's own
        # terminal commit lands. The exact turn is still finishing, not lost.
        receipt["status"] = "IN_FLIGHT"
        return receipt
    if turn.status in TURN_STOPPED and not turn.error_text:
        receipt.update(status="FAILED", error="Turn was stopped", stopped=True,
                       response_text=_reply_text(turns, receipt["turn_id"], turn) or "")
        return receipt
    if turn.status not in TURN_SUCCEEDED or turn.error_text:
        receipt.update(status="FAILED", error="Turn ended without a verified answer")
        return receipt
    return _with_reply(receipt, turns, turn)


def resolve_direct_turn_reply(
    turns: Any, turn_id: str, *, bot_id: str, user_id: str,
    user_message_id: str,
) -> dict[str, Any] | None:
    """Reattach to an exact direct-start turn without submitting it again."""
    turn = turns.get_turn(turn_id)
    if turn is None:
        return None
    if (turn.bot_id != bot_id or not _same_user(turn.user_id, user_id)
            or turn.trigger_message_id != user_message_id):
        raise DeliveryReplyMismatch("direct turn does not match the original request")
    if turn.ended_at is None:
        return {"turn_id": turn_id, "status": "IN_FLIGHT"}
    if turn.status in TURN_STOPPED and not turn.error_text:
        return {"turn_id": turn_id, "status": "FAILED", "stopped": True,
                "response_text": _reply_text(turns, turn_id, turn) or ""}
    if turn.status not in TURN_SUCCEEDED or turn.error_text:
        return {"turn_id": turn_id, "status": "FAILED"}
    return _with_reply({"turn_id": turn_id, "status": "DELIVERED"}, turns, turn)


async def _wait_exact_reply(
    resolve: Callable[..., dict[str, Any] | None], args: tuple[Any, ...],
    *, bot_id: str, user_id: str, user_message_id: str,
    timeout_seconds: float, pending: frozenset[str],
) -> dict[str, Any]:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout_seconds
    while True:
        receipt = await asyncio.to_thread(
            resolve, *args, bot_id=bot_id, user_id=user_id,
            user_message_id=user_message_id,
        )
        if receipt is None:
            raise DeliveryReplyMismatch("original reply receipt disappeared")
        if receipt["status"] not in pending or loop.time() >= deadline:
            return receipt
        await asyncio.sleep(min(1.0, max(0.0, deadline - loop.time())))


async def wait_for_direct_turn_reply(
    turns: Any, turn_id: str, *, bot_id: str, user_id: str,
    user_message_id: str, timeout_seconds: float,
) -> dict[str, Any]:
    """Wait on the original turn only; never replay an ambiguous submission."""
    return await _wait_exact_reply(
        resolve_direct_turn_reply, (turns, turn_id), bot_id=bot_id,
        user_id=user_id, user_message_id=user_message_id,
        timeout_seconds=timeout_seconds, pending=frozenset({"IN_FLIGHT"}),
    )


async def wait_for_delivery_reply(
    deliveries: Any,
    turns: Any,
    delivery_id: str,
    *,
    bot_id: str,
    user_id: str,
    user_message_id: str,
    timeout_seconds: float,
    voice: bool = False,
) -> dict[str, Any]:
    """Bounded reattachment to one exact receipt; never start a second turn."""
    return await _wait_exact_reply(
        partial(resolve_delivery_reply, include_voice_binding=True) if voice else resolve_delivery_reply, (deliveries, turns, delivery_id),
        bot_id=bot_id, user_id=user_id, user_message_id=user_message_id,
        timeout_seconds=timeout_seconds,
        pending=DELIVERY_REPLY_PENDING,
    )


async def wait_for_receipt_reply(
    deliveries: Any, turns: Any, receipt: dict[str, Any], *,
    bot_id: str, user_id: str, timeout_seconds: float, voice: bool = False,
) -> dict[str, Any]:
    """Wait on whichever exact identity an accepted receipt names."""
    user_message_id = str(receipt.get("user_message_id") or "")
    if receipt.get("object") == QUEUED_RECEIPT and receipt.get("delivery_id"):
        return await wait_for_delivery_reply(
            deliveries, turns, str(receipt["delivery_id"]), bot_id=bot_id,
            user_id=user_id, user_message_id=user_message_id,
            timeout_seconds=timeout_seconds, voice=voice,
        )
    if receipt.get("object") == IN_FLIGHT_RECEIPT and receipt.get("turn_id"):
        return await wait_for_direct_turn_reply(
            turns, str(receipt["turn_id"]), bot_id=bot_id, user_id=user_id,
            user_message_id=user_message_id, timeout_seconds=timeout_seconds,
        )
    raise DeliveryReplyMismatch("accepted receipt names no reply identity")
