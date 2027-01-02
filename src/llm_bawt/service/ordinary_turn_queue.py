"""Durable PostgreSQL admission for every ordinary agent START.

The full request is committed to the existing delivery outbox before any bridge
work, thread rotation, or UI turn_start. Even an idle target is dispatched by
the fenced outbox owner: an HTTP worker cannot strand an admitted direct start
between its turn-log insert and bridge publication.
"""
from __future__ import annotations

import logging
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4

from sqlalchemy import text

from agent_bridge.maintenance import is_new_command

from ..bot_types import durable_agent_backend
from ..delivery.images import payload_steer_attachment_ids, steer_takes_attachments
from ..delivery.queued_send_join import join_waiting_send
from ..inspection_admission import INSPECTION_QUEUE_FIELD, restore_queued_admission
from ..message_authorship import AuthorReference
from ..request_identity import AdmissionUnavailable, canonical_uuid
from .delivery_reply import IN_FLIGHT_RECEIPT, QUEUED_RECEIPT
from .delivery_wait_reason import wait_reason as read_wait_reason
from ..steer_capabilities import run_steer_caps
from ..utils.bot_lock import lock_target

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OrdinaryTurnDecision:
    state: str  # queued | already_started
    turn_id: str
    user_message_id: str
    assistant_message_id: str
    delivery_id: str | None = None
    delivery_status: str | None = None
    bot_id: str | None = None
    user_id: str | None = None
    # TASK-1676: why a QUEUED row waits (``delivery_wait_reason``), else None.
    wait_reason: dict[str, Any] | None = None
    # Advisory admission snapshot, not an acknowledgement of bridge acceptance.
    # Absent for typed requests; false for holds, unready/unknown or unsafe runs.
    steer_capable: bool | None = None
    busy: bool | None = None
    # TASK-4901: the submitted message, when it was added to the waiting one
    # that ``user_message_id`` names.
    joined_message_id: str | None = None
    joined_text: str | None = None

    def receipt(self) -> dict[str, Any]:
        result = {
            "object": QUEUED_RECEIPT if self.delivery_id else IN_FLIGHT_RECEIPT,
            "turn_id": self.turn_id,
            "user_message_id": self.user_message_id,
            "assistant_message_id": self.assistant_message_id,
        }
        if self.steer_capable is not None:
            result["steer_capable"] = self.steer_capable
        if self.busy is not None:
            result["busy"] = self.busy
        if self.joined_message_id:
            result.update(joined_message_id=self.joined_message_id, joined_text=self.joined_text)
        if self.bot_id:
            result["bot_id"] = self.bot_id
        if self.user_id:
            result["user_id"] = self.user_id
        if self.delivery_id:
            result["delivery_id"] = self.delivery_id
            result["status"] = self.delivery_status or "QUEUED"
            if self.wait_reason is not None:
                result["wait_reason"] = self.wait_reason
        elif self.delivery_status:
            # An exact retry can arrive after its directly started turn ended.
            # Do not describe a terminal row as work that is still in flight.
            result["status"] = self.delivery_status
        return result


def admit_agent_request(
    service: Any, request: Any, *, bot_id: str, user_id: str, user_prompt: str,
    chat_reset: bool = False, allow_steer: bool = True,
) -> OrdinaryTurnDecision:
    """Submit one ordinary request through the durable dispatcher."""
    # Preserve omission provenance before the queued request is normalized.
    queued_request = request
    queue = getattr(service, "_ordinary_turn_queue", None)
    if queue is None:
        queue = OrdinaryTurnQueue(service._turn_log_store, service.dispatcher.store)
    return queue.decide(
        request=queued_request, bot_id=bot_id, user_id=user_id, user_prompt=user_prompt,
        chat_reset=chat_reset, **({} if allow_steer else {"allow_steer": False}),
    )


def admit_ordinary_agent_turn(
    service: Any, bot: Any, request: Any, *, is_agent_backend: bool,
    admission_claim: Any, bot_id: str, user_id: str, user_prompt: str,
    trigger_message_id: str, side: bool = False,
) -> OrdinaryTurnDecision | None:
    """The one ordinary-start admission branch shared by stream and nonstream.

    Returns None for ordinary chat, non-durable harnesses, explicitly selected
    threads, or work already holding a trusted durable admission claim. A
    continuous chat /new uses the same WAIT queue as an agent /new.
    """
    if admission_claim is not None or side:  # a side chat starts directly
        return None
    if is_agent_backend:
        if durable_agent_backend(bot) is None:
            return None
    elif not is_new_command(user_prompt) or getattr(request, "session_id", None):
        return None
    # Direct paths minted a provisional trigger above; durable admission must
    # not present that value as a caller-supplied UUID when the request omitted it.
    from .first_run import ready_reply

    # TASK-5043: a message BawtHub answers itself never joins the model's running turn.
    own_turn = is_agent_backend and ready_reply(
        service.config, bot_id, user_id, user_prompt, session_id=getattr(request, "session_id", None))
    decision = admit_agent_request(
        service, request, bot_id=bot_id, user_id=user_id, user_prompt=user_prompt,
        chat_reset=not is_agent_backend, allow_steer=not own_turn,
    )
    dispatcher = service.dispatcher
    if decision.delivery_id:
        record = dispatcher.store.get(decision.delivery_id) if decision.delivery_status == "QUEUED" else None
        if record is not None and record.status == "QUEUED":
            dispatcher.announce_admitted(record)
        else:
            dispatcher.wake(bot_id)
    return decision


def payload_has_media(payload: dict) -> bool:
    """True when the last user message carries attachment IDs or image parts."""
    for message in reversed(payload.get("messages") or []):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        if message.get("attachment_ids"):
            return True
        content = message.get("content")
        return isinstance(content, list) and any(
            isinstance(part, dict) and part.get("type") in ("image_url", "file") for part in content
        )
    return bool(payload.get("attachment_ids"))


class OrdinaryTurnQueue:
    """Enqueue the full request under the target lock, including idle work."""

    def __init__(self, turns: Any, deliveries: Any):
        if (turns is None or deliveries is None or turns.engine is None
                or deliveries.engine is not turns.engine):
            raise AdmissionUnavailable("ordinary agent admission needs the shared delivery database")
        self.turns = turns
        self.deliveries = deliveries

    def decide(
        self, *, request: Any, bot_id: str, user_id: str, user_prompt: str,
        chat_reset: bool = False, allow_steer: bool = True,
    ) -> OrdinaryTurnDecision:
        """``allow_steer=False`` (TASK-3406): typed text that must be its own
        next turn, never a steer into whatever run is live at the claim."""
        message_id = getattr(request, "user_message_id", None)
        # TASK-3360: inline attachment bytes never enter the durable row.
        from ..sessions.private_attachments import vault_inline_data

        payload = vault_inline_data(request.model_dump(exclude_none=True, exclude={"join"}))
        voice_input = bool(getattr(request, "voice_input", False))
        raw_sender = getattr(request, "_internal_inter_bot_sender_id", None)
        # TASK-3406: the user's own typed text (a `/msg` from another chat, or a
        # composer send that queued behind one) joins a running turn at its next
        # step, like a spoken line. The claim fences it to the same conversation.
        # Inline media, Send anyway, resets and "Send after this turn" (TASK-3514)
        # keep waiting for the turn to end. Stored images ride the steer when
        # the run takes images (TASK-3718; the claim checks the run's caps).
        user_text_steer = (
            allow_steer and not voice_input and not chat_reset
            and not bool(getattr(request, "after_turn", False))
            and not (isinstance(raw_sender, str) and raw_sender.strip())
            and not bool(getattr(request, "send_past_freeze", False))
        )
        # /new is ordered. A request to resume playback also waits for the
        # interrupted reply's written text rather than steering the work again.
        resume = voice_input and payload.get("own_narrator") and payload.get("narrator_resume_heard")
        payload.update(bot_id=bot_id, user=user_id,
                       prefer_steer=((voice_input or user_text_steer) and not resume and not is_new_command(user_prompt)
                                     and payload_steer_attachment_ids(payload) is not None))
        if payload["prefer_steer"] and user_text_steer:
            payload["user_text_steer"] = True
        # This server-owned field is intentionally excluded by Pydantic's public
        # model_dump, but an accepted deferred run must see the same context.
        context = getattr(request, "client_system_context", None)
        if context is not None:
            payload["client_system_context"] = context
        sender = getattr(request, "_internal_inter_bot_sender_id", None)
        sender = sender.strip().lower() if isinstance(sender, str) and sender.strip() else None
        author = AuthorReference.bot(sender) if sender else AuthorReference.user(user_id)
        if sender is None and getattr(request, "stream", False):
            proof = restore_queued_admission(
                getattr(request, "_inspection_web_admission", None), bot_id=bot_id, user_id=user_id,
            )
            if proof is not None:
                payload[INSPECTION_QUEUE_FIELD] = list(proof)
        sender_id = sender or bot_id
        key = f"ordinary:{canonical_uuid(message_id, 'user_message_id')}" if message_id else None
        # TASK-2853: only the user's own chat may confirm Send anyway past a freeze.
        force = sender is None and bool(getattr(request, "send_past_freeze", False))
        with self.turns.engine.begin() as conn:
            lock_target(conn, bot_id)
            metadata = {"ordinary_chat": {
                "session_id": getattr(request, "session_id", None),
                "stream": bool(getattr(request, "stream", False)),
            }}
            if voice_input:
                metadata["ordinary_chat"]["voice_input"] = True
            if sender is None and message_id and not chat_reset:
                # TASK-4901: one waiting message per person, before any row is written.
                joined = join_waiting_send(
                    conn, bot_id=bot_id, user_id=user_id, message_id=message_id,
                    session_id=getattr(request, "session_id", None), message=user_prompt, payload=payload,
                    join=getattr(request, "join", None),
                )
                if joined is not None:
                    return OrdinaryTurnDecision(
                        "queued", joined.turn_id, joined.user_message_id,
                        joined.assistant_message_id, joined.id, joined.status,
                        bot_id=bot_id, user_id=user_id, joined_message_id=message_id,
                        joined_text=joined.message,
                        wait_reason=read_wait_reason(conn, bot_id) if joined.status == "QUEUED" else None,
                    )
            # Preserve the exact visible command. Only a trusted claimed
            # follow-up may override the bridge's outbound message with its task.
            from .session_lifecycle.execution import NewSessionExecution

            follow_up = NewSessionExecution.typed_follow_up(user_prompt)
            if is_new_command(user_prompt) and not getattr(request, "session_id", None):
                from .session_lifecycle.intent import (
                    Admission, Continuity, NewSessionIntent, Origin,
                )
                from .side_chat import end_side_locked

                # TASK-3887: /new takes both conversations' history, so the side
                # chat ends with main; a running one refuses (side_running).
                end_side_locked(conn, bot_id, user_id)
                if follow_up is not None:
                    payload["inter_bot_typed_follow_up"] = True

                old_id = conn.execute(text("""
                    SELECT id FROM sessions WHERE bot_id=:bot AND user_id=:user
                      AND status='active' AND ended_at IS NULL
                """), {"bot": bot_id, "user": user_id}).scalar_one_or_none()
                intent = NewSessionIntent(
                    bot_id=bot_id, user_id=user_id, author=author,
                    continuity=Continuity.CONFIGURED, admission=Admission.WAIT,
                    origin=Origin.CHAT_COMMAND,
                    idempotency_key=key or f"ordinary:{uuid4()}",
                    expected_session_id=old_id, follow_up=follow_up,
                )
                metadata["new_session_intent"] = {
                    **asdict(intent), "author": author.to_dict(),
                }
                if chat_reset:
                    metadata["new_session_execution"] = "chat"
            # The resolver is the transaction's last action: its identity locks
            # remain held until engine.begin commits on exit.
            record, _ = self.deliveries.enqueue(
                sender_bot_id=sender_id, target_bot_id=bot_id, author=author,
                message=user_prompt, payload=payload, connection=conn,
                idempotency_key=key, user_message_id=message_id,
                assistant_message_id=getattr(request, "assistant_message_id", None),
                metadata=metadata,
                producer="ordinary",
                allow_media_only=payload_has_media(payload),
                # TASK-3295: the operator's own message queues under a gate
                # (held at the claim); Send anyway stamps it below.
                on_gate="hold" if sender is None else "deny",
            )
            reason = read_wait_reason(conn, bot_id) if record.status == "QUEUED" else None
            capable = busy = None
            if voice_input:
                from ..delivery.steer_session import run_still_starting, voice_steer_target_ready
                from ..delivery.turn_admission import classify_target

                state = classify_target(conn, bot_id, exclude_turn_id=record.turn_id)
                busy = not state.idle
                capable = bool(
                    reason and reason["kind"] == "turn_running"
                    and payload["prefer_steer"] and record.delivery_mode != "steer_rejected"
                    and ((voice_steer_target_ready(conn, state.executing, bot_id=bot_id,
                                                   user_id=user_id, session_id=payload.get("session_id"))
                          and steer_takes_attachments(payload, run_steer_caps(
                              backend=state.executing["agent_backend"],
                              caps=state.executing["agent_steer_caps"])))
                         # TASK-4807: words said as a turn starts join it once
                         # its run is ready. The claim decides, and the call
                         # follows either outcome (``observe_voice_step``).
                         or run_still_starting(state, user_id))
                )
                hold = bool(reason and reason["kind"] == "system_hold")
                if record.status == "QUEUED" and payload["prefer_steer"] and (
                        hold or (busy and not capable)):
                    # TASK-3212: this receipt promises the call its own turn's
                    # exact reply. Pin that under the same lock, so a target that
                    # becomes steer-ready before the claim cannot turn the row
                    # into a steer whose reply is another turn's whole answer.
                    conn.execute(text("""
                        UPDATE inter_bot_deliveries
                        SET payload_json = jsonb_set(payload_json, '{prefer_steer}', 'false')
                        WHERE id=:id AND status='QUEUED'
                    """), {"id": record.id})
            # TASK-1692: the user's own chat (never a bot-authored ordinary
            # start) passes an "in the room" freeze. Read under this lock.
            rooms = frozenset()
            if sender is None and record.status == "QUEUED":
                from ..delivery.turn_gates import room_gate_ids

                rooms = room_gate_ids(conn, bot_id)
            decision = OrdinaryTurnDecision(
                "queued", record.turn_id, record.user_message_id,
                record.assistant_message_id, record.id, record.status,
                bot_id=bot_id, user_id=user_id, wait_reason=reason,
                steer_capable=capable, busy=busy,
            )
        if force and decision.delivery_status == "QUEUED":
            self._send_through_room(decision, None)
        elif rooms:
            self._send_through_room(decision, rooms)
        return decision

    def _send_through_room(self, decision: OrdinaryTurnDecision, rooms: frozenset[int] | None) -> None:
        """Stamp the row past only the room gates; any other gate still holds it.

        ``rooms=None`` (TASK-2853 Send anyway) stamps every gate holding it now.

        After commit, so the caller's dispatcher wake sees the stamp. A row
        already claimed or one the gates no longer hold is left as it is.
        """
        from ..delivery.gate_steer_escalation import SendNowRefused, stamp_send_now

        try:
            stamp_send_now(self.turns.engine, decision.delivery_id, decision.user_id or "",
                           only_gate_ids=rooms)
        except SendNowRefused as refused:
            logger.info("room freeze pass not stamped for %s: %s", decision.delivery_id, refused)
