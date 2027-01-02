"""Waiting messages that go into the turn already running.

The user's Send now puts one there (TASK-4824). And once any message goes into
a running turn, everything else waiting for the bot goes with it (TASK-5186),
whoever sent it and whatever card it is about. A live call decides when bots'
messages may go in by themselves, not which of them stay behind once one does.

A marked row keeps its own claim, steer RPC and settlement: the next claims take
the marked rows one after another (``preclaim.load_sent_into_turn``) and the
bridge hands what the model hasn't read yet over as one message. The mark names
the run, so once that ends the row is an ordinary queued one again.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Mapping
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text as sa_text

from ..bot_identities import SYSTEM_BOT_ID
from .auto import AUTO_KEY, requested_auto

log = logging.getLogger(__name__)

SENT_INTO_TURN_KEY = "sent_into_turn"  # payload: the running turn this row goes into


def _json(value: Any) -> dict[str, Any]:
    return value if isinstance(value, dict) else json.loads(value or "{}")


def refusal(conn, row: Mapping[str, Any], bot: str, *, user: str, own: bool, turn_id: str | None = None) -> str | None:
    """Why the running turn can't take this row, or None when it can.

    Exactly what the claim could not steer: a reset, a pinned steer retry, a
    scheduled prompt, media the run can't take, a private message. ``turn_id``
    also requires that this is the turn running.
    """
    from agent_bridge.maintenance import is_new_command

    from ..sessions.private_prompts import PROMPT_KEY
    from ..steer_capabilities import IMAGES, NEXT, run_steer_caps
    from .images import payload_steer_attachment_ids
    from .steer_session import voice_steer_target_ready
    from .turn_admission import classify_target

    payload, metadata = _json(row["payload_json"]), _json(row.get("metadata_json"))
    state = classify_target(conn, bot, exclude_turn_id=row["turn_id"])
    active = state.executing
    refused_by = row.get("target_turn_id") if row.get("delivery_mode") == "steer_rejected" else None
    if (metadata.get("new_session_intent") or metadata.get("prompt_schedule")
            or (row.get("session_policy") or "continue") != "continue"
            or row.get("delivery_mode") not in (None, "turn", "steer_rejected")
            or row.get("transport_accepted_at") is not None
            or (active is not None and refused_by == active["id"])
            or PROMPT_KEY in payload or is_new_command(row.get("message") or "")):
        return "steer_not_possible"
    ids = payload_steer_attachment_ids(payload)
    if ids is None or (ids and not own):  # a bot delivery's steer carries no media
        return "steer_images_unsupported"
    if active is None or (turn_id is not None and active["id"] != turn_id):
        return "not_held"  # no run to join; it starts on its own
    # The running run's own pinned caps decide now, so what the claim would
    # leave waiting is refused here instead of acknowledged (TASK-3718 review).
    caps = run_steer_caps(backend=active.get("agent_backend"), caps=active.get("agent_steer_caps"))
    if NEXT not in caps:
        return "steer_unsupported_transport"
    if ids and IMAGES not in caps:
        return "steer_images_unsupported"
    if any(str(open_turn.get("user_id") or "") != user for open_turn in state.rows) or (
            own and not voice_steer_target_ready(conn, active, bot_id=bot, user_id=user,
                                                 session_id=payload.get("session_id"))):
        return "steer_not_possible"
    return None


def mark(conn, row: Mapping[str, Any], turn_id: str, *, own: bool) -> None:
    """Send a row :func:`refusal` allows into ``turn_id`` at its next step.

    The user's own typed words go like a queued typed send, anyone else's like
    an explicit steer.
    """
    typed = own and not _json(row["payload_json"]).get("voice_input")
    values = {"prefer_steer": True, SENT_INTO_TURN_KEY: turn_id, **({"user_text_steer": True} if typed else {})}
    conn.execute(sa_text("""
        UPDATE inter_bot_deliveries SET
            payload_json = (payload_json - 'after_turn' - CAST(:auto AS text)) || CAST(:mark AS jsonb),
            available_at=LEAST(available_at, now()), next_retry_at=NULL, updated_at=now()
        WHERE id=:id
    """), {"id": row["id"], "auto": AUTO_KEY, "mark": json.dumps(values)})


def asked_to_wait(row: Mapping[str, Any]) -> bool:
    """Whether it is meant for after the running turn.

    That is a bot's ``when_idle`` send, the user's "Send after this turn", and
    work that only a later turn can do: in the house the bot just moved to, or
    on its second model. An ``auto`` row held for another card, a card handed
    over, a notice of BawtHub's own and mail from another install only wait by
    default.
    """
    from ..service.quota_fallback import MESSAGE_KIND as QUOTA_FALLBACK
    from .house_continuation import MESSAGE_KIND as HOUSE_MOVE

    payload, meta = _json(row["payload_json"]), _json(row.get("metadata_json"))
    if row.get("message_kind") in (HOUSE_MOVE, QUOTA_FALLBACK):
        return True
    if payload.get("after_turn") or payload.get("reply_mode") == "waited":
        return True
    sender = row.get("sender_bot_id") or ""
    return (row.get("author_entity_type") == "bot" and sender != SYSTEM_BOT_ID and "@" not in sender
            and not meta.get("card_event")
            and payload.get("prefer_steer", True) is False and not requested_auto(payload))


def take_along(conn, bot: str, *, turn_id: str, user_id: str, config, lead: Mapping[str, Any] | None = None) -> bool:
    """Send everything else waiting for ``bot`` into ``turn_id`` too.

    Caller holds the target lock and is putting ``lead`` in (None: the user's
    message from the composer, already there). True when the user's own words
    are among the rest and ``lead`` isn't theirs, so they must go before it.

    What stays queued: a message asked to wait for the turn to end, one for
    another conversation, one that needs a turn or a model of its own, one a
    Stop or another hold keeps back, one waiting out a failed attempt, and
    anything the run can't take.
    """
    from ..service.approval_fanout import claim_fence
    from . import batch, user_batch
    from .session_choice import routes_to_card
    from .steer_session import owned_turn_destination

    destination = owned_turn_destination(conn, turn_id=turn_id, bot_id=bot, user_id=user_id)
    if destination is None:
        return False
    session, active = destination[1], user_batch.active_session(conn, bot, user_id)
    now = datetime.now(timezone.utc)

    def goes(row: Mapping[str, Any], own: bool) -> bool:
        payload, meta = _json(row["payload_json"]), _json(row.get("metadata_json"))
        if payload.get(SENT_INTO_TURN_KEY) == turn_id or row["available_at"] > now or asked_to_wait(row):
            return False
        if (payload.get("session_id") or active) != session or meta.get("message_route"):
            return False
        if own:
            if not user_batch.shares_turn(conn, row):
                return False
        elif (row.get("author_entity_type") == "user"
              or routes_to_card(row.get("task_id"), row.get("message_kind"), meta)
              or not (payload.get("prefer_steer", True)
                      or batch.plain(dict(row), user_id=user_id, config=config, connection=conn))
              or not _for_user(conn, payload, user_id, config) or claim_fence(conn, row) is not None):
            return False
        return (not user_batch.held_back(conn, row, own=own)
                and refusal(conn, row, bot, user=user_id, own=own, turn_id=turn_id) is None)

    def is_own(row: Mapping[str, Any]) -> bool:
        return user_batch.is_user_chat(row) and (row["author_entity_id"] or "").lower() == user_id.lower()

    users_wait, taken = False, []
    for row in user_batch.waiting(conn, bot, lead["id"] if lead else ""):
        own = is_own(row)
        if goes(row, own):
            mark(conn, row, turn_id, own=own)
            taken.append(row["id"])
            users_wait = users_wait or own
    if taken:
        log.info("waiting messages go into the running turn together: bot=%s turn=%s with=%s deliveries=%s",
                 bot, turn_id, lead["id"] if lead else "composer", taken)
    if not users_wait or lead is None or is_own(lead):
        return False
    if _json(lead["payload_json"]).get(SENT_INTO_TURN_KEY) != turn_id:
        if not goes(lead, False):
            return False
        mark(conn, lead, turn_id, own=False)
    return True


def _for_user(conn, payload: Mapping[str, Any], user_id: str, config) -> bool:
    from .user import resolve_delivery_user

    try:
        return resolve_delivery_user(config, payload.get("user"), connection=conn) == user_id
    except ValueError:
        return False


def follow_composer(service, *, bot_id: str, user_id: str, turn_id: str) -> None:
    """The user's typed message just went into ``turn_id``: everything waiting follows it.

    It is already delivered, so a failure here only leaves the rest waiting.
    """
    from ..utils.bot_lock import lock_target
    from ..utils.db import is_postgresql

    engine = getattr(service._turn_log_store, "engine", None)
    if not is_postgresql(engine):
        return
    try:
        with engine.begin() as conn:
            lock_target(conn, bot_id)
            take_along(conn, bot_id, turn_id=turn_id, user_id=user_id, config=service.config)
        service.dispatcher.wake(bot_id)
    except Exception:
        log.exception("waiting messages could not follow the user's into turn %s", turn_id)


def goes_into_open_turn(conn, row: Mapping[str, Any]) -> bool:
    """Whether the row was sent into a turn that is still running."""
    turn_id = _json(row["payload_json"]).get(SENT_INTO_TURN_KEY)
    return bool(turn_id) and conn.execute(sa_text(
        "SELECT 1 FROM turn_logs WHERE id=:id AND ended_at IS NULL"), {"id": turn_id}).first() is not None
