"""Read-only durable steer destination, never a bridge/active-session pointer."""
from __future__ import annotations

from fastapi import HTTPException
from sqlalchemy import bindparam, text

from ..utils.bot_partition import sanitize_table_name
from ..statuses import TURN_RUNNING


_OWNED = text("""
    SELECT t.id, t.bot_id, t.user_id, t.trigger_message_id, s.id AS session_id,
           m.bot_id AS storage_bot
    FROM turn_logs t
    JOIN messages m ON m.bot_id IN :storage_bots AND m.id=t.trigger_message_id
    JOIN sessions s ON s.id=m.session_id AND s.bot_id=t.bot_id AND s.user_id=t.user_id
    WHERE t.id IN :ids AND s.status <> 'deleted'
""").bindparams(bindparam("ids", expanding=True), bindparam("storage_bots", expanding=True))


def owned_turn_sessions(engine, turns) -> dict[str, str]:
    """Bounded batch enrichment; missing/foreign bindings stay unknown, not idle.

    Compare the queried binding with the caller's turn snapshot as well, so a
    changed trigger/owner cannot supply a session for a stale target snapshot.
    """
    expected = {turn.id: (turn.bot_id, turn.user_id, getattr(turn, "trigger_message_id", None))
                for turn in turns}
    if engine is None or not expected:
        return {}
    storage_bots = sorted({sanitize_table_name(bot_id) for bot_id, _, _ in expected.values()})
    with engine.connect() as conn:
        return {row["id"]: str(row["session_id"])
                for row in conn.execute(_OWNED, {"ids": list(expected), "storage_bots": storage_bots}).mappings()
                if expected[row["id"]] == (row["bot_id"], row["user_id"], row["trigger_message_id"])
                and row["storage_bot"] == sanitize_table_name(row["bot_id"])}


def owned_turn_destination(conn, *, turn_id: str, bot_id: str, user_id: str) -> tuple[str, str] | None:
    """The owned trigger/session pair, read inside the caller's admission transaction."""
    params = {"ids": [turn_id], "storage_bots": [sanitize_table_name(bot_id)]}
    for row in conn.execute(_OWNED, params).mappings():
        if row["bot_id"] == bot_id and row["user_id"] == user_id:
            return str(row["trigger_message_id"]), str(row["session_id"])
    return None


def voice_steer_target_ready(conn, active, *, bot_id: str, user_id: str, session_id: str | None) -> bool:
    """Conservative voice admission readout and claim fence, under the target lock.

    Only a ready run's pinned NEXT capability counts, never the current bot
    configuration or a provisional reservation. A selected conversation cannot
    become a steer into a different (or unknown) durable conversation.
    """
    from ..steer_capabilities import NEXT, run_steer_caps

    if (active is None or active.get("status") not in TURN_RUNNING
            or active.get("user_id") != user_id
            or not active.get("agent_session_key") or not active.get("agent_request_id")
            or not active.get("agent_backend")
            or NEXT not in run_steer_caps(backend=active["agent_backend"], caps=active.get("agent_steer_caps"))):
        return False
    return any(owned["bot_id"] == bot_id and owned["user_id"] == user_id
               and owned["storage_bot"] == sanitize_table_name(bot_id)
               and (session_id is None or session_id.strip() == str(owned["session_id"]))
               for owned in conn.execute(_OWNED, {
                   "ids": [active["id"]], "storage_bots": [sanitize_table_name(bot_id)]}).mappings())


def run_still_starting(target, user_id: str | None) -> bool:
    """Whether the bot's one open turn is this user's and has no run bound yet.

    Such a turn may take a steer a moment later, so a message that wants to
    steer waits for the bind (which wakes the dispatcher) instead of being
    written off to a turn of its own (TASK-4807).
    """
    from .turn_admission import RESERVED

    if len(target.rows) != 1:
        return False
    row = target.rows[0]
    return (row["user_id"] == user_id and not row["agent_request_id"]
            and (row["status"] == RESERVED or row["status"] in TURN_RUNNING))


def _waits_out_reset(request, turn) -> bool:
    """A send while the conversation is being refreshed takes ordinary admission.

    A turn stores its own message only after any rotation, so until then it has
    no conversation to match (TASK-3940). That is a ``/new``, or a turn whose
    run is not bound yet: the run is bound after its message is stored, so
    nothing has started, including while the turn refreshes itself (auto_new).
    The queued message joins that run once it is ready in the same conversation,
    or waits for it to end; the claim decides. Exact-turn recovery still fails.
    """
    from agent_bridge.maintenance import is_new_command

    return bool(getattr(request, "allow_queue", True)) and (
        not getattr(turn, "agent_request_id", None) or is_new_command(getattr(turn, "user_prompt", None)))


def require_steer_session(
    service, request, turn, *, expected_session: str | None = None, composer: bool = False,
) -> str:
    """Fail before side effects if the exact target has no owned durable session.

    ``composer`` marks the user's own send: during a refresh it gets the definite
    ``no_active_run``, which every client answers with ordinary admission.
    """
    try:
        found = owned_turn_sessions(getattr(service._turn_log_store, "engine", None), [turn]).get(turn.id)
    except Exception as exc:
        raise HTTPException(503, "Steer session lookup unavailable; message was not accepted") from exc
    if not found:
        if composer and _waits_out_reset(request, turn):
            raise HTTPException(409, "no_active_run")
        raise HTTPException(409, "session_unavailable")
    selected = getattr(request, "session_id", None)
    if ((selected is not None and selected.strip() != found)
            or (expected_session is not None and expected_session != found)):
        raise HTTPException(409, "session_mismatch")
    return found


def revalidate_steer_target(service, request, original, session_id, *, allow_ended=False):
    """Re-read after async preparation; never replace a changed target with a new run."""
    current = service._turn_log_store.get_turn(original.id)
    if current is None:
        raise HTTPException(409, "active_run_mismatch")
    binding = ("bot_id", "user_id", "trigger_message_id", "agent_session_key", "agent_request_id", "agent_backend")
    if any(getattr(current, key, None) != getattr(original, key, None) for key in binding):
        raise HTTPException(409, "active_run_mismatch")
    if not allow_ended and (current.ended_at is not None or current.status not in TURN_RUNNING):
        raise HTTPException(409, "Turn is no longer active")
    require_steer_session(service, request, current, expected_session=session_id)
    return current
