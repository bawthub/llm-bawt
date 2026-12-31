"""History projection from the immutable winning terminal snapshot only."""
from __future__ import annotations

import logging
import uuid

from sqlalchemy import select, update

from ..memory.dreams import without_told
from ..memory.message_store import TerminalMessageConflict
from ..message_authorship import reply_author
from ..sessions.turn_log_schema import TurnLog
from .turn_terminal_protocol import FollowerFenceLost, terminal_tools_message_id
from ..statuses import TURN_UNSUCCESSFUL

log = logging.getLogger(__name__)


def project_terminal_history(snapshot: dict, rows) -> None:
    """Write the assistant/tools pair atomically using the pinned session/IDs.

    ``rows`` is the owning bot's canonical MessageRowStore, not a history
    manager with mutable active-session state. The caller marks projection
    complete separately; a crash between those steps safely repeats this pair.
    """
    if snapshot.get("version") != 1:
        raise ValueError("unsupported terminal snapshot version")
    if snapshot.get("history_disposition") == "unbound":
        completion = snapshot["completion"]
        if (snapshot.get("history_session_id") is not None
                or completion.get("session_id") is not None
                or completion.get("status") not in TURN_UNSUCCESSFUL
                or snapshot.get("response_text") or snapshot.get("reasoning")
                or snapshot.get("tool_context") or snapshot.get("attachments")
                or snapshot.get("tts_tail")):
            raise ValueError("unbound history projection requires an empty pre-inference failure")
        # No session was bound and no inference ran. Never fabricate a session
        # or fall back to the latest one just to materialize an empty history row.
        return
    session = snapshot["history_session_id"]
    if not session:
        raise ValueError("bound terminal history requires a pinned session")
    timestamp = snapshot["history_timestamp"]
    completion = snapshot["completion"]
    with rows.engine.begin() as connection:
        # A wipe locks and deletes this row, so it runs entirely before this
        # save (nothing is written) or after it (the saved rows go too).
        if connection.execute(
            select(TurnLog.id).where(TurnLog.id == snapshot["turn_id"])
            .with_for_update(read=True, key_share=True)
        ).first() is None:
            raise FollowerFenceLost("the turn was wiped before its reply was saved")
        if snapshot.get("tool_context"):
            rows.insert_terminal(
                message_id=snapshot["tools_message_id"], role="system",
                content=f"[Tool Results]\n{without_told(snapshot['tool_context'])}",
                timestamp=timestamp - 0.000001, session_id=session, connection=connection,
            )
        if snapshot.get("response_text") or snapshot.get("reasoning"):
            rows.insert_terminal(
                message_id=snapshot["assistant_message_id"], role="assistant",
                content=snapshot["response_text"], timestamp=timestamp, session_id=session,
                attachments=snapshot.get("attachments"), reasoning=snapshot.get("reasoning"),
                author=reply_author(completion), connection=connection,
            )


def save_terminal_reply(snapshot: dict, rows) -> dict:
    """Project the reply; return the snapshot under the ids it is saved with.

    A taken id stays taken, so repeating that save could never succeed. If the
    row there is this very reply, changed since, it is already saved. If it is
    another message (a caller sent one reply id twice), this reply gets ids of
    its own. Its turn records them first: the frozen snapshot keeps the old
    ones, and both a retry and a wipe must follow the turn.
    """
    turn_id = snapshot["turn_id"]
    reply_id = str(uuid.uuid5(uuid.NAMESPACE_URL, f"reply-of:{turn_id}"))
    renamed = {**snapshot, "assistant_message_id": reply_id, "tools_message_id": terminal_tools_message_id(reply_id)}
    with rows.engine.connect() as connection:
        if connection.scalar(select(TurnLog.assistant_message_id).where(TurnLog.id == turn_id)) == reply_id:
            snapshot = renamed
    try:
        project_terminal_history(snapshot, rows)
        return snapshot
    except TerminalMessageConflict:
        ids = [snapshot["assistant_message_id"], snapshot["tools_message_id"]]
        table, timestamp = rows.table, snapshot["history_timestamp"]
        with rows.engine.connect() as connection:
            already_saved = connection.execute(select(table.c.id).where(
                table.c.id.in_(ids), table.c.session_id == snapshot["history_session_id"],
                table.c.timestamp.in_([timestamp, timestamp - 0.000001]),
            )).first() is not None
        if already_saved:
            log.warning("Reply of turn %s was already saved and has changed since; keeping it", turn_id)
            return snapshot
        if snapshot is renamed:
            raise
    log.error("Reply id %s of turn %s belongs to another message; saving it as %s", ids[0], turn_id, reply_id)
    with rows.engine.begin() as connection:
        connection.execute(update(TurnLog).where(TurnLog.id == turn_id).values(assistant_message_id=reply_id))
    project_terminal_history(renamed, rows)
    return renamed


def cut_reply_to_heard(snapshot: dict, rows) -> None:
    """Apply a voice interruption that arrived before the reply was saved.

    Runs right after the reply's row commits. An interruption is always held
    before it looks for the row, so either it finds the row or this finds it.
    The held cut is taken, applied and announced under the row's lock, as
    ``keep_full_reply`` does, so a cut can never land on top of its own undo.
    The turn log keeps the whole reply, which is what an undo restores.
    """
    from ..memory.heard_cut import apply_pending_cut, heard_segments
    from ..sessions.session_events import publish_reply_heard

    message_id, full = snapshot["assistant_message_id"], snapshot.get("response_text") or ""
    reply = (rows.table.c.id == message_id, rows.table.c.role == "assistant")
    with rows.engine.begin() as connection:
        stored = connection.execute(
            select(rows.table.c.content).where(*reply).with_for_update()).scalar_one_or_none()
        if stored is None:
            return
        heard = apply_pending_cut(message_id, full)
        if heard in (full, stored):
            return
        segments = heard_segments(heard, full)
        if not segments:
            log.warning("Heard cut skipped for %s: it is not a cut of the saved reply", message_id)
            return
        connection.execute(update(rows.table).where(*reply).values(content=heard))
        completion = snapshot["completion"]
        publish_reply_heard(completion["bot_id"], completion["user_id"], message_id, heard, segments)
