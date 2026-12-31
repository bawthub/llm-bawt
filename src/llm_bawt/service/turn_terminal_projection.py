"""Retry-safe delivery of a committed terminal, never provider execution."""
from __future__ import annotations

import asyncio
import logging

from agent_bridge.terminal_publish import (
    TerminalPublishResult, TerminalPublishStatus, publish_terminal, terminal_publication_key,
)

from .turn_terminal_history import cut_reply_to_heard, project_terminal_history, save_terminal_reply
from .turn_terminal_protocol import TurnTerminalProtocol

log = logging.getLogger(__name__)


def terminal_message_rows(engine, bot_id: str):
    """Open existing canonical storage without a memory/session initializer."""
    from ..memory.message_store import MESSAGES_PARENT, MessageRowStore
    from ..memory.postgresql import get_message_table_pg, partition_name

    # Table metadata only: no schema provisioning, active-session resolution,
    # history cache mutation, extraction, compaction or model configuration.
    return MessageRowStore(
        engine, get_message_table_pg(bot_id), partition_name(MESSAGES_PARENT, bot_id),
    )


async def project_committed_terminal(
    protocol: TurnTerminalProtocol, turn_id: str, redis, *, rows_for_bot=None,
) -> TerminalPublishResult | None:
    """Claim, project immutable history, publish atomically, then record ACK.

    Any failure leaves durable retry work behind. History inserts tolerate a
    crash before their DB receipt; Lua tolerates a crash before its DB receipt.
    A lost lease never gains authority merely because publication succeeded.
    No live UI deltas, approvals, usage ingestion or inference are replayed.
    """
    lease = await asyncio.to_thread(protocol.claim, turn_id, projection=True)
    if lease is None:
        return None
    projection = await asyncio.to_thread(protocol.load_projection, lease)
    snapshot = projection.snapshot
    if not projection.history_projected:
        from ..sessions.persistence import persistence_for_session

        sink = await asyncio.to_thread(persistence_for_session, snapshot["history_session_id"])
        if sink.private:
            sink.add_terminal_reply(snapshot)
        elif snapshot.get("history_disposition") == "unbound":
            # Validation of the explicit empty no-history disposition still
            # runs, but even a row-store initializer is unnecessary.
            await asyncio.to_thread(project_terminal_history, snapshot, None)
        else:
            rows = await asyncio.to_thread(
                rows_for_bot if rows_for_bot is not None else
                lambda bot: terminal_message_rows(protocol.engine, bot),
                snapshot["completion"]["bot_id"],
            )
            if rows.engine is not protocol.engine:
                raise ValueError("terminal history and protocol must share the canonical engine")
            saved = await asyncio.to_thread(save_terminal_reply, snapshot, rows)
            try:
                await asyncio.to_thread(cut_reply_to_heard, saved, rows)
            except Exception:
                # The whole reply is saved; a lost cut must not block its delivery.
                log.warning("Heard cut failed for turn %s", turn_id, exc_info=True)
        await asyncio.to_thread(protocol.mark_history_projected, lease)
    completion = snapshot["completion"]
    if not protocol.publishes:
        # No Redis in this install: the saved reply is the whole ending.
        result = TerminalPublishResult(TerminalPublishStatus.EXPIRED, None)
    elif redis is None:
        # Redis was down when the app started. The reply is saved, so the next
        # turn remembers it; recovery publishes the completion.
        raise RuntimeError("terminal publication requires the service Redis publisher")
    else:
        from ..sessions.persistence import persistence_for_session, persistence_for_turn
        from ..sessions.private_streams import writing_turn

        session_id = snapshot.get("history_session_id")
        sink = (await asyncio.to_thread(persistence_for_session, session_id) if session_id
                else persistence_for_turn(turn_id))

        async def publish():
            return await publish_terminal(
                redis, bot_id=completion["bot_id"], user_id=completion["user_id"], turn_id=turn_id,
                publication_deadline_epoch=projection.publication_deadline_epoch,
                completion=completion, tts_tail=snapshot.get("tts_tail"),
            )

        async with writing_turn(sink, turn_id) as allowed:
            if allowed:
                result = await publish()
        if not sink.accepts(turn_id):
            # The conversation ended, before the reply was sent or while it was
            # (now or in an attempt that stopped here), so a sweep takes the
            # reply off the stream. Read it again: what is left only ends the
            # turn and says the reply is gone. Open chats still need that, so an
            # earlier receipt must not hold it back; they ignore a repeat.
            snapshot = (await asyncio.to_thread(protocol.load_projection, lease)).snapshot
            completion = snapshot["completion"]
            await redis.delete(terminal_publication_key(
                completion["bot_id"], completion["user_id"], turn_id))
            result = await publish()
    await asyncio.to_thread(protocol.record_publication, lease, result=result)
    # TASK-3207: open chats get the changed-file list as rows, not a refetch.
    from .changed_files.events import after_turn
    after_turn(completion)
    return result
