"""Persist an already accepted input without sending another bridge command.

The destination is validated before acceptance and passed unchanged. This
writer never resolves a fresh active session or steers the SDK.
"""
from __future__ import annotations

import asyncio
import logging
import time
from dataclasses import dataclass
from typing import Any

from ..message_authorship import AuthorReference, normalize_author

log = logging.getLogger(__name__)

BATCH_SAVE_ATTEMPTS = 2
BATCH_SAVE_RETRY_SECONDS = 0.5


@dataclass(frozen=True)
class SteerDestination:
    bot_id: str
    user_id: str
    turn_id: str
    source_message_id: str
    session_id: str


def persist_input_history(
    service, *, destination: SteerDestination, message_id: str, message: str,
    author: AuthorReference, persist_anchor, content_offset: int | None,
    attachment_refs: list[dict] | None,
) -> bool:
    """Blocking message + anchor mutation."""
    memory_client = service.get_memory_client(destination.bot_id, destination.user_id)
    if memory_client is None:
        raise RuntimeError("Memory client unavailable")
    from ..sessions.persistence import persistence_for_session

    sink = persistence_for_session(destination.session_id)
    sink.add_memory_message(
        memory_client, "user", message, destination.session_id, None, message_id,
        attachment_refs, None, author.entity_type, author.entity_id,
    )
    if sink.private:
        return True  # no durable row for the anchor to point at
    # The source identifies an accepted steer even if its text position is unknown.
    if not persist_anchor(
        service, bot_id=destination.bot_id, message_id=message_id,
        source_message_id=destination.source_message_id, content_offset=content_offset,
    ):
        raise RuntimeError("Persisted steer message was not found for source update")
    return True


async def add_to_waiting_input(
    service, *, destination: SteerDestination, message_id: str, joined_to: str | None, message: str,
    attachment_refs: list[dict] | None, subscriber,
) -> bool:
    """Save an accepted message as part of the waiting one it joined (TASK-4901).

    Without ``joined_to`` it is a repeat, whose row may hold more than its own
    text by now. False when the caller must save this message by itself.
    """
    from .steer_timeline import SteerTimeline

    def save() -> bool:
        client = service.get_memory_client(destination.bot_id, destination.user_id)
        if client is None:
            return False
        backend = client.get_short_term_manager()._backend
        if joined_to:
            return backend.add_to_message(joined_to, message_id, message, attachment_refs)
        return backend.has_joined_messages(message_id)

    try:
        if not await asyncio.to_thread(save):
            return False
    except Exception:
        log.exception("Could not add message %s to waiting %s in turn %s", message_id, joined_to, destination.turn_id)
        return False
    await SteerTimeline(
        service, bot_id=destination.bot_id, user_id=destination.user_id,
        turn_id=destination.turn_id, message_id=joined_to or message_id,
    ).publish(subscriber, joined_id=message_id if joined_to else None)
    return True


async def persist_accepted_input(
    service, *,
    destination: SteerDestination,
    message_id: str,
    message: str,
    author: AuthorReference,
    subscriber,
    persist_anchor,
    content_offset: int | None = None,
    attachment_refs: list[dict] | None = None,
) -> bool:
    """Save/repair history for the fixed message ID, then publish best effort.

    The caller owns acceptance and claim-token validation. Returning True says
    only that history and any required anchor were saved, never that this
    function obtained SDK acceptance or acknowledged a durable delivery.
    """
    persisted = False
    target = destination
    try:
        from .steer_timeline import SteerTimeline

        timeline = SteerTimeline(
            service, bot_id=target.bot_id, user_id=target.user_id,
            turn_id=target.turn_id, message_id=message_id,
        )
        offset = await timeline.content_offset(subscriber, content_offset)
        persisted = await asyncio.to_thread(
            persist_input_history,
            service, destination=target, message_id=message_id, message=message,
            author=author, persist_anchor=persist_anchor, content_offset=offset,
            attachment_refs=attachment_refs,
        )
        if persisted:
            await timeline.publish(subscriber)
    except Exception:
        log.exception(
            "chat.steer accepted but persistence failed: turn=%s message=%s",
            target.turn_id, message_id,
        )
    return persisted


def save_batch_others(ctx: Any) -> list[dict[str, Any]]:
    """Save the bots' messages that share the turn of the user's own (TASK-5186).

    In the chat each is its sender's own message, like one that joined the turn
    at its start. Returns the saved ones, for the prompt. One that isn't in the
    chat goes back to waiting before the bot is told of it, so it is neither
    missing nor told twice. Blocking; called from the turn's worker thread.
    """
    from ..delivery.batch import release

    rows = getattr(ctx.request, "_internal_batch_others", None) or []
    saved = []
    for row in rows:
        if _save_batch_other(ctx, row):
            saved.append(row)
            continue
        log.warning("Message %s could not be saved for turn %s; it waits again", row["id"], ctx.turn_log_id)
        dispatcher = ctx.svc.dispatcher
        waiting = release(dispatcher.store.engine, ctx.request._internal_batch_carrier_id, row["id"])
        asyncio.run_coroutine_threadsafe(dispatcher._emit_one(waiting), ctx.loop)  # its bubble waits again
    if saved:
        # Nothing waits for this: a slow publish says nothing about what is saved.
        asyncio.run_coroutine_threadsafe(_publish_batch_others(ctx, saved), ctx.loop)
    return saved


def _save_batch_other(ctx: Any, row: dict[str, Any]) -> bool:
    """Whether the message is in the chat, as the database has it.

    Written on this thread, so no write is still running when it answers; the
    database's own timeouts bound it. A write that raised may have been
    committed, so the row decides. Raises when that can't be read either: the
    message is then neither told to the bot nor handed back.
    """
    from ..delivery.batch import last_text
    from .steer_turn import _persist_interrupt_anchor

    timeline = _batch_timeline(ctx, row)
    destination = SteerDestination(
        bot_id=ctx.bot_id, user_id=ctx.user_id, turn_id=ctx.turn_log_id,
        source_message_id=ctx.trigger_message_id, session_id=ctx.terminal_history_session_id)
    for attempt in range(BATCH_SAVE_ATTEMPTS):
        if attempt:
            time.sleep(BATCH_SAVE_RETRY_SECONDS)
        try:
            return persist_input_history(
                ctx.svc, destination=destination, message_id=row["user_message_id"],
                message=last_text(row["payload_json"]) or "",
                author=normalize_author(row["author_entity_type"], row["author_entity_id"]),
                persist_anchor=_persist_interrupt_anchor,
                content_offset=timeline.saved_offset() or 0, attachment_refs=None)
        except Exception:
            log.exception("Could not save message %s of turn %s", row["id"], ctx.turn_log_id)
    # Saved without its place in the turn, it is still in the chat.
    return timeline.is_saved()


def _batch_timeline(ctx: Any, row: dict[str, Any]) -> Any:
    from .steer_timeline import SteerTimeline

    return SteerTimeline(ctx.svc, bot_id=ctx.bot_id, user_id=ctx.user_id,
                         turn_id=ctx.turn_log_id, message_id=row["user_message_id"])


async def _publish_batch_others(ctx: Any, rows: list[dict[str, Any]]) -> None:
    for row in rows:
        await _batch_timeline(ctx, row).publish(ctx.svc._redis_subscriber)
