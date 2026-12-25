"""TASK-3207: the conversation changed-file list, published as rows.

Open chats used to re-read ``GET /v1/turn-changed-files/uncommitted`` on every
bot's turn end, every new turn with files and every window focus. Now the
backend publishes ``changed_files_changed`` with the same body that read
returns, and clients write it into their cache:

* after every committed ``turn_complete`` (any bot): the turn's own
  conversation, then every *watched* conversation, because any turn may have
  committed, merged or deleted a worktree that clears another conversation's
  pending files (commit/cleared evidence is read-time, TASK-885/3159);
* after a commit acknowledgement or an ignore/restore decision.

A conversation is watched when a client read it, an event last showed it with
pending files, or it is an active session with recent changed-file rows. Only
aggregates that changed since the last publication go out. Events carry file
paths, so they go only to the owner's row stream (``user_rows:{user}``), which
only that user's proxy-bound windows read (TASK-3183).

``at`` is this process's clock (ms) before the read; the GET returns the same
clock as ``as_of``, so clients keep whichever is newer.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time
from collections import OrderedDict
from typing import Any

log = logging.getLogger(__name__)

EVENT_TYPE = "changed_files_changed"
#: Larger bodies are cut into ordered chunk frames of at most this many
#: characters of the event's JSON; clients assemble them. Nothing triggers a read.
MAX_EVENT_BYTES = 512 * 1024
CHUNK_CHARS = 256 * 1024
#: Bounds the per-turn sweep (each conversation costs one commit-evidence read).
#: Candidates rotate, so every watched conversation is checked within a few sweeps.
MAX_SWEEP_CONVERSATIONS = 20
MAX_ACTIVE_CANDIDATES = 100
RECENT_ACTIVITY_DAYS = 14
MAX_WATCHED = 200

Key = tuple[str, str, str]  # (bot_id, user_id, session_id)


def now_ms() -> int:
    return int(time.time() * 1000)


def fingerprint(summary: dict[str, Any]) -> str:
    # Owner fields are stamped onto the summary only when sent; ignore them.
    rows = {key: value for key, value in summary.items() if key not in {"bot_id", "user_id"}}
    return hashlib.sha256(
        json.dumps(rows, sort_keys=True, default=str).encode()
    ).hexdigest()


def build_event(
    *, bot_id: str, user_id: str, session_id: str, active: bool, at: int,
    summary: dict[str, Any], other_summary: dict[str, Any],
) -> dict[str, Any]:
    """The event body.

    The actionable files always travel. When the browsable ``history_files``
    make it too large, history is cut to its newest entries and marked
    ``history_truncated``; the client keeps the older history it already holds.
    The actionable files are never cut; ``event_frames`` chunks a body that
    is still too large.
    """
    for scope in (summary, other_summary):
        scope.update(bot_id=bot_id, user_id=user_id)
    event = {
        "_type": EVENT_TYPE, "bot_id": bot_id, "user_id": user_id,
        "session_id": session_id, "active": active, "at": at,
        "anchor_turn_id": summary.get("turn_id") or None,
        "summary": summary, "other_summary": other_summary,
    }

    def size() -> int:
        return len(json.dumps(event, default=str))

    if size() <= MAX_EVENT_BYTES:
        return event
    history = {name: list(scope.get("history_files") or [])
               for name, scope in (("summary", summary), ("other_summary", other_summary))}
    keep = max(len(h) for h in history.values())
    while keep > 0:
        keep //= 2
        for name, files in history.items():
            event[name] = {**event[name], "history_files": files[-keep:] if keep else [],
                           "history_truncated": True}
        if size() <= MAX_EVENT_BYTES:
            return event
    return event


def event_frames(event: dict[str, Any]) -> list[dict[str, Any]]:
    """One frame, or ordered chunks of the event's JSON (codex r2).

    Chunks share an id and carry ``index``/``count``; one row stream keeps
    their order. A window assembles them and applies the whole event, so even
    hundreds of pending files reach every window over the stream, never by a
    read. A window that misses a chunk (disconnect) re-reads on app:resync.
    """
    body = json.dumps(event, default=str)
    if len(body) <= MAX_EVENT_BYTES:
        return [event]
    parts = [body[i:i + CHUNK_CHARS] for i in range(0, len(body), CHUNK_CHARS)]
    chunk_id = hashlib.sha256(f"{event['session_id']}:{event['at']}:{body[:64]}".encode()).hexdigest()[:16]
    return [{
        "_type": EVENT_TYPE, "bot_id": event["bot_id"], "user_id": event["user_id"],
        "session_id": event["session_id"], "at": event["at"],
        "chunk": {"id": chunk_id, "index": index, "count": len(parts)}, "data": part,
    } for index, part in enumerate(parts)]


class ChangedFilesPublisher:
    """Coalesced, change-only publication of conversation aggregates."""

    def __init__(self, service: Any):
        self.service = service
        # Last *broadcast* fingerprint per conversation. Reads never write it:
        # one tab's read must not suppress the event another tab still needs.
        self._broadcast: dict[Key, str] = {}
        # Conversations some window may show with pending files. A read or a
        # broadcast with pending files adds one; only a broadcast with none
        # (which every window receives) removes it.
        self._watched: OrderedDict[Key, None] = OrderedDict()
        self._cursor = 0
        self._priority: set[Key] = set()
        # Explicit writes publish even when a reader already saw the rows:
        # the writer's own tab re-reads, but its other tabs need the event.
        self._forced: set[Key] = set()
        self._sweep = False
        self._task: asyncio.Task | None = None

    # -- bookkeeping ---------------------------------------------------------

    def watch(self, key: Key, summary: dict[str, Any]) -> None:
        """A window read this conversation: check it on later sweeps."""
        if summary.get("total_files"):
            self._watched[key] = None
            self._watched.move_to_end(key)
            while len(self._watched) > MAX_WATCHED:
                self._watched.popitem(last=False)

    def _broadcasted(self, key: Key, summary: dict[str, Any]) -> None:
        self._broadcast[key] = fingerprint(summary)
        if summary.get("total_files"):
            self.watch(key, summary)
        else:
            self._watched.pop(key, None)
        while len(self._broadcast) > MAX_WATCHED * 2:
            self._broadcast.pop(next(iter(self._broadcast)))

    def _changed(self, key: Key, summary: dict[str, Any]) -> bool:
        return self._broadcast.get(key) != fingerprint(summary)

    # -- scheduling ----------------------------------------------------------

    def schedule(self, key: Key | None = None, *, sweep: bool = False, force: bool = False) -> None:
        """Queue one conversation and/or a watched sweep. Never raises."""
        if key is not None and all(key):
            self._priority.add(key)
            if force:
                self._forced.add(key)
        self._sweep = self._sweep or sweep
        if self._task is None or self._task.done():
            try:
                self._task = asyncio.get_running_loop().create_task(self._drain())
            except RuntimeError:
                log.debug("changed-files publish skipped: no running loop")

    async def _drain(self) -> None:
        while self._priority or self._sweep:
            priority, self._priority = list(self._priority), set()
            forced, self._forced = self._forced, set()
            sweep, self._sweep = self._sweep, False
            done: set[Key] = set()
            for key in priority:
                await self._publish(key, force=key in forced)
                done.add(key)
            if sweep:
                try:
                    candidates = await asyncio.to_thread(self._watched_candidates)
                except Exception:  # noqa: BLE001 - clients reconcile on resync
                    log.warning("changed-files sweep candidates unavailable", exc_info=True)
                    candidates = []
                for key in candidates:
                    if key not in done:
                        await self._publish(key, force=False)

    def _watched_candidates(self) -> list[Key]:
        """The next rotating window of watched and active conversations."""
        keys: list[Key] = list(self._watched)
        engine = getattr(getattr(self.service, "_turn_log_store", None), "engine", None)
        if engine is not None:
            from sqlalchemy import text as sa_text

            from ..utils.bot_partition import storage_id_sql

            with engine.connect() as conn:
                rows = conn.execute(sa_text(
                    "SELECT changed.bot_id, changed.user_id, message.session_id, "
                    "       MAX(changed.created_at) AS latest "
                    "FROM turn_changed_files AS changed "
                    f"JOIN messages AS message ON message.bot_id = {storage_id_sql('changed.bot_id')} "
                    " AND message.id = changed.trigger_message_id "
                    "JOIN sessions ON sessions.id = message.session_id "
                    " AND sessions.status = 'active' "
                    "WHERE changed.created_at > NOW() - make_interval(days => :days) "
                    "  AND changed.bot_id IS NOT NULL AND changed.user_id IS NOT NULL "
                    "GROUP BY changed.bot_id, changed.user_id, message.session_id "
                    "ORDER BY latest DESC LIMIT :limit"
                ), {"days": RECENT_ACTIVITY_DAYS, "limit": MAX_ACTIVE_CANDIDATES}).all()
            keys.extend((row[0], row[1], row[2]) for row in rows)
        return self._rotate(list(dict.fromkeys(keys)))

    def _rotate(self, keys: list[Key]) -> list[Key]:
        if len(keys) <= MAX_SWEEP_CONVERSATIONS:
            return keys
        start = self._cursor % len(keys)
        self._cursor = start + MAX_SWEEP_CONVERSATIONS
        return (keys[start:] + keys[:start])[:MAX_SWEEP_CONVERSATIONS]

    # -- publication ---------------------------------------------------------

    def _read(self, key: Key) -> tuple[bool, dict[str, Any], dict[str, Any]] | None:
        bot_id, user_id, session_id = key
        store = self.service._turn_log_store
        resolved, summary, other = store.uncommitted_changed_files_summaries(
            session_id=session_id, anchor_turn_id=None, bot_id=bot_id, user_id=user_id,
        )
        if not resolved:
            return None
        from sqlalchemy import text as sa_text

        with store.engine.connect() as conn:
            status = conn.execute(
                sa_text("SELECT status FROM sessions WHERE id = :id"), {"id": session_id},
            ).scalar_one_or_none()
        return status == "active", summary, other

    async def _publish(self, key: Key, *, force: bool) -> bool:
        bot_id, user_id, session_id = key
        subscriber = getattr(self.service, "_redis_subscriber", None)
        if subscriber is None or user_id.startswith("_"):
            return False
        at = now_ms()
        try:
            read = await asyncio.to_thread(self._read, key)
        except Exception:  # noqa: BLE001 - stays watched; the next sweep retries
            log.warning("changed-files read for %s failed", key, exc_info=True)
            return False
        if read is None:
            return False
        active, summary, other = read
        if not force and not self._changed(key, summary):
            return False
        event = build_event(bot_id=bot_id, user_id=user_id, session_id=session_id,
                            active=active, at=at, summary=summary, other_summary=other)
        sent = True
        for frame in event_frames(event):
            if await subscriber.publish_user_rows_event(user_id, frame) is None:
                sent = False
                break
        if sent:
            self._broadcasted(key, summary)
        return sent


def publisher_of(service: Any) -> ChangedFilesPublisher | None:
    if service is None:
        return None
    publisher = getattr(service, "_changed_files_publisher", None)
    if publisher is None:
        publisher = ChangedFilesPublisher(service)
        try:
            service._changed_files_publisher = publisher
        except Exception:  # noqa: BLE001
            return None
    return publisher


def _current_service() -> Any:
    try:
        from .dependencies import get_service
        return get_service()
    except Exception:  # noqa: BLE001 - not the app process (worker, tests)
        return None


def after_turn(completion: dict[str, Any]) -> None:
    """Called after a turn_complete is published. Never raises or blocks."""
    try:
        publisher = publisher_of(_current_service())
        if publisher is None:
            return
        key = (completion.get("bot_id"), completion.get("user_id"), completion.get("session_id"))
        publisher.schedule(key if all(key) else None, sweep=True)
    except Exception:  # noqa: BLE001
        log.debug("changed-files after-turn hook failed", exc_info=True)


def after_write(bot_id: str, user_id: str, session_id: str | None) -> None:
    """A commit acknowledgement or decision changed one conversation."""
    try:
        publisher = publisher_of(_current_service())
        if publisher is not None and session_id:
            publisher.schedule((bot_id, user_id, session_id), force=True)
    except Exception:  # noqa: BLE001
        log.debug("changed-files after-write hook failed", exc_info=True)


def remember_read(bot_id: str, user_id: str, session_id: str | None, summary: dict[str, Any]) -> None:
    """A client read this conversation: watch it, and skip republishing the same rows."""
    try:
        publisher = publisher_of(_current_service())
        if publisher is not None and session_id:
            publisher.watch((bot_id, user_id, session_id), summary)
    except Exception:  # noqa: BLE001
        log.debug("changed-files read bookkeeping failed", exc_info=True)
