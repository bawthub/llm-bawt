"""What a private session leaves in Redis, and removing it when the session ends.

TASK-4038. A private turn is streamed like any other: ``events:{bot}:{user}``
carries its prompt, tools and reply to open windows, and ``agent:run:{id}``
carries the bridge's run back to the app. Both outlive the turn.

``REGISTRY`` lists every private turn and run that has written there. It lives
in Redis, so it lasts exactly as long as the entries it describes and survives
an app restart. ``sweep`` compares it with ``PRIVATE_HISTORY``: whatever the
app no longer holds has ended, however it ended (deleted, left, idle, app
restarted), and its entries are deleted. The app runs it at start, every
minute, and at once when a session ends.

An ended turn stays listed for ``KEEP_S``, and each sweep reads only what was
added since the last one, so anything written after the end goes too.
"""

from __future__ import annotations

import asyncio
import json
import logging
import threading
import time
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any, AsyncIterator, Callable

from ..redis_clients import app_redis

if TYPE_CHECKING:
    from .persistence import SessionPersistence

logger = logging.getLogger(__name__)

#: Hash: ``turn:{turn_id}`` or ``run:{request_id}`` -> JSON with ids only.
REGISTRY = "agent:private_turns"
KEEP_S = 24 * 60 * 60
SWEEP_SECONDS = 60
_PAGE = 500

_sweep_lock = threading.Lock()
_unsaved_lock = threading.Lock()
#: Entries Redis has not accepted yet; the next note or sweep saves them.
_unsaved: dict[str, str] = {}


def note_turn(turn_id: str | None, session_id: str, bot_id: str | None, user_id: str | None) -> None:
    """List a private turn before it publishes anything."""
    if turn_id and bot_id:
        _note(f"turn:{turn_id}", {"session": session_id, "turn": turn_id, "bot": bot_id, "user": user_id or ""})


def note_run(request_id: str, session_id: str, turn_id: str | None, *, resumed: bool = False) -> None:
    """List a private turn's bridge run before it is sent. A run that can't be
    listed must not start; a resumed one was listed when it did."""
    listed = _note(f"run:{request_id}", {"session": session_id, "turn": turn_id})
    if not listed and not resumed:
        raise NotListed(f"run {request_id}")


class NotListed(RuntimeError):
    """Redis has not accepted the private turn's entry in ``REGISTRY``, so text
    written now could outlive the only record that it must be deleted."""


def _note(name: str, row: dict[str, Any]) -> bool:
    with _unsaved_lock:
        _unsaved[name] = json.dumps(row)
    return _listed(name)


def _listed(name: str) -> bool:
    """Whether Redis has the entry, saving it now if it doesn't."""
    if name not in _unsaved:
        return True
    try:
        client = app_redis()
        if client is not None:
            with client:
                _save_unsaved(client)
        return True  # without Redis there is nothing to write to either
    except Exception:  # noqa: BLE001 - kept for the next try
        logger.warning("private stream entry %s not listed yet", name, exc_info=True)
        return False


@asynccontextmanager
async def writing_turn(sink: SessionPersistence, turn_id: str) -> AsyncIterator[bool]:
    """Hold this around every write of a turn's text to its event stream.

    Yields whether the text may be written: not once its private session ended.
    Raises ``NotListed`` rather than let a private turn write unlisted. A
    session that ends during the write is swept again after it, because the
    sweep that ended it may have run before the text arrived.
    """
    if not sink.private:
        yield True
        return
    name = f"turn:{turn_id}"
    if sink.accepts(turn_id) and name in _unsaved and not await asyncio.to_thread(_listed, name):
        raise NotListed(name)
    if not sink.accepts(turn_id):
        yield False
        return
    try:
        yield True
    finally:
        if not sink.accepts(turn_id):
            await asyncio.to_thread(sweep_quietly)


def _save_unsaved(client: Any) -> None:
    with _unsaved_lock:
        if _unsaved:
            client.hset(REGISTRY, mapping=dict(_unsaved))
            _unsaved.clear()


def sweep(client: Any = None, *, holds: Callable[[str, str | None], bool] | None = None,
          clock: Callable[[], float] = time.time) -> int:
    """Delete the stream entries of every private turn that has ended.

    Returns how many were deleted. Raises on a Redis failure; the registry then
    still lists the turn, so the next sweep tries again.
    """
    from agent_bridge.publisher import RUN_STREAM_PREFIX, UNIFIED_EVENTS_PREFIX

    if holds is None:
        from .persistence import PRIVATE_HISTORY

        holds = PRIVATE_HISTORY.holds
    owned = client is None
    client = client if client is not None else app_redis()
    if client is None:
        return 0
    try:
        with _sweep_lock:
            _save_unsaved(client)
            streams: dict[str, dict[str, dict]] = {}
            for name, raw in client.hgetall(REGISTRY).items():
                row = json.loads(raw)
                if holds(row["session"], row["turn"]):
                    continue
                kind, _, ident = name.partition(":")
                stream = (f"{UNIFIED_EVENTS_PREFIX}{row['bot']}:{row['user']}" if kind == "turn"
                          else f"{RUN_STREAM_PREFIX}{ident}")
                streams.setdefault(stream, {})[name] = row
            deleted = sum(_sweep_stream(client, stream, rows, clock()) for stream, rows in streams.items())
            if deleted:
                logger.info("Removed %d stream entries of ended private sessions", deleted)
            return deleted
    finally:
        if owned:
            client.close()


def _sweep_stream(client: Any, stream: str, rows: dict[str, dict], now: float) -> int:
    turns = {row["turn"] for name, row in rows.items() if name.startswith("turn:")}
    after = min((row.get("after", "0-0") for row in rows.values()), key=_id_key)
    deleted = 0
    while page := client.xrange(stream, min=f"({after}", count=_PAGE):
        found = [entry_id for entry_id, fields in page if _has_content(fields, turns or None)]
        if found:
            deleted += int(client.xdel(stream, *found))
        after = page[-1][0]
    for name, row in rows.items():
        row.update(after=after, ended=row.get("ended", now))
    over = [name for name, row in rows.items() if now - row["ended"] > KEEP_S]
    client.hset(REGISTRY, mapping={name: json.dumps(row) for name, row in rows.items()})
    if over:
        client.hdel(REGISTRY, *over)
    return deleted


def _id_key(entry_id: str) -> tuple[int, int]:
    ms, _, seq = entry_id.partition("-")
    return int(ms), int(seq or 0)


def _has_content(fields: dict, turns: set[str] | None) -> bool:
    """Whether an entry says anything about an ended turn. ``turns`` is None
    for a run stream, where every entry belongs to the one run."""
    from agent_bridge.subscriber import run_entry_has_content

    if turns is None:
        return run_entry_has_content(fields)
    try:
        event = json.loads(fields.get("payload") or "{}")
    except ValueError:
        return False
    if not isinstance(event, dict):
        return False
    named = {value for key, value in event.items() if key.endswith("turn_id") and isinstance(value, str)}
    return bool(named & turns) and not _is_bare_completion(event)


def _is_bare_completion(event: dict) -> bool:
    """The ``turn_complete`` an ended session's turn gets: it ends the turn in
    open windows and says nothing, so it stays."""
    from .persistence import PRIVATE_COMPLETION_FIELDS, PRIVATE_REPLY_LOST

    return (
        event.get("_type") == "turn_complete"
        and not event.get("response_text")
        and event.get("error_text") in (None, "", PRIVATE_REPLY_LOST)
        and event.keys() <= {*PRIVATE_COMPLETION_FIELDS, "response_text", "error_text"}
    )


def sweep_all() -> None:
    """Remove what ended private sessions left in Redis, in the database and in
    the media store. One failing does not keep the others from running."""
    from . import private_media, private_records

    try:
        sweep()
    finally:
        try:
            private_records.sweep()
        finally:
            private_media.sweep()


def sweep_quietly() -> None:
    try:
        sweep_all()
    except Exception:  # noqa: BLE001 - the next sweep tries again
        logger.warning("private session sweep failed; it will be tried again", exc_info=True)


async def run_private_stream_sweep() -> None:
    """At app start (every private session ended with the last process), then
    every minute, which is also what ends an idle session on time."""
    from ..utils.background_loops import this_loop

    health = this_loop()
    while True:
        try:
            await asyncio.to_thread(sweep_all)
            health.succeeded()
        except Exception as exc:  # noqa: BLE001 - the next sweep tries again
            health.failed(exc)
        await asyncio.sleep(SWEEP_SECONDS)
