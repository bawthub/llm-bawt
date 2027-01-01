"""Session persistence policy: the one place that decides what a turn writes.

Every per-turn writer (history messages, steer rows, turn-log content, the
debug turn file) goes through the turn's ``SessionPersistence`` sink instead of
calling its store directly. The sink is resolved once per turn from the
session; writers never ask "is this session private?" themselves.

``DurableSink`` writes every record straight to its store. A private session
(``sessions.is_private``) gets ``EphemeralSink``: its messages and tool steps live only in
this process's memory until the session ends, sits idle for
``PRIVATE_IDLE_SECONDS`` or the app restarts, and nothing else about its content is kept.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from contextlib import closing
import copy
from dataclasses import dataclass, field
import threading
import time
from itertools import islice
from typing import Any, Callable

import logging

from ..redis_clients import app_redis

logger = logging.getLogger(__name__)

#: A private session's messages are dropped after this long without a turn,
#: even if nothing ended it explicitly.
PRIVATE_IDLE_SECONDS = 6 * 60 * 60

#: Turn-log fields that carry conversation content. A private turn keeps the
#: row (it is the admission fence) but none of these.
CONTENT_FIELDS = ("user_prompt", "response_text", "reasoning", "error_text")

#: What a private reply's saved completion keeps: enough to end the turn in
#: open chats, never what was said.
PRIVATE_COMPLETION_FIELDS = (
    "_type", "turn_id", "lane", "assistant_message_id", "bot_id", "user_id", "session_id", "private",
    "status", "end_reason", "token_usage", "balance_update", "model", "ts",
)
PRIVATE_REPLY_LOST = (
    "This private reply is gone: the conversation ended or the app restarted before it was delivered."
)


class SessionPersistence(ABC):
    """What one turn is allowed to persist, and where."""

    #: True when nothing from the session may outlive it.
    private: bool = False

    @abstractmethod
    def add_history_message(self, history_manager: Any, role: str, content: str, **kwargs: Any) -> Any:
        """Record one conversation message through the bot's history manager."""

    @abstractmethod
    def add_memory_message(self, memory_client: Any, *args: Any, **kwargs: Any) -> Any:
        """Record one conversation message through a memory client (steer path)."""

    @abstractmethod
    def load_history(self, history_manager: Any, session_id: str) -> None:
        """Load an explicitly selected session's history into the manager."""

    @abstractmethod
    def turn_log_fields(self, fields: dict[str, Any]) -> dict[str, Any]:
        """Return the turn-log fields to store for this turn.

        The turn-log row itself is the turn's admission fence, so it is always
        written; a sink may only reduce the content it carries.
        """

    @abstractmethod
    def reply_text(self, turn: Any) -> str | None:
        """A finished turn's reply; ``None`` when it was dropped with its session."""

    @abstractmethod
    def write_debug_turn(self, writer: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Write the optional on-disk debug turn file."""

    @abstractmethod
    def record(self, writer: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run one durable side record of the turn (lineage, title,
        working-memory bump, context snapshot, prompt pin, continuity manifest,
        scheduled-run notice). A sink that keeps nothing returns ``None``.
        """

    def tool_engine(self, turn_id: str, durable: Any) -> Any:
        """The database the turn's tool steps are in: ``durable``, unless the
        session is private. ``None`` once that has ended."""
        return durable

    def accepts(self, turn_id: str | None) -> bool:
        """Whether the turn may still be shown: not once its private session ended."""
        return True

    @abstractmethod
    def store_partial(self, turn_id: str, fields: dict[str, Any]) -> None:
        """Keep an open private turn's reply so far; an ordinary one's row holds it."""

    @abstractmethod
    def load_partial(self, turn_id: str, stored: dict[str, Any]) -> dict[str, Any]:
        """The reply so far, given what the row stored."""

    @abstractmethod
    def store_snapshot(self, snapshot: dict[str, Any]) -> dict[str, Any]:
        """Keep an ended turn's outcome; returns what its row may store."""

    @abstractmethod
    def load_snapshot(self, stored: dict[str, Any]) -> dict[str, Any]:
        """The ended turn's outcome, given what the row stored."""


class DurableSink(SessionPersistence):
    """Persist everything, exactly as before the sink existed."""

    private = False

    def add_history_message(self, history_manager, role, content, **kwargs):
        return history_manager.add_message(role, content, **kwargs)

    def add_memory_message(self, memory_client, *args, **kwargs):
        return memory_client.add_message(*args, **kwargs)

    def load_history(self, history_manager, session_id):
        history_manager.load_history(session_id=session_id)

    def turn_log_fields(self, fields):
        return fields

    def reply_text(self, turn):
        return turn.response_text or ""

    def write_debug_turn(self, writer, *args, **kwargs):
        writer(*args, **kwargs)

    def record(self, writer, *args, **kwargs):
        return writer(*args, **kwargs)

    def store_partial(self, turn_id, fields):
        return None

    def load_partial(self, turn_id, stored):
        return stored

    def store_snapshot(self, snapshot):
        return snapshot

    def load_snapshot(self, stored):
        return stored


DURABLE = DurableSink()


@dataclass
class _PrivateSession:
    touched: float
    owner: tuple[str, str] | None = None
    messages: list[Any] = field(default_factory=list)
    #: turn id -> what that turn said (see ``EphemeralSink``). Only turns that
    #: started in this entry are here.
    turns: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: The turns' tool steps (``private_tools``), from the first one on.
    tools: Any = None


class PrivateHistoryStore:
    """Private sessions' messages, replies and tool steps, in this app process's memory only.

    Keyed by session. A session's content is dropped when it ends: the user
    moves the same bot to another session, deletes it, it sits idle past
    ``PRIVATE_IDLE_SECONDS``, or the app restarts. Nothing touches disk.

    Only a turn starting (``claim``) opens an entry. Every other write needs
    the entry it belongs to, so one that arrives after the session ended is
    dropped instead of bringing the conversation back.
    """

    def __init__(self, idle_seconds: float = PRIVATE_IDLE_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._idle = idle_seconds
        self._clock = clock
        self._lock = threading.Lock()
        self._sessions: dict[str, _PrivateSession] = {}

    def _sweep(self, now: float) -> None:
        for sid in [sid for sid, entry in self._sessions.items() if now - entry.touched > self._idle]:
            del self._sessions[sid]

    def _live(self, session_id: str, turn_id: str | None = None) -> _PrivateSession | None:
        """The session's entry, kept alive by this write; ``None`` when it has
        ended, or when ``turn_id`` started before it. Caller holds the lock."""
        now = self._clock()
        self._sweep(now)
        entry = self._sessions.get(session_id)
        if entry is None or (turn_id is not None and turn_id not in entry.turns):
            return None
        entry.touched = now
        return entry

    def append(self, session_id: str, message: Any, turn_id: str | None = None) -> None:
        """Add one message; a repeated write of the same id changes nothing."""
        with self._lock:
            entry = self._live(session_id, turn_id)
            if entry is not None and (
                message.db_id is None or all(message.db_id != kept.db_id for kept in entry.messages)
            ):
                entry.messages.append(message)

    def place(self, session_id: str, message_id: str, tells: str | None, source: str | None,
              offset: int | None) -> int | None:
        """Hold where the chat shows a call's line; returns the offset kept.
        A repeat doesn't move it."""
        with self._lock:
            entry = self._sessions.get(session_id)
            for message in entry.messages if entry else ():
                if message.db_id == message_id:
                    kept = message.placed[2]
                    message.placed = (tells, source, offset if kept is None else kept)
                    return message.placed[2]
            return offset

    def messages(self, session_id: str) -> list[Any]:
        with self._lock:
            self._sweep(self._clock())
            entry = self._sessions.get(session_id)
            return list(entry.messages) if entry else []

    def owned_messages(self, session_id: str, bot_id: str, user_id: str) -> list[Any] | None:
        """The open conversation, for the user who is having it: what their
        window shows after a reload (TASK-4084). ``None`` for anyone else, or
        once it has ended. Reading does not keep it alive."""
        with self._lock:
            self._sweep(self._clock())
            entry = self._sessions.get(session_id)
            return list(entry.messages) if entry and entry.owner == (bot_id, user_id) else None

    def keep_turn(self, session_id: str, turn_id: str, **content: Any) -> None:
        """Hold what a turn has said so far, or its final reply."""
        with self._lock:
            entry = self._live(session_id, turn_id)
            if entry is not None:
                entry.turns[turn_id].update(content)

    def turn(self, session_id: str, turn_id: str) -> dict[str, Any]:
        with self._lock:
            self._sweep(self._clock())
            entry = self._sessions.get(session_id)
            return dict(entry.turns.get(turn_id, {})) if entry else {}

    def tool_engine(self, session_id: str, turn_id: str) -> Any:
        """The in-memory database of the session's tool steps; ``None`` once it
        has ended. Asking does not keep it alive."""
        from .private_tools import new_tool_engine

        with self._lock:
            self._sweep(self._clock())
            entry = self._sessions.get(session_id)
            if entry is None or turn_id not in entry.turns:
                return None
            if entry.tools is None:
                entry.tools = new_tool_engine()
            return entry.tools

    def enter(self, session_id: str | None, bot_id: str | None, user_id: str | None) -> bool:
        """A turn for (bot, user) runs in ``session_id``: end that owner's
        other private sessions (the user has left them). True if any ended."""
        if not bot_id:
            return False
        owner = (bot_id, user_id or "")
        with self._lock:
            now = self._clock()
            self._sweep(now)
            left = [sid for sid, entry in self._sessions.items() if entry.owner == owner and sid != session_id]
            for sid in left:
                del self._sessions[sid]
            return bool(left)

    def claim(self, session_id: str, bot_id: str | None, user_id: str | None,
              turn_id: str | None = None) -> None:
        """A turn starts in ``session_id``: open its entry if it has none."""
        with self._lock:
            now = self._clock()
            self._sweep(now)
            entry = self._sessions.setdefault(session_id, _PrivateSession(now))
            entry.touched = now
            entry.owner = (bot_id, user_id or "") if bot_id else None
            if turn_id:
                entry.turns.setdefault(turn_id, {})

    def end(self, session_id: str | None) -> None:
        if session_id:
            with self._lock:
                self._sessions.pop(session_id, None)

    def holds(self, session_id: str, turn_id: str | None = None) -> bool:
        """Whether the session, and this turn of it, is still open. Asking
        does not keep it alive."""
        with self._lock:
            self._sweep(self._clock())
            entry = self._sessions.get(session_id)
            return entry is not None and (turn_id is None or turn_id in entry.turns)

    def __contains__(self, session_id: str) -> bool:
        with self._lock:
            return session_id in self._sessions


PRIVATE_HISTORY = PrivateHistoryStore()


def end_private_session(session_id: str | None, bot_id: str | None = None,
                        publish: Callable[..., None] | None = None) -> None:
    """Drop a private session's messages for good, delete what its turns left
    in Redis, and tell the agent bridges to delete its harness home now (no
    content in the command). Blocking; keep it off the event loop."""
    from .private_prompts import PRIVATE_PROMPTS
    from .private_streams import sweep_quietly

    PRIVATE_HISTORY.end(session_id)
    PRIVATE_PROMPTS.end(session_id)
    if session_id and bot_id:
        try:
            from agent_bridge.houses import commands_stream
            from ..bots import get_bot

            # A bot in a house is served from that house's stream, or from the
            # main one when the house is down, so both are told.
            house = getattr(get_bot(bot_id), "house", None) or ""
            for stream in dict.fromkeys((commands_stream(""), commands_stream(house))):
                (publish or _publish_command)({"action": "private.end", "bot": bot_id,
                                               "private_session": session_id}, stream)
        except Exception:  # noqa: BLE001 - the bridge's idle sweep still ends it
            logger.warning("private.end for %s not published", session_id, exc_info=True)
        sweep_quietly()


def _publish_command(fields: dict, stream: str) -> None:
    client = app_redis()
    if client is not None:
        with closing(client):
            client.xadd(stream, fields, maxlen=1000, approximate=True)


class EphemeralSink(SessionPersistence):
    """A private session: messages and tool steps live only in app memory, nothing else is kept.

    Both go to ``PRIVATE_HISTORY`` until the session ends; side
    records and the debug file are skipped; the turn-log row is kept as the
    admission fence with its content stripped.
    """

    private = True

    def __init__(self, session_id: str, store: PrivateHistoryStore | None = None):
        self.session_id = session_id
        self._store = store if store is not None else PRIVATE_HISTORY

    def _append(self, message: Any, turn_id: str | None = None) -> None:
        message.session_id = self.session_id
        self._store.append(self.session_id, message, turn_id)

    def add_history_message(self, history_manager, role, content, message_id=None,
                            attachments=None, reasoning=None, session_id=None, author=None, **_):
        import uuid

        from ..models.message import Message

        message = Message(
            role, content, time.time(), db_id=(str(message_id).strip() if message_id else None) or str(uuid.uuid4()),
            session_id=self.session_id,
            author_entity_type=getattr(author, "entity_type", None),
            author_entity_id=getattr(author, "entity_id", None),
        )
        self._append(message)
        history_manager.messages.append(message)
        return message.db_id

    def add_memory_message(self, memory_client, role, content, session_id=None, _timestamp=None,
                           message_id=None, attachments=None, reasoning=None,
                           author_entity_type=None, author_entity_id=None, *_, turn_id=None,
                           system_author=None, **__):
        from ..models.message import Message

        if system_author is not None:
            author_entity_type, author_entity_id = system_author.entity_type, system_author.entity_id

        self._append(Message(
            role, content, time.time(), db_id=message_id, session_id=self.session_id,
            author_entity_type=author_entity_type, author_entity_id=author_entity_id,
        ), turn_id)
        return message_id

    def load_history(self, history_manager, session_id):
        history_manager.messages = self._store.messages(self.session_id)

    def turn_log_fields(self, fields):
        fields = dict(fields)
        for name in CONTENT_FIELDS:
            if fields.get(name):
                fields[name] = ""
        if fields.get("request_payload") is not None:
            # The id keeps the turn recognizable as private after a restart.
            fields["request_payload"] = {"messages": [], "session_id": self.session_id}
        if fields.get("tool_calls"):
            fields["tool_calls"] = [
                {"name": call.get("name") or call.get("tool")} for call in fields["tool_calls"]
                if isinstance(call, dict)
            ]
        return fields

    def session_holding(self, *message_ids: str) -> str | None:
        """This conversation's id while it still holds all these messages."""
        held = {message.db_id for message in self._store.messages(self.session_id)}
        return self.session_id if held.issuperset(message_ids) else None

    def reply_text(self, turn):
        held = {message.db_id: message.content for message in self._store.messages(self.session_id)}
        if turn.assistant_message_id in held:
            return held[turn.assistant_message_id]
        # The prompt is still held, so the turn itself ended without any text.
        return "" if turn.trigger_message_id in held else None

    def write_debug_turn(self, writer, *args, **kwargs):
        return None

    def record(self, writer, *args, **kwargs):
        return None

    def tool_engine(self, turn_id, durable):
        return self._store.tool_engine(self.session_id, turn_id)

    def store_partial(self, turn_id, fields):
        self._store.keep_turn(self.session_id, turn_id, **fields)

    def accepts(self, turn_id):
        return self._store.holds(self.session_id, turn_id)

    def load_partial(self, turn_id, stored):
        kept = self._store.turn(self.session_id, turn_id)
        return {name: kept.get(name, value) for name, value in stored.items()}

    def store_snapshot(self, snapshot):
        """The saved copy is what open chats get if the session ends or the
        app stops before the reply reaches them: the turn ended, its reply is gone."""
        self._store.keep_turn(self.session_id, snapshot["turn_id"], snapshot=copy.deepcopy(snapshot))
        completion = {name: snapshot["completion"].get(name) for name in PRIVATE_COMPLETION_FIELDS}
        if completion["status"] == "completed":
            completion.update(status="error", end_reason="error")
        completion.update(
            response_text="",
            error_text=None if completion["status"] == "cancelled" else PRIVATE_REPLY_LOST,
        )
        return {**snapshot, "response_text": "", "reasoning": None, "attachments": None,
                "tool_context": "", "tts_tail": None, "completion": completion}

    def load_snapshot(self, stored):
        kept = self._store.turn(self.session_id, stored["turn_id"]).get("snapshot")
        return copy.deepcopy(kept) if kept is not None else stored

    def add_terminal_reply(self, snapshot) -> None:
        """Add an ended turn's reply to the session it ran in, if that has not
        ended since. Safe to repeat."""
        # Imported here: the ops service loads this module and not the dream code.
        from ..memory.dreams import without_told
        from ..memory.heard_cut import PENDING_CUTS
        from ..message_authorship import reply_author

        # A cut keeps the whole reply in the turn log so it can be undone; a
        # private turn logs no text, so its reply is never cut.
        PENDING_CUTS.take(snapshot["assistant_message_id"])
        if snapshot.get("tool_context"):
            self.add_memory_message(
                None, "system", f"[Tool Results]\n{without_told(snapshot['tool_context'])}",
                message_id=snapshot["tools_message_id"], turn_id=snapshot["turn_id"],
            )
        if snapshot.get("response_text"):
            author = reply_author(snapshot["completion"])
            self.add_memory_message(
                None, "assistant", snapshot["response_text"], message_id=snapshot["assistant_message_id"],
                author_entity_type=author.entity_type, author_entity_id=author.entity_id,
                turn_id=snapshot["turn_id"],
            )


# A session's privacy is fixed when it is created, so a looked-up answer
# never goes stale; unknown sessions are not cached.
_private_cache: "OrderedDict[str, bool]" = OrderedDict()
_private_cache_lock = threading.Lock()
_CACHE_SIZE = 4096


def _lookup_private(session_id: str) -> bool | None:
    from sqlalchemy import text

    from ..utils.config import Config
    from ..utils.db import get_shared_engine

    engine = get_shared_engine(Config())
    if engine is None:
        return False
    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT is_private FROM sessions WHERE id=:sid"), {"sid": session_id},
        ).first()
    return None if row is None else bool(row[0])


def is_private_session(session_id: str | None, lookup: Callable[[str], bool | None] | None = None) -> bool:
    """Whether a session is private. Lookup failures raise: guessing either way
    would leak a private message or drop an ordinary one."""
    session_id = (session_id or "").strip()
    if not session_id:
        return False
    with _private_cache_lock:
        if session_id in _private_cache:
            return _private_cache[session_id]
    found = (lookup or _lookup_private)(session_id)
    if found is None:
        return False
    with _private_cache_lock:
        _private_cache[session_id] = found
        while len(_private_cache) > _CACHE_SIZE:
            _private_cache.popitem(last=False)
    return found


def persistence_for_session(session_id: str | None = None) -> SessionPersistence:
    """Resolve the sink for a session: ephemeral when private, else durable."""
    if session_id and is_private_session(session_id):
        return EphemeralSink(session_id)
    return DURABLE


def bind_turn_for_session(turn_id: str | None, session_id: str | None,
                          bot_id: str | None = None, user_id: str | None = None) -> SessionPersistence:
    """Resolve the turn's session sink and bind it for turn-keyed writers.

    A turn in any session ends the same bot/user's other private sessions:
    the user has left them."""
    from .private_streams import note_turn, sweep_quietly

    if PRIVATE_HISTORY.enter(session_id, bot_id, user_id):
        sweep_quietly()
    sink = persistence_for_session(session_id)
    if sink.private and session_id:
        PRIVATE_HISTORY.claim(session_id, bot_id, user_id, turn_id)
        note_turn(turn_id, session_id, bot_id, user_id)
    bind_turn(turn_id, sink)
    return sink


# Writers keyed only by turn id (tool events, turn-log updates) resolve the
# sink the turn bound when its session was resolved. Unbound turns are durable.
# Only private turns are held, and not released at finalize: a late tool event
# after the turn ends must still find its private sink. Past the limit the
# oldest turns of ended chats go; one of an open chat never does, or its next
# step would be written as an ordinary turn's.
_turn_sinks: "OrderedDict[str, SessionPersistence]" = OrderedDict()
_turn_sinks_lock = threading.Lock()
_TURN_SINKS_SIZE = 4096


def bind_turn(turn_id: str | None, sink: SessionPersistence) -> None:
    """Remember a non-durable turn's sink for the turn's lifetime."""
    if not turn_id or sink is DURABLE:
        return
    with _turn_sinks_lock:
        _turn_sinks[turn_id] = sink
        over = len(_turn_sinks) - _TURN_SINKS_SIZE
        if over > 0:
            ended = (tid for tid, kept in _turn_sinks.items() if not kept.accepts(tid))
            for tid in list(islice(ended, over)):
                del _turn_sinks[tid]


def release_turn(turn_id: str | None) -> None:
    if turn_id:
        with _turn_sinks_lock:
            _turn_sinks.pop(turn_id, None)


def persistence_for_turn(turn_id: str | None) -> SessionPersistence:
    """The sink a turn bound, else durable."""
    if not turn_id:
        return DURABLE
    with _turn_sinks_lock:
        return _turn_sinks.get(turn_id, DURABLE)


def private_turn_fields(turn_id: str | None) -> dict[str, Any]:
    """What marks a private turn's events and rows (nothing for any other), so a
    window shows them only in that conversation (TASK-4075)."""
    sink = persistence_for_turn(turn_id)
    return {"private": True, "session_id": sink.session_id} if sink.private else {}
