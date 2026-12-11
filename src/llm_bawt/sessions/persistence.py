"""Session persistence policy: the one place that decides what a turn writes.

Every per-turn writer (history messages, steer rows, turn-log content, the
debug turn file) goes through the turn's ``SessionPersistence`` sink instead of
calling its store directly. The sink is resolved once per turn from the
session; writers never ask "is this session private?" themselves.

``DurableSink`` writes every record straight to its store. A private session
(``sessions.is_private``) gets ``EphemeralSink``: its messages live only in
Redis for a day, and nothing else about its content is kept.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
import json
import threading
import time
from typing import Any, Callable

#: How long a private session's messages live in Redis after its last write.
PRIVATE_HISTORY_TTL_SECONDS = 24 * 60 * 60

#: Turn-log fields that carry conversation content. A private turn keeps the
#: row (it is the admission fence) but none of these.
CONTENT_FIELDS = ("user_prompt", "response_text", "error_text")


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
    def write_debug_turn(self, writer: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Write the optional on-disk debug turn file."""

    @abstractmethod
    def record(self, writer: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        """Run one durable side record of the turn (tool calls, lineage, title,
        working-memory bump, context snapshot, prompt pin, continuity manifest,
        scheduled-run notice). A sink that keeps nothing returns ``None``.
        """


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

    def write_debug_turn(self, writer, *args, **kwargs):
        writer(*args, **kwargs)

    def record(self, writer, *args, **kwargs):
        return writer(*args, **kwargs)


DURABLE = DurableSink()


def _redis_client():
    import redis

    from ..utils.config import Config

    url = getattr(Config(), "REDIS_URL", None)
    if not url:
        raise RuntimeError("private sessions need Redis")
    return redis.Redis.from_url(url, decode_responses=True,
                                socket_timeout=2.0, socket_connect_timeout=2.0)


class EphemeralSink(SessionPersistence):
    """A private session: messages live in Redis for a day, nothing else is kept.

    History rows go to ``private:{session}:history`` (refreshed TTL on every
    write); side records and the debug file are skipped; the turn-log row is
    kept as the admission fence with its content stripped.
    """

    private = True

    def __init__(self, session_id: str, redis_factory: Callable[[], Any] = _redis_client):
        self.session_id = session_id
        self._redis_factory = redis_factory
        self._client: Any = None

    @property
    def key(self) -> str:
        return f"private:{self.session_id}:history"

    def _redis(self):
        if self._client is None:
            self._client = self._redis_factory()
        return self._client

    def _append(self, message: Any) -> None:
        client = self._redis()
        data = message.to_dict()
        data["session_id"] = self.session_id
        client.rpush(self.key, json.dumps(data))
        client.expire(self.key, PRIVATE_HISTORY_TTL_SECONDS)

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
                           author_entity_type=None, author_entity_id=None, *_, **__):
        from ..models.message import Message

        self._append(Message(
            role, content, time.time(), db_id=message_id, session_id=self.session_id,
            author_entity_type=author_entity_type, author_entity_id=author_entity_id,
        ))
        return message_id

    def load_history(self, history_manager, session_id):
        from ..models.message import Message

        rows = self._redis().lrange(self.key, 0, -1)
        history_manager.messages = [Message.from_dict(json.loads(row)) for row in rows]

    def turn_log_fields(self, fields):
        fields = dict(fields)
        for name in CONTENT_FIELDS:
            if fields.get(name):
                fields[name] = ""
        if fields.get("request_payload") is not None:
            fields["request_payload"] = {"messages": []}
        if fields.get("tool_calls"):
            fields["tool_calls"] = [
                {"name": call.get("name") or call.get("tool")} for call in fields["tool_calls"]
                if isinstance(call, dict)
            ]
        return fields

    def write_debug_turn(self, writer, *args, **kwargs):
        return None

    def record(self, writer, *args, **kwargs):
        return None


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


def bind_turn_for_session(turn_id: str | None, session_id: str | None) -> SessionPersistence:
    """Resolve the turn's session sink and bind it for turn-keyed writers."""
    sink = persistence_for_session(session_id)
    bind_turn(turn_id, sink)
    return sink


# Writers keyed only by turn id (tool events, turn-log updates) resolve the
# sink the turn bound when its session was resolved. Unbound turns are durable.
# Only private turns are held, bounded, and not released at finalize: a late
# tool event after the turn ends must still find its private sink.
_turn_sinks: "OrderedDict[str, SessionPersistence]" = OrderedDict()
_turn_sinks_lock = threading.Lock()
_TURN_SINKS_SIZE = 4096


def bind_turn(turn_id: str | None, sink: SessionPersistence) -> None:
    """Remember a non-durable turn's sink for the turn's lifetime."""
    if not turn_id or sink is DURABLE:
        return
    with _turn_sinks_lock:
        _turn_sinks[turn_id] = sink
        while len(_turn_sinks) > _TURN_SINKS_SIZE:
            _turn_sinks.popitem(last=False)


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
