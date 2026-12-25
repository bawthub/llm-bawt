"""Queued prompts of private sessions, held in this app process's memory only.

TASK-3968. Every agent message waits in ``inter_bot_deliveries`` before it
runs. A private session's row keeps its place in the queue, but its text is a
placeholder: the words stay here until the dispatcher sends them. A restart, a
long wait or deleting the session loses them, and the message then fails
visibly instead of running without its text.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import threading
import time
from collections import OrderedDict
from typing import Any, Callable

from ..service.private_attachments import InlineAttachmentLost
from .persistence import PRIVATE_IDLE_SECONDS

#: The payload field naming a held prompt.
PROMPT_KEY = "private_prompt_key"
PLACEHOLDER = "[Private message, not saved]"
#: Payload fields that carry conversation content.
_CONTENT_FIELDS = ("messages", "client_system_context")
#: What a stored message keeps: its role and the ids admission reads.
_MESSAGE_FIELDS = ("role", "attachment_ids")
_MAX_PROMPTS = 512

LOST_MESSAGE = (
    "This private message was held in memory only and was lost before the reply "
    "started, after a restart or a long wait. Send it again."
)

UNPROTECTED_MESSAGE = (
    "This private message was queued before an update and was not sent, so that "
    "its text isn't saved again. Send it again."
)

UNPROTECTED_STEER_MESSAGE = (
    "This private message was sent into a running reply before an update, and it "
    "isn't known whether the bot got it. Check the reply before you send it again."
)


class PrivatePromptLost(InlineAttachmentLost):
    """The held text of a private message is gone."""


class PrivatePromptStore:
    def __init__(self, ttl: float = PRIVATE_IDLE_SECONDS, clock: Callable[[], float] = time.monotonic):
        self._ttl, self._clock = ttl, clock
        self._lock = threading.Lock()
        self._secret = secrets.token_bytes(32)
        # key -> (session_id, held at, content fields)
        self._held: OrderedDict[str, tuple[str, float, dict[str, Any]]] = OrderedDict()

    def hide(self, payload: dict[str, Any], *, identity: tuple[str | None, ...]) -> dict[str, Any]:
        """The payload to store, with a placeholder for its content.

        Nothing is kept here until :meth:`hold`. The key signs the message's
        ``identity``, its session and its content with a secret that lives as
        long as this process, so the row can tell a resend of the same request
        from any other without storing the words. After a restart no resend
        matches, and it is refused.
        """
        signed = json.dumps([identity, payload.get("session_id"), _content(payload)],
                            sort_keys=True, default=str)
        stored = {name: value for name, value in payload.items() if name not in _CONTENT_FIELDS}
        stored["messages"] = [
            {**{name: message[name] for name in _MESSAGE_FIELDS if name in message}, "content": PLACEHOLDER}
            for message in payload.get("messages") or []
        ]
        # A private turn has no saved message a steer could be checked against,
        # so its messages always wait for their own turn.
        stored["prefer_steer"] = False
        stored.pop("user_text_steer", None)
        stored[PROMPT_KEY] = hmac.new(self._secret, signed.encode(), hashlib.sha256).hexdigest()
        return stored

    def hold(self, stored: dict[str, Any], payload: dict[str, Any]) -> None:
        """Keep an admitted message's content for its dispatch."""
        with self._lock:
            self._sweep()
            while len(self._held) >= _MAX_PROMPTS:
                self._held.popitem(last=False)
            self._held[stored[PROMPT_KEY]] = (stored["session_id"], self._clock(), _content(payload))

    def restore(self, payload: dict[str, Any]) -> dict[str, Any]:
        """The payload to execute. Raises :class:`PrivatePromptLost`."""
        key = payload.get(PROMPT_KEY)
        if key is None:
            return payload
        with self._lock:
            self._sweep()
            held = self._held.get(key)
        if held is None or held[0] != payload.get("session_id"):
            raise PrivatePromptLost(LOST_MESSAGE)
        content = dict(held[2])
        content["messages"] = [
            {**original, "content": _reveal(stored.get("content"), original.get("content"))}
            for stored, original in zip(payload.get("messages") or [], content.get("messages") or [])
        ]
        return {**{name: value for name, value in payload.items() if name != PROMPT_KEY}, **content}

    def text(self, payload: Any) -> str | None:
        """A held message's words, for the user's own view of the queue."""
        if not isinstance(payload, dict) or PROMPT_KEY not in payload:
            return None
        try:
            content = self.restore(payload)["messages"][-1].get("content")
        except (PrivatePromptLost, IndexError):
            return None
        if isinstance(content, list):
            content = "\n".join(part.get("text") or "" for part in content
                                if isinstance(part, dict) and part.get("type") == "text")
        return content if isinstance(content, str) else None

    def waiting(self, session_id: str) -> bool:
        """Whether a message of this session is still held for its dispatch."""
        with self._lock:
            self._sweep()
            return any(held[0] == session_id for held in self._held.values())

    def end(self, session_id: str | None) -> None:
        with self._lock:
            for key in [k for k, held in self._held.items() if held[0] == session_id]:
                del self._held[key]

    def _sweep(self) -> None:
        now = self._clock()
        for key in [k for k, held in self._held.items() if now - held[1] > self._ttl]:
            del self._held[key]


def _content(payload: dict[str, Any]) -> dict[str, Any]:
    return {name: payload[name] for name in _CONTENT_FIELDS if name in payload}


def _reveal(stored: Any, original: Any) -> Any:
    """Put the words back where the placeholder is, keeping a retry's added note."""
    if not isinstance(stored, str) or stored == PLACEHOLDER:
        return original
    if isinstance(original, list):
        return [{"type": "text", "text": stored.replace(PLACEHOLDER, "").strip()}, *original]
    return stored.replace(PLACEHOLDER, original or "", 1)


PRIVATE_PROMPTS = PrivatePromptStore()


def turn_is_private(engine: Any, turn_id: str) -> bool:
    """Whether a turn belongs to a private session."""
    return private_session_of_turn(engine, turn_id) is not None


def private_session_of_turn(engine: Any, turn_id: str) -> str | None:
    """A turn's private session: by the sink it bound, or after a restart (or in
    another process) by the conversation its own row or its queue row names."""
    from sqlalchemy import text

    from .persistence import persistence_for_turn

    sink = persistence_for_turn(turn_id)
    if sink.private:
        return sink.session_id
    with engine.connect() as conn:
        sessions = conn.execute(text(
            "SELECT payload_json->>'session_id' FROM inter_bot_deliveries WHERE turn_id=:id"
            " UNION SELECT CAST(request_json AS jsonb)->>'session_id' FROM turn_logs WHERE id=:id"
            " UNION SELECT history_session_id FROM turn_logs WHERE id=:id"
        ), {"id": turn_id}).scalars().all()
        return next((sid for sid in sessions if session_is_private(conn, sid)), None)


def session_is_private(conn, session_id: str | None) -> bool:
    """:func:`is_private_session`, read on the caller's own connection."""
    from sqlalchemy import text

    from .persistence import is_private_session

    def lookup(sid: str) -> bool | None:
        row = conn.execute(text("SELECT is_private FROM sessions WHERE id=:sid"), {"sid": sid}).first()
        return None if row is None else bool(row[0])

    return is_private_session(session_id, lookup)
