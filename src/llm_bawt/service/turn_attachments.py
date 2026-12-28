"""One turn's attachments, resolved the same way for streaming and non-streaming chat."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from ..sessions.persistence import is_private_session
from .agent_turn_files import (
    bound_turn_bytes, missing_attachments, stored_files, take_private_files, takes_files)
from .chat_turn_files import refused_private_files
from ..sessions.private_attachments import (
    bot_is_private, drop_private_files, has_attachments, requests_no_store)
from .stream_request_attachments import (
    has_user_turn, prepare_stream_request_attachments, split_inline_pictures)


@dataclass
class TurnAttachments:
    """The trailing user message's text, model images and durable references."""

    user_prompt: str = ""
    images: list[dict] = field(default_factory=list)
    refs: list[dict] = field(default_factory=list)
    media_store: Any = None
    private_files: list[dict] = field(default_factory=list)

    @property
    def has_user_turn(self) -> bool:
        return has_user_turn(self.user_prompt, self.images, self.refs)

    @classmethod
    async def resolve(cls, request: Any, *, client: Any, bot_id: str, user_id: str,
                      log: Any, prepare: Any = prepare_stream_request_attachments) -> TurnAttachments:
        # TASK-3360: a private bot's attachments arrive inline and are never stored.
        # The same goes for inline ones in a private session (TASK-4167).
        # Text-only turns skip the tag read (TASK-3379: keeps the hot path's SQL flat).
        private = requests_no_store(request) or (has_attachments(request) and (
            await asyncio.to_thread(is_private_session, getattr(request, "session_id", None))
            or await asyncio.to_thread(bot_is_private, bot_id)))
        turn = cls(*await prepare(
            request, user_id=user_id, log=log, **({"private": True} if private else {}),
        ))
        message = next((m for m in reversed(request.messages) if m.role == "user"), None)
        turn.images, split = await split_inline_pictures(turn.images)
        if takes_files(client):
            # TASK-3368: an agent bot gets attachments as files on its own
            # filesystem; ones it asked for that no longer exist are named.
            turn.private_files = missing_attachments(message, turn.refs)
            # The parts of a long picture are only shown; its file is the whole
            # one, which a stored picture's ref already brings.
            if private:
                turn.private_files += [{**image, "save_only": True, "no_store": True} for image in split]
            if private:
                files, held = take_private_files(message, log=log, images=turn.images)
                turn.private_files += files
                turn.refs.extend(held)
        else:
            # TASK-3837: a chat bot hears of files it won't get (chat_turn_files).
            turn.private_files = missing_attachments(message, turn.refs)
            if private:
                turn.private_files += refused_private_files(message, turn.refs)
                drop_private_files(message, log=log)
        return turn


def agent_attachments(client: Any, *, images: list | None, private_files: list | None,
                      refs: list | None, media_store: Any, log: Any) -> list[dict]:
    """What the bridge command carries: inline images, plus files to save (TASK-3368).

    The bridge saves every one on the agent's filesystem and lists the paths.
    Images are also shown inline; other files never enter context unless the
    agent reads them. Reads the media store: call it off the event loop.
    """
    out = list(images or [])
    if takes_files(client):
        out += list(private_files or [])
        out += stored_files(refs, media_store, log=log)
        out = bound_turn_bytes(out)
    return out
