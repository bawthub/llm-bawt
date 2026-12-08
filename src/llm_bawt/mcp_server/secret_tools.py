"""Ask the user for a secret through an in-chat form (TASK-2942).

``secret_request`` returns at once. The chat renders its call as a password
form; the user's value goes from that form through BawtHub's server straight
into the encrypted secret store as ``bot/<name>``. It never passes through
this tool, the chat, message history or the bot's context: the bot learns
only the name and reads the value in a script with ``bawt-secret <name>``.
"""
from __future__ import annotations

import asyncio
from typing import Literal

from mcp.types import ToolAnnotations
from pydantic import BaseModel
from sqlalchemy.exc import SQLAlchemyError

from ..bawthub_auth.secret_store import BOT_PREFIX, BawtHubAuthSecretStore, valid_bot_secret_name
from ..bot_access import BotAccessError
from ..utils.config import Config
from ..utils.db import get_shared_engine
from .bot_access_identity import trusted_caller
from .registry import mcp

# The expiry choices the form offers; the bot's pick is preselected.
ExpiryChoice = Literal["1h", "1d", "7d", "30d", "never"]


class SecretRequestResult(BaseModel):
    status: Literal["requested", "invalid_name", "unauthorized", "unavailable"]
    name: str
    already_stored: bool = False
    expires_at: str | None = None
    read_with: str | None = None
    next_step: str | None = None


def _stored(name: str) -> tuple[bool, str | None] | None:
    try:
        engine = get_shared_engine(Config())
        if engine is None:
            return None
        info = BawtHubAuthSecretStore(engine).info(BOT_PREFIX + name)
    except (SQLAlchemyError, ValueError):
        return None
    if info is None:
        return False, None
    return True, info.expires_at.isoformat() if info.expires_at else None


@mcp.tool(annotations=ToolAnnotations(readOnlyHint=True, openWorldHint=False))
async def secret_request(name: str, purpose: str, expires: ExpiryChoice = "never") -> SecretRequestResult:
    """Ask the user for a password/API key via a form in chat.

    The value goes to the encrypted store, never to you or the chat. End your
    turn; their next message says it was saved. Then read it in a command:
    ``X=$(bawt-secret NAME)``. Never print it or ask for it in chat.
    name: lowercase letters, digits, _ . - (e.g. github-token). Reusing a name
    lets the user replace it. purpose: one line shown on the form.
    """
    try:
        caller = trusted_caller("secret_request", {"name": name})
    except BotAccessError:
        caller = None
    if caller is None or caller.kind != "turn":
        return SecretRequestResult(status="unauthorized", name=name)
    if not valid_bot_secret_name(name):
        return SecretRequestResult(
            status="invalid_name", name=name,
            next_step="Use 1-63 lowercase letters, digits, '_', '.' or '-', starting with a letter or digit.")
    stored = await asyncio.to_thread(_stored, name)
    if stored is None:
        return SecretRequestResult(status="unavailable", name=name)
    already, expires_at = stored
    return SecretRequestResult(
        status="requested", name=name, already_stored=already, expires_at=expires_at,
        read_with=f"bawt-secret {name}",
        next_step="The form is in the user's chat. End your turn and wait for their message that it was saved.",
    )
