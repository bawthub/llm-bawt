"""One phone push for an approval only the person can decide (TASK-4267).

Sent where a new card is announced, on the card's own ``delegated`` flag, so
the phone and the bell follow one rule: a card an approver bot will be asked
about (TASK-2920) stays quiet on both. The app's card makes the bell entry.

The text says who asks and what for, never the arguments: an operation's title,
a gated tool's label, or "run a command" for a harness tool, whose label can
quote the command itself.
"""
from __future__ import annotations

import logging
from typing import Any
from urllib.parse import quote

import httpx
from agent_bridge.shared_tls import shared_tls

from .notify import Notifier
from .notify_store import NotifyStore, message_hash
from ..utils.db import get_shared_engine

logger = logging.getLogger(__name__)


def approval_link(bot_id: str, request_id: str) -> str:
    """The requesting bot's chat with this approval open over it."""
    return f"/chat/{quote(bot_id, safe='')}?approval={quote(request_id, safe='')}"


def approval_message(card: dict[str, Any]) -> str:
    if card.get("request_kind") == "mcp":
        what = card.get("label") or card["tool_name"]
    else:
        what = "run a command" if card["tool_name"] == "Bash" else f"use {card['tool_name'] or 'a tool'}"
    return f"Needs your approval: {what}"


async def push_approval(config, card: dict[str, Any]) -> None:
    """Push ``card`` (a ``tool_approval_required`` event) once. Never raises: the card stands alone."""
    if card.get("delegated"):
        return
    try:
        async with httpx.AsyncClient(verify=shared_tls()) as http:
            await Notifier(config, NotifyStore(get_shared_engine(config)), http).notify(
                card["bot_id"], approval_message(card),
                link=approval_link(card["bot_id"], card["request_id"]),
                dedupe_key=f"approval-{card['request_id']}", user_id=card["user_id"],
                # A bot waits on each one (TASK-4274): no rate limit drops it, and
                # the bot's next push doesn't replace it on the phone.
                requested=True, tag=f"approval-{message_hash(card['request_id'])[:32]}")
    except Exception:
        logger.exception("Could not push approval %s", card.get("request_id"))
