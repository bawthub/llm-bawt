"""Put a card under "Needs you" while its bot waits for a person, and hand it back after."""
from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import quote

from sqlalchemy import text

from ..turn_task import MUTATION, resolve_turn_tasks

logger = logging.getLogger(__name__)

_LINKS_MAX = 8


def card_of(conn, turn_id: str) -> str | None:
    """The card the turn worked on; one it only edited doesn't count."""
    return next((t.task_ref for t in resolve_turn_tasks(conn, turn_ids=[turn_id]) if t.source != MUTATION), None)


def reply_of(conn, turn_id: str) -> str | None:
    """The reply the turn writes. Its id is set before the turn starts; its row is saved when the turn ends."""
    return conn.execute(text("SELECT assistant_message_id FROM turn_logs WHERE id = :turn"), {"turn": turn_id}).scalar()


@dataclass(frozen=True)
class Question:
    """What the person is asked: the card's link to it, and the ``part`` of the message it opens at."""

    label: str
    step: str
    part: str

    def path(self, bot_id: str, message_id: str | None) -> str:
        chat = f"/chat/{quote(bot_id, safe='')}"
        return f"{chat}?message={quote(message_id, safe='')}&part={self.part}" if message_id else chat

    def _others(self, card: dict) -> list[dict]:
        """The card's own links, without this one."""
        links = card.get("checkLinks")
        return [link for link in links if link.get("label") != self.label] if isinstance(links, list) else []

    def card_needs_user(self, task_ref: str, bot_id: str, message_id: str | None) -> None:
        """Put the card under "Needs you", with a link to the message."""
        def change(card: dict) -> dict | None:
            if card.get("archivedAt") or card.get("status") not in ("QUEUED", "IN_PROGRESS", "WAITING", "REVIEW", "NEEDS_USER"):
                return None
            ours = {"label": self.label, "path": self.path(bot_id, message_id), "steps": [self.step]}
            return {"status": "NEEDS_USER", "checkLinks": [ours, *self._others(card)][:_LINKS_MAX]}
        _update(task_ref, change)

    def card_resumes(self, task_ref: str) -> None:
        """Hand the card back to its bot, unless someone moved it meanwhile."""
        def change(card: dict) -> dict | None:
            kept = self._others(card)
            if card.get("status") != "NEEDS_USER" or len(kept) == len(card.get("checkLinks") or []):
                return None
            return {"status": "IN_PROGRESS", "checkLinks": kept}
        _update(task_ref, change)


def _update(task_ref: str, change: Callable[[dict], dict | None]) -> None:
    """Patch the card as ``change`` says. Never raises: the request itself is saved."""
    from ..task_chain.checker import patch_card
    from ..task_chain.wakeup_staleness import fetch_task

    try:
        card = fetch_task(task_ref)
        fields = change(card) if card else None
        if fields:
            patch_card(task_ref, fields)
    except Exception:  # noqa: BLE001
        logger.warning("needs you: %s not updated", task_ref, exc_info=True)
