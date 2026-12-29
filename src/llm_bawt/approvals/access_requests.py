"""Bots waiting for a person to turn computer access on (TASK-4520).

A bot asks with ``computer_access_request``. Its row in
``computer_access_requests`` puts the question on Home, and the card it was
working on goes to NEEDS_USER ("Needs you") with a link to the message. Turning
access on tells every waiting bot, each in a turn of its own (a running turn
keeps the tools it started with), and hands its card back.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..turn_task import MUTATION, resolve_turn_tasks

logger = logging.getLogger(__name__)

GRANTED_KEY = "agents.computer_access_granted"
NOTICE_KIND = "COMPUTER_ACCESS"
CARD_LINK_LABEL = "Let bots use this computer"
CARD_LINK_STEP = "Press “Let my bots use this computer”. The bot carries on by itself."
_LINKS_MAX = 8

_WAITING = text("""
    SELECT bot_id, user_id, turn_id, NULLIF(task_ref, '') AS task, message_id FROM computer_access_requests
    WHERE dismissed_at IS NULL ORDER BY created_at, bot_id
""")


def waiting(conn) -> list[dict[str, Any]]:
    """The requests Home shows: ``{bot_id, user_id, turn_id, task, message_id}``, oldest first."""
    return [dict(row) for row in conn.execute(_WAITING).mappings()]


def _card_of(conn, turn_id: str) -> str | None:
    """The card the turn worked on; one it only edited doesn't count."""
    return next((t.task_ref for t in resolve_turn_tasks(conn, turn_ids=[turn_id]) if t.source != MUTATION), None)


def add(conn, *, bot_id: str, user_id: str, turn_id: str) -> tuple[str | None, str | None]:
    """Record the turn's request; ``(card it was working on, reply it asks in)``."""
    task = _card_of(conn, turn_id)
    # The reply's id is set before its turn starts; its row is saved when the turn ends.
    message_id = conn.execute(text("SELECT assistant_message_id FROM turn_logs WHERE id = :turn AND bot_id = :bot"),
                              {"turn": turn_id, "bot": bot_id}).scalar()
    conn.execute(text("""
        INSERT INTO computer_access_requests (bot_id, user_id, task_ref, turn_id, message_id)
        VALUES (:bot, :user, :task, :turn, :message)
        ON CONFLICT (bot_id, user_id, task_ref) DO UPDATE SET turn_id = EXCLUDED.turn_id,
            message_id = EXCLUDED.message_id, dismissed_at = NULL, created_at = now()
    """), {"bot": bot_id, "user": user_id, "task": task or "", "turn": turn_id, "message": message_id})
    return task, message_id


def dismiss(conn, *, turn_id: str, user_id: str) -> bool:
    """"Not now" to what that turn asked: plain chat forgets the request; a card's keeps waiting, off Home.

    False when that person has no such request.
    """
    who = {"turn": turn_id, "user": user_id}
    # Asking again put a newer turn on the row (TASK-4532), so an older one finds it by its bot and card.
    bot = conn.execute(text(
        "SELECT bot_id FROM turn_logs WHERE id = :turn AND user_id = :user AND NOT EXISTS"
        " (SELECT 1 FROM computer_access_requests WHERE turn_id = :turn AND user_id = :user)"), who).scalar()
    who |= {"bot": bot, "task": (_card_of(conn, turn_id) or "") if bot else ""}
    theirs = "user_id = :user AND (turn_id = :turn OR (bot_id = :bot AND task_ref = :task))"
    forgot = conn.execute(text(f"DELETE FROM computer_access_requests WHERE {theirs} AND task_ref = ''"), who)
    put_off = conn.execute(text("UPDATE computer_access_requests SET dismissed_at = COALESCE(dismissed_at, now())"
                                f" WHERE {theirs}"), who)
    return bool(forgot.rowcount or put_off.rowcount)


def drop(conn, *, bot_id: str, user_id: str, turn_id: str) -> bool:
    """Forget the request that turn made."""
    return bool(conn.execute(text(
        "DELETE FROM computer_access_requests WHERE bot_id = :bot AND user_id = :user AND turn_id = :turn"),
        {"bot": bot_id, "user": user_id, "turn": turn_id}).rowcount)


def tell_waiting(conn, deliveries) -> list[tuple[dict[str, Any], Any, bool]]:
    """Queue every waiting bot its go-ahead and forget the requests, in the caller's transaction.

    ``(request, delivery, duplicate)`` each; the caller announces after its commit.
    """
    from ..delivery.notice import send_system_notice

    rows = conn.execute(text("DELETE FROM computer_access_requests RETURNING *")).mappings().all()
    told = []
    for row in sorted(rows, key=lambda r: r["created_at"]):
        record, duplicate = send_system_notice(
            deliveries, row["bot_id"], prompt_text(GRANTED_KEY, row["bot_id"]),
            key=f"computer-access:{row['turn_id']}", kind=NOTICE_KIND, user=row["user_id"],
            task_id=row["task_ref"] or None, metadata={"computer_access": {"allowed": True}}, connection=conn)
        told.append((dict(row), record, duplicate))
    return told


def from_chat(conn, *, bot_id: str, user_id: str) -> list[dict[str, Any]]:
    """The bot's requests from plain chat with this user."""
    return [dict(row) for row in conn.execute(text(
        "SELECT bot_id, user_id, turn_id FROM computer_access_requests"
        " WHERE bot_id = :bot AND user_id = :user AND task_ref = ''"), {"bot": bot_id, "user": user_id}).mappings()]


# -- the card --------------------------------------------------------------------

def message_path(bot_id: str, message_id: str | None) -> str:
    """Opens the reply at the question itself (``part``, BawtHub's ``ACCESS_PART``)."""
    path = f"/chat/{quote(bot_id, safe='')}"
    return f"{path}?message={quote(message_id, safe='')}&part=computer-access" if message_id else path


def _links(card: dict) -> list[dict]:
    """The card's own links, without ours."""
    links = card.get("checkLinks")
    return [link for link in links if link.get("label") != CARD_LINK_LABEL] if isinstance(links, list) else []


def _update_card(task_ref: str, change: Callable[[dict], dict | None]) -> None:
    """Patch the card as ``change`` says. Never raises: the request itself is saved."""
    from ..task_chain.checker import patch_card
    from ..task_chain.wakeup_staleness import fetch_task

    try:
        card = fetch_task(task_ref)
        fields = change(card) if card else None
        if fields:
            patch_card(task_ref, fields)
    except Exception:  # noqa: BLE001
        logger.warning("computer access: %s not updated", task_ref, exc_info=True)


def card_needs_user(task_ref: str, bot_id: str, message_id: str | None) -> None:
    """Put the card under "Needs you", with a link to the message."""
    def change(card: dict) -> dict | None:
        if card.get("archivedAt") or card.get("status") not in ("QUEUED", "IN_PROGRESS", "WAITING", "REVIEW", "NEEDS_USER"):
            return None
        ours = {"label": CARD_LINK_LABEL, "path": message_path(bot_id, message_id), "steps": [CARD_LINK_STEP]}
        return {"status": "NEEDS_USER", "checkLinks": [ours, *_links(card)][:_LINKS_MAX]}
    _update_card(task_ref, change)


def card_resumes(task_ref: str) -> None:
    """Hand the card back to its bot, unless someone moved it meanwhile."""
    def change(card: dict) -> dict | None:
        kept = _links(card)
        if card.get("status") != "NEEDS_USER" or len(kept) == len(card.get("checkLinks") or []):
            return None
        return {"status": "IN_PROGRESS", "checkLinks": kept}
    _update_card(task_ref, change)


# -- closed cards ----------------------------------------------------------------

def on_cards(conn) -> list[dict[str, Any]]:
    """``{bot_id, user_id, turn_id, task_ref, created_at}`` of the requests made for a card."""
    return [dict(row) for row in conn.execute(text(
        "SELECT bot_id, user_id, turn_id, task_ref, created_at FROM computer_access_requests"
        " WHERE task_ref <> ''")).mappings()]
