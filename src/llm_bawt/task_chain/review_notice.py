"""Tell a card's coordinator that its work is finished (TASK-4685).

A worker sets REVIEW and says nothing more: the app sends the card's coordinator
one notice with the result, once each time the card enters REVIEW. The notice is
an ordinary message in the coordinator's chat, so what started its turn stays on
record.

When a person asked a bot for the work and that bot handed the card on, the same
notice names both and carries what the worker answered (TASK-4466), so the
coordinator can get the checked result back to the chat the person asked in. It
runs in the coordinator's conversation with that person, who alone may see the
answer (TASK-4689). It is left out when the worker already reported to that bot.
A worker that closes or blocks such a card without a REVIEW sends it too.

Only an install with no usable coordinator tells the asked bot directly, and its
REVIEW cards become NEEDS_USER: nobody else there can check them.
"""
from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from sqlalchemy import text

from ..delivery.notice import send_system_notice
from ..delivery.record import DeliveryRecord
from ..delivery.steer_only import NOT_NEEDED_PREFIX
from ..delivery.user_request import user_request_id
from ..turn_task import _TASK_TOOL_SQL, resolve_turn_tasks
from . import prompts
from .event_notices import cancel_untouched, read_facts, untouched_rows
from .evidence import RESULT_KIND, REVIEW_KIND
from .rules import card_key, card_refs, coordinator_of, owner
from .steps import notice_text
from .wakeup_staleness import TaskMissing

logger = logging.getLogger(__name__)

#: Statuses that end the worker's part: done, or waiting on someone else.
FINISHED = ("REVIEW", "NEEDS_USER", "COMPLETED", "BLOCKED")
#: Longest answer a notice carries: the person who asked is given the result from it.
ANSWER_CHARS = 2_000
#: The start of the card's own notes; whoever checks the card reads the rest there.
RESPONSE_CHARS = 1_000
#: How many of a card's handoffs are searched for the one a person asked for.
HANDOFFS_SEARCHED = 10

# The card's handoffs from one bot to another, newest first. The newest is often
# a coordinator passing on work that a person asked an earlier bot for.
_HANDOFFS = text("""
    SELECT id, sender_bot_id AS asked, target_bot_id AS given_to, payload_json->>'user' AS person, created_at
    FROM inter_bot_deliveries
    WHERE task_id = :ref AND metadata_json->>'card_event' = 'handoff' AND status <> 'CANCELLED'
      AND author_entity_type = 'bot' AND sender_bot_id <> target_bot_id AND payload_json->>'user' <> ''
    ORDER BY ordinal DESC LIMIT :limit
""")

# Whether the worker already gave the result to the bot the person asked.
#
# A message is the result, not progress, when it was sent in the turn where the
# worker finished the card, or later. A worker that leaves the closing to the
# assigner reports after the last status it set itself. The message is about this
# card when it is filed under it or opens by naming it ("TASK-1 and TASK-2 are
# done"); one that names no card counts only in the worker's last turn. It must
# be in the chat of the person who asked: a report in someone else's reached nobody
# who is waiting (TASK-4689).
_REPORTED = text(f"""
    WITH last_status AS (
        SELECT CASE WHEN c.arguments_json::jsonb->>'status' = ANY(:finished)
                    THEN COALESCE(t.created_at, c.created_at) ELSE c.created_at END AS since
        FROM tool_call_records c LEFT JOIN turn_logs t ON t.id = c.turn_id
        WHERE c.bot_id = :worker AND c.created_at >= :handed_at
          AND c.{_TASK_TOOL_SQL} AND c.tool_name ~ '(^|__)tasks_update$' AND c.is_error IS NOT TRUE
          AND CASE WHEN pg_input_is_valid(c.arguments_json, 'jsonb')
                   THEN upper(btrim(c.arguments_json::jsonb->>'task_id')) = :ref
                        AND c.arguments_json::jsonb->>'status' <> '' ELSE false END
        ORDER BY c.created_at DESC LIMIT 1
    )
    SELECT EXISTS (
        SELECT 1 FROM inter_bot_deliveries r
        WHERE r.sender_bot_id = :worker AND r.target_bot_id = :asked AND r.status <> 'CANCELLED'
          AND r.payload_json->>'user' = :person
          AND r.created_at >= COALESCE((SELECT since FROM last_status), :handed_at)
          AND (r.task_id = :ref
               OR r.message ~ ('^(TASK-[0-9]+(, and | and |, ))*' || :ref || '\\M')
               OR (r.task_id IS NULL AND r.message !~ 'TASK-[0-9]'
                   AND r.created_at >= CAST(:last_turn AS timestamptz))))
""")

# The turn in which the assigner gave the card to the worker. A handoff can go
# out long after it, once the worker is free; 30 days keeps the read small.
# ``bot_id`` alone also assigns a new card.
_ASSIGNING_TURN = text(f"""
    SELECT t.id FROM turn_logs t JOIN tool_call_records c ON c.turn_id = t.id
    WHERE t.bot_id = :assigner AND t.created_at <= :handed_at
      AND t.created_at > CAST(:handed_at AS timestamptz) - interval '30 days' AND c.{_TASK_TOOL_SQL}
      AND c.tool_name ~ '(^|__)tasks_(create|update)$' AND c.is_error IS NOT TRUE
      AND CASE WHEN pg_input_is_valid(c.arguments_json, 'jsonb')
               THEN lower(btrim(COALESCE(NULLIF(c.arguments_json::jsonb->>'agent_bot_id', ''),
                                         c.arguments_json::jsonb->>'bot_id'))) = :worker ELSE false END
      AND c.result_text ~ ('\\m' || :ref || '\\M')
    ORDER BY t.created_at DESC LIMIT 1
""")

# Everything the worker said on the card since it was handed over, oldest first. What
# it said to anyone but the person who asked stays with them (TASK-4689).
# ``after_tools`` is where in the reply its last tool call sat, in UTF-16 units; a
# subagent's calls don't split the worker's own text.
_REPLIES = text("""
    SELECT t.response_text, (SELECT max(c.text_offset) FROM tool_call_records c
                             WHERE c.turn_id = t.id AND c.parent_tool_use_id IS NULL) AS after_tools
    FROM turn_logs t
    WHERE t.id = ANY(:turns) AND t.user_id = :person AND btrim(t.response_text) <> ''
    ORDER BY t.created_at
""")

# Whether a notice about this handoff was already sent, to whichever bot.
_HANDOFF_TOLD = text("""
    SELECT EXISTS (
        SELECT 1 FROM inter_bot_deliveries
        WHERE sender_bot_id = 'system' AND created_at >= :handed_at AND status <> 'CANCELLED' AND task_id = :ref
          AND (idempotency_key = 'handoff-result:' || :id OR metadata_json->'task_chain'->>'handoff' = :id))
""")

_REVIEW_NOTICES = text("""
    SELECT idempotency_key AS key, (status = 'CANCELLED' AND last_error LIKE 'not\\_needed:%') AS dropped
    FROM inter_bot_deliveries
    WHERE sender_bot_id = 'system' AND created_at >= CAST(:since AS timestamptz) AND message_kind = :kind
      AND task_id = ANY(:refs)
""")


def final_message(reply: str, after_tools: int | None) -> str:
    """What a reply says after its last tool call, without the progress lines before it.

    The whole reply when nothing follows that call, so a result is never lost.
    """
    raw = reply.encode("utf-16-le", errors="surrogatepass")
    final = raw[(after_tools or 0) * 2:].decode("utf-16-le", errors="surrogatepass")
    return final.strip() or reply.strip()


@dataclass(frozen=True)
class Waiting:
    """A person who asked ``asked`` for the work and has not seen the result there."""

    handoff: str
    person: str
    asked: str
    answers: tuple[str, ...]
    handed_at: datetime


def person_waiting(engine, card: Mapping[str, Any], protected: Callable[[str], bool]) -> Waiting | None:
    """Who waits for this finished card's result, or None: nobody asked, or the worker told them."""
    ref, worker = card_key(card), owner(card)
    if worker is None or protected(worker):
        return None
    with engine.connect() as conn:
        handoffs = conn.execute(_HANDOFFS, {"ref": ref, "limit": HANDOFFS_SEARCHED}).mappings().all()
    for row in handoffs:
        with engine.connect() as conn:
            assigned_in = conn.execute(_ASSIGNING_TURN, {
                "assigner": row["asked"], "handed_at": row["created_at"], "worker": row["given_to"],
                "ref": ref}).scalar()
        if assigned_in is not None and user_request_id(engine, assigned_in, row["person"]) is not None:
            break
    else:
        return None
    asked = row["asked"]
    if asked == worker or protected(asked):
        return None  # it did the work itself, so its own reply is the answer
    with engine.connect() as conn:
        turns = [t for t in resolve_turn_tasks(conn, bots=[worker], since=row["created_at"])
                 if t.ended_at and t.task_ref in card_refs(card)]
        asker = {"ref": ref, "worker": worker, "asked": asked, "person": row["person"],
                 "handed_at": row["created_at"]}
        if conn.execute(_REPORTED, {**asker, "finished": list(FINISHED),
                                    "last_turn": turns[0].started_at if turns else None}).scalar():
            return None
        replies = conn.execute(_REPLIES, {"turns": [t.turn_id for t in turns], "person": row["person"]}).all()
    return Waiting(handoff=row["id"], person=row["person"], asked=asked,
                   answers=tuple(final_message(*reply) for reply in replies),
                   handed_at=row["created_at"])


def _review_line(review: Mapping[str, Any]) -> dict[str, Any]:
    return {key: review.get(key) for key in ("stage", "verdict", "actorId", "targetRevision", "openBlockers")
            if review.get(key) is not None}


def _facts(card: Mapping[str, Any], waiting: Waiting | None, reviews: Iterable[Mapping[str, Any]] = ()) -> dict[str, Any]:
    response, answers = str(card.get("response") or "").strip(), waiting.answers if waiting else ()
    # The turn that closes a card often says only that, after an earlier one gave
    # the answer. The card's own notes hold it then; without any, every message goes.
    answer = "\n\n".join(answers[-1:] if response or card.get("outcome") else answers)
    facts = {"task": card_key(card), "title": card.get("title"), "status": card.get("status"),
             "done_by": owner(card), "outcome": card.get("outcome"), "response": response[:RESPONSE_CHARS],
             "blocked_reason": card.get("blockedReason"), "reviews": [_review_line(r) for r in reviews]}
    if waiting:
        # The end of a long answer: the last thing the worker said is the result.
        facts |= {"asked_by": waiting.person, "asked_bot": waiting.asked, "answer": answer[-ANSWER_CHARS:]}
    facts = {key: value for key, value in facts.items() if value not in (None, "", [])}
    if len(response) > RESPONSE_CHARS or len(answer) > ANSWER_CHARS:
        facts["cut_short"] = True
    return facts


class ReviewNotices:
    """Sends the notices of one chain-check pass. ``holders`` are the bots that can coordinate."""

    def __init__(self, store, *, fetch: Callable[[str], dict | None], reviews: Callable[[str], list[dict]],
                 protected: Callable[[str], bool], announce=None):
        self.store = store
        self.fetch = fetch
        self.reviews = reviews
        self.protected = protected
        self.announce = announce

    def _send(self, bot: str, prompt_key: str, facts: dict, waiting: Waiting | None, *,
              key: str, kind: str, entry: str | None = None) -> DeliveryRecord:
        user = waiting.person if waiting else None
        record, _ = send_system_notice(
            self.store, bot, notice_text(self.store, bot, prompt_key, facts, user), key=key, kind=kind,
            user=user, task_id=facts["task"],
            metadata={"task_chain": {"kind": kind, **({"handoff": waiting.handoff} if waiting else {}),
                                     **({"entry": entry} if entry else {})}},
            announce=self.announce)
        return record

    def unsent(self, cards: list[dict]) -> list[tuple[dict, str]]:
        """The REVIEW cards whose coordinator has not been told of this entry, each with its notice's key.

        A notice dropped before it ran (another bot coordinated the card for a
        while) doesn't count, so its coordinator is told after all.
        """
        if not cards:
            return []
        since = min(str(c.get("statusSince") or "-infinity") for c in cards)  # "-" sorts before any date
        with self.store.engine.connect() as conn:
            sent = {row["key"]: row["dropped"] for row in conn.execute(_REVIEW_NOTICES, {
                "since": since, "kind": REVIEW_KIND, "refs": [card_key(c) for c in cards]}).mappings()}
        found = []
        for card in cards:
            base = f"task-review:{card_key(card)}:{card.get('statusSince') or ''}:{coordinator_of(card)}"
            dropped, key = 0, base
            while sent.get(key):
                dropped += 1
                key = f"{base}:{dropped}"
            if key not in sent:
                found.append((card, key))
        return found

    def review(self, card: dict, key: str) -> DeliveryRecord | None:
        """Tell the card's coordinator it entered REVIEW; None when the card can't be read or moved on.

        The board can be older than the card, so it must still be the same entry
        with the same coordinator that ``key`` names; if not, the next pass sends.
        """
        full = self.fetch(card_key(card))
        if (not full or full.get("status") != "REVIEW" or coordinator_of(full) != coordinator_of(card)
                or full.get("statusSince") != card.get("statusSince")):
            return None
        waiting = person_waiting(self.store.engine, full, self.protected)
        return self._send(coordinator_of(card), prompts.REVIEW_KEY, _facts(full, waiting, self.reviews(card_key(card))),
                          waiting, key=key, kind=REVIEW_KIND, entry=full.get("statusSince"))

    def finished(self, card: dict | None, ref: str, bot: str, holders: list[str]) -> DeliveryRecord | None:
        """After ``bot``'s turn: tell a coordinator, once per handoff, of a card it finished without a REVIEW.

        That is the bot the person asked, else the card's coordinator, else (a closed
        card that never had one) the first of ``holders``.
        ``card`` is the open card, None when it has left the board. Raises when the
        card can't be read, so the caller tries again; a card that doesn't exist
        never will be, so nobody is told.
        """
        if card is not None and (card.get("status") not in FINISHED or card.get("status") == "REVIEW"):
            return None
        try:
            full = self.fetch(ref)
        except TaskMissing:
            logger.info("%s worked on %s, which doesn't exist; nobody to tell", bot, ref)
            return None
        if full is None:
            raise LookupError(f"{ref} can't be read")
        if full.get("status") not in FINISHED or full.get("status") == "REVIEW" or owner(full) != bot:
            return None
        waiting = person_waiting(self.store.engine, full, self.protected)
        if waiting is None or self._told(full, waiting):
            return None
        if not holders:
            return self.tell_asked(full, waiting)
        target = next((b for b in (waiting.asked, coordinator_of(full)) if b in holders), holders[0])
        return self._send(target, prompts.REVIEW_KEY, _facts(full, waiting, self.reviews(card_key(full))), waiting,
                          key=f"handoff-result:{waiting.handoff}", kind=REVIEW_KIND)

    def tell_asked(self, card: dict, waiting: Waiting | None = None) -> DeliveryRecord | None:
        """With no coordinator on the install, give the result to the bot the person asked."""
        if waiting is None:
            waiting = person_waiting(self.store.engine, card, self.protected)
            if waiting is None or self._told(card, waiting):
                return None
        return self._send(waiting.asked, prompts.HANDOFF_RESULT_KEY, _facts(card, waiting), waiting,
                          key=f"handoff-result:{waiting.handoff}", kind=RESULT_KIND)

    def _told(self, card: Mapping[str, Any], waiting: Waiting) -> bool:
        with self.store.engine.connect() as conn:
            return bool(conn.execute(_HANDOFF_TOLD, {
                "id": waiting.handoff, "ref": card_key(card), "handed_at": waiting.handed_at}).scalar())


def _stale_reason(card: dict | None, bot: str, facts: Mapping[str, Any], entry: str | None) -> str | None:
    """Why ``bot`` no longer needs the notice; None to keep it, or when the card can't be read."""
    if card is None or facts.get("status") != "REVIEW":
        return None
    ref, status, now = card_key(card), card.get("status"), coordinator_of(card)
    if card.get("archivedAt"):
        return f"{ref} is archived"
    if status == "REVIEW":
        if now != bot:
            return f"{now or 'nobody'} coordinates {ref} now"
        # Sent back and finished again: that entry gets a notice of its own.
        return f"{ref} entered REVIEW again since" if entry and entry != card.get("statusSince") else None
    # Closed or passed on, but the person who asked may still be waiting to hear.
    return None if facts.get("asked_by") and status in FINISHED else f"{ref} is {status}, no longer in REVIEW"


def drop_stale_reviews(store, target: str, *, fetch: Callable[[str], dict | None] | None = None) -> list[DeliveryRecord]:
    """Cancel ``target``'s queued review notices whose card has moved on, before its next claim."""
    from .wakeup_staleness import fetch_task

    rows = untouched_rows(store, target, REVIEW_KIND)
    drops, cards = [], {}
    for row in reversed(rows):
        ref = row["task_id"]
        if ref in cards:  # a newer notice for the same card is queued
            drops.append((row, f"{NOT_NEEDED_PREFIX} a later review notice for {ref} is queued"))
            continue
        cards[ref] = (fetch or fetch_task)(ref)
        reason = _stale_reason(cards[ref], target.strip().lower(), read_facts(row["message"]), row["entry"])
        if reason:
            drops.append((row, f"{NOT_NEEDED_PREFIX} {reason}"))
    return cancel_untouched(store, target, REVIEW_KIND, drops)


__all__ = ["ANSWER_CHARS", "FINISHED", "ReviewNotices", "Waiting", "drop_stale_reviews", "person_waiting"]
