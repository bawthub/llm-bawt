"""Tell a bot that the card it handed over is finished (TASK-4466).

A person asks one bot for something, and that bot assigns the card to another.
The worker's answer stays in the worker's own chat, so the person waiting in the
first chat never sees it. When the worker's turn ends and the card is done, the
bot that handed it over gets one notice carrying the answer, to pass on.

Only a card handed over in a turn a person started counts: nobody is waiting in
the chat for work a bot or a schedule passed along. Nothing is sent when the
worker already reported the result to the assigner, in this turn or an earlier one.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from sqlalchemy import text

from ..delivery.notice import send_system_notice, with_facts
from ..delivery.record import DeliveryRecord
from ..delivery.user_request import user_request_id
from ..prompts.text import prompt_text
from ..turn_task import _TASK_TOOL_SQL, TurnTask, normalize_task_ref
from . import prompts
from .rules import card_key, owner

logger = logging.getLogger(__name__)

RESULT_KIND = "TASK_HANDOFF_RESULT"
#: Statuses that end the worker's part: done, or waiting on the user.
FINISHED = ("REVIEW", "COMPLETED", "BLOCKED")
#: Longest answer a notice carries; the card has the rest.
ANSWER_CHARS = 12_000

# The latest handoff of this card to the bot whose turn ended, unless that bot
# already reported the result to the assigner or the notice was sent before.
#
# A message is the result, not progress, when it was sent in the turn where the
# worker finished the card, or later. A worker that leaves the closing to the
# assigner reports after the last status it set itself. The message is about this
# card when it is filed under it or opens by naming it ("TASK-1 and TASK-2 are
# done"); one that names no card counts only in the turn that just ended. It must
# be in the chat of the person who asked: a report in someone else's reached nobody
# who is waiting (TASK-4689).
_HANDOFF = text(f"""
    WITH h AS (
        SELECT * FROM inter_bot_deliveries d
        WHERE d.target_bot_id = :worker AND d.task_id = :ref
          AND d.metadata_json->>'card_event' = 'handoff' AND d.status <> 'CANCELLED'
        ORDER BY d.ordinal DESC LIMIT 1
    ), last_status AS (
        SELECT CASE WHEN c.arguments_json::jsonb->>'status' = ANY(:finished)
                    THEN COALESCE(t.created_at, c.created_at) ELSE c.created_at END AS since
        FROM h JOIN tool_call_records c ON c.bot_id = h.target_bot_id AND c.created_at >= h.created_at
        LEFT JOIN turn_logs t ON t.id = c.turn_id
        WHERE c.{_TASK_TOOL_SQL} AND c.tool_name ~ '(^|__)tasks_update$' AND c.is_error IS NOT TRUE
          AND CASE WHEN pg_input_is_valid(c.arguments_json, 'jsonb')
                   THEN upper(btrim(c.arguments_json::jsonb->>'task_id')) = :ref
                        AND c.arguments_json::jsonb->>'status' <> '' ELSE false END
        ORDER BY c.created_at DESC LIMIT 1
    )
    SELECT h.id, h.sender_bot_id AS assigner, h.payload_json->>'user' AS user_id, h.created_at
    FROM h
    WHERE h.author_entity_type = 'bot' AND h.sender_bot_id <> h.target_bot_id
      AND NOT EXISTS (SELECT 1 FROM inter_bot_deliveries r
                      WHERE r.sender_bot_id = h.target_bot_id AND r.target_bot_id = h.sender_bot_id
                        AND r.status <> 'CANCELLED'
                        AND r.payload_json->>'user' = h.payload_json->>'user'
                        AND r.created_at >= COALESCE((SELECT since FROM last_status), h.created_at)
                        AND (r.task_id = :ref
                             OR r.message ~ ('^(TASK-[0-9]+(, and | and |, ))*' || :ref || '\\M')
                             OR (r.task_id IS NULL AND r.message !~ 'TASK-[0-9]'
                                 AND r.created_at >= CAST(:turn_started AS timestamptz))))
      AND NOT EXISTS (SELECT 1 FROM inter_bot_deliveries n
                      WHERE n.target_bot_id = h.sender_bot_id AND n.idempotency_key = 'handoff-result:' || h.id)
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

# Everything the worker said on the card since it got it: the turn that closes a
# card often says only that, after an earlier one gave the answer. What it said
# to anyone but the person who asked stays with them (TASK-4689). ``after_tools``
# is where in the reply its last tool call sat, in UTF-16 units; a subagent's
# calls don't split the worker's own text.
_REPLIES = text("""
    SELECT t.response_text, (SELECT max(c.text_offset) FROM tool_call_records c
                             WHERE c.turn_id = t.id AND c.parent_tool_use_id IS NULL) AS after_tools
    FROM turn_logs t
    WHERE t.bot_id = :worker AND t.user_id = :user AND t.created_at >= :handed_at AND btrim(t.response_text) <> ''
      AND (t.id = :turn OR t.task_ref = :ref)
    ORDER BY t.created_at
""")


def final_message(reply: str, after_tools: int | None) -> str:
    """What a reply says after its last tool call, without the progress lines before it.

    The whole reply when nothing follows that call, so a result is never lost.
    """
    raw = reply.encode("utf-16-le", errors="surrogatepass")
    final = raw[(after_tools or 0) * 2:].decode("utf-16-le", errors="surrogatepass")
    return final.strip() or reply.strip()


def _handoff(engine, turn: TurnTask, ref: str) -> dict[str, Any] | None:
    """The handoff ``turn``'s bot was working on, if a person's request led to it."""
    worker = turn.bot_id.strip().lower()
    with engine.connect() as conn:
        row = conn.execute(_HANDOFF, {"worker": worker, "ref": ref, "finished": list(FINISHED),
                                      "turn_started": turn.started_at}).mappings().first()
        if row is None or not row["user_id"]:
            return None
        assigned_in = conn.execute(_ASSIGNING_TURN, {
            "assigner": row["assigner"], "handed_at": row["created_at"], "worker": worker, "ref": ref}).scalar()
    if assigned_in is None or user_request_id(engine, assigned_in, row["user_id"]) is None:
        return None
    return dict(row)


def report_back(store, turn: TurnTask, board: dict[str, dict], *, fetch: Callable[[str], dict | None],
                protected: Callable[[str], bool], announce=None) -> DeliveryRecord | None:
    """Queue the notice for ``turn``'s card, or None when nobody is waiting for it.

    ``board`` holds the open cards by reference; a card missing from it is read
    with ``fetch``, since a completed one has left the board.
    """
    card = board.get(turn.task_ref)
    if card is not None and card.get("status") not in FINISHED:
        return None
    ref = card_key(card) if card else normalize_task_ref(turn.task_ref)
    if not ref.startswith("TASK-"):  # linked by its id: handoffs carry the short one
        card = card or fetch(ref)
        ref = card_key(card) if card else ref
    handoff = _handoff(store.engine, turn, ref)
    if handoff is None:
        return None
    card = card or fetch(ref)
    if not card or card.get("status") not in FINISHED or owner(card) != turn.bot_id.strip().lower():
        return None
    assigner = handoff["assigner"]
    if protected(assigner) or protected(turn.bot_id):
        return None
    with store.engine.connect() as conn:
        replies = conn.execute(_REPLIES, {"worker": turn.bot_id.strip().lower(), "handed_at": handoff["created_at"],
                                          "user": handoff["user_id"], "turn": turn.turn_id, "ref": ref}).all()
    answer = "\n\n".join(final_message(*reply) for reply in replies)
    # The board leaves out what the worker wrote on the card, which may be the whole answer.
    on_card = ((card if "response" in card else fetch(ref) or card).get("response") or "").strip()
    facts = {"task": ref, "title": card.get("title"), "status": card.get("status"),
             "done_by": turn.bot_id, "answer": answer[:ANSWER_CHARS]}
    if on_card:
        facts["answer_on_card"] = on_card[:ANSWER_CHARS]
    if max(len(answer), len(on_card)) > ANSWER_CHARS:
        facts["answer_cut_short"] = True
    record, _ = send_system_notice(
        store, assigner, with_facts(prompt_text(prompts.HANDOFF_RESULT_KEY, assigner), facts),
        key=f"handoff-result:{handoff['id']}", kind=RESULT_KIND, user=handoff["user_id"], task_id=ref,
        metadata={"task_chain": {"kind": RESULT_KIND}}, announce=announce)
    return record


__all__ = ["ANSWER_CHARS", "FINISHED", "RESULT_KIND", "report_back"]
