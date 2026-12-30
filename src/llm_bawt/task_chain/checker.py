"""The app-side chain-check pass (TASK-2700).

One pass, under a session advisory lock so only one app process runs it:

1. Settled approvals (the requester's wait is over) and deliveries dropped
   without a turn queue a check of their card. Succeeded release and restart
   operations are recorded as events.
2. Due checks (one per ended turn) name the cards to judge: every open card
   of the bot whose turn ended, the card that turn worked on, and every card
   with an open break. With no new check or event, open breaks are looked at
   only on the loop's timer.
3. Each card is judged against :func:`.evidence.gather`. A card with a next
   event resolves its open break. A card whose owner is still busy, or with a
   turn running on it, waits for that turn's end. Otherwise the chain is
   broken: the first time its owner is woken; if the owner was already woken
   and is idle again, one coordinator is told, once. A card whose owner has no
   working model (its server is off or too slow) is marked BLOCKED for the
   user instead: a notice would only go to the bot that can't answer.
4. The unprocessed release or restart events wake the owner of every card
   WAITING on that kind of event, with one notice per card: a later event joins
   the notice still queued, and the dispatcher drops one whose card has moved on
   (:mod:`.event_notices`).
5. The coordinator of each card that entered REVIEW is told once per entry. A
   turn that finished a card without a REVIEW, for a person who asked another
   bot, tells a coordinator too (:mod:`.review_notice`).
   The timer pass covers a card a person moved by hand.

Before judging, every open assigned card whose coordinator is missing or can no
longer coordinate gets one. BawtHub picks it (TASK-4811), as it does when a card
is assigned; this only asks.

Every notice is a durable system delivery with an idempotency key derived
from the break, event or handoff row, so a crash mid-pass resends nothing. Each break,
escalation, restore and event wake is also written to the card's activity.
"""
from __future__ import annotations

import fnmatch
import json
import logging
from collections.abc import Callable
from functools import partial
from typing import Any

from sqlalchemy import text

from ..assigned_cards_notice import STATUS_ORDER, board_rows
from ..bawthub_auth.task_api import API_PREFIX
from ..service_urls import web_url
from ..bot_tags.capabilities import COORDINATE as COORDINATOR_CAPABILITY
from ..bot_tags.grants import capability_holders
from ..delivery.notice import send_system_notice, with_facts
from ..prompts.text import prompt_text
from ..service.model_failure import failure_in
from ..turn_task import normalize_task_ref, resolve_turn_tasks
from . import prompts
from .event_notices import wake_owner
from .evidence import ESCALATION_KIND, OWNER_KIND, gather
from .review_notice import ReviewNotices
from .rules import card_key, card_refs, coordinator_of, is_checked, missing, next_event, owner, running, waits_on
from .schema import EPOCH_EVENT
from .wakeup_staleness import fetch_reviews, fetch_task

logger = logging.getLogger(__name__)

RELEASE_SETTING = "task_chain_release_operations"
RESTART_SETTING = "task_chain_restart_operations"
LOCK_KEY = "llm_bawt.task_chain"
CHECK_BATCH = 500
#: Only ops jobs that finished this recently become events.
EVENT_WINDOW_HOURS = 24
#: How long a turn's check stays pending when telling a coordinator of its finished card fails.
RETRY_HOURS = 24
BOARD_TIMEOUT_SECONDS = 10.0
#: BawtHub verifies a bearer-only call as a caller only with sign-in sessions
#: on; naming the checker as a cron job verifies it either way.
ACTIVITY_CALLER_HEADER = "X-Agent-Cron"
ACTIVITY_CALLER = "task-chain"

#: Seconds after an approval resolves before its requester is re-checked, so
#: the result delivery it queues is already visible (and the bot counts busy).
APPROVAL_SETTLE_SECONDS = 60
#: Check rows that stand for something other than an ended turn.
SYNTHETIC_CHECK_PREFIXES = ("approval:", "dropped:")

# A resolved approval ends the wait its pending row stood for. Its result
# either starts a turn (whose end checks again) or is dropped, so the
# requester is re-checked once it settles.
_RESOLVED_APPROVALS = text("""
    SELECT a.id, a.bot_id, a.turn_id FROM tool_approval_requests a
    WHERE a.resolved_at IS NOT NULL AND a.status <> 'pending'
      AND a.resolved_at > now() - make_interval(hours => :hours)
      AND a.resolved_at <= now() - make_interval(secs => :settle)
      AND a.resolved_at > (SELECT e.created_at FROM task_chain_events e WHERE e.id = :epoch)
      AND NOT EXISTS (SELECT 1 FROM task_chain_checks c WHERE c.turn_id = 'approval:' || a.id)
""")

# A delivery dropped without running a turn (say an approval result steered at
# a turn that had already ended) leaves no turn end to check, so it checks its
# target directly.
_DROPPED_DELIVERIES = text("""
    SELECT d.id, d.target_bot_id, d.task_id FROM inter_bot_deliveries d
    WHERE d.status = 'CANCELLED' AND d.last_error LIKE 'not\\_needed:%'
      AND d.updated_at > now() - make_interval(hours => :hours)
      AND d.updated_at > (SELECT e.created_at FROM task_chain_events e WHERE e.id = :epoch)
      AND NOT EXISTS (SELECT 1 FROM task_chain_checks c WHERE c.turn_id = 'dropped:' || d.id)
""")

_LAST_TURN = text("""
    SELECT status, response_text FROM turn_logs
    WHERE bot_id = :bot AND ended_at IS NOT NULL ORDER BY ended_at DESC LIMIT 1
""")

_SUCCEEDED_JOBS = text("""
    SELECT j.id, j.operation_slug, j.sequence_json, j.finished_at FROM ops_jobs j
    WHERE j.state = 'succeeded'
      AND j.finished_at > now() - make_interval(hours => :hours)
      AND j.finished_at > (SELECT e.created_at FROM task_chain_events e WHERE e.id = :epoch)
      AND NOT EXISTS (SELECT 1 FROM task_chain_events e WHERE e.id = 'ops:' || j.id)
    ORDER BY j.finished_at
""")


# -- BawtHub task API ------------------------------------------------------------

def post_activity(task_ref: str, kind: str, meta: dict[str, Any]) -> None:
    """Record ``kind`` on the card's activity. Never raises: the notice already went."""
    import httpx

    from ..bawthub_auth import service_auth

    try:
        resp = httpx.post(f"{web_url()}{API_PREFIX}/tasks/{task_ref}/activity",
                          json={"type": kind, "meta": meta}, auth=service_auth(),
                          headers={ACTIVITY_CALLER_HEADER: ACTIVITY_CALLER},
                          timeout=BOARD_TIMEOUT_SECONDS)
        resp.raise_for_status()
    except Exception:  # noqa: BLE001
        logger.warning("chain check activity %s on %s not recorded", kind, task_ref, exc_info=True)


def patch_card(task_ref: str, fields: dict[str, Any], expected: dict[str, Any] | None = None) -> bool:
    """Change the card as BawtHub itself, not as a bot.

    With ``expected`` (the values the change was decided from), False when the
    card has moved on since and nothing was written.
    """
    import httpx

    from ..bawthub_auth import service_auth

    resp = httpx.patch(f"{web_url()}{API_PREFIX}/tasks/{task_ref}",
                       json=fields if expected is None else {**fields, "expected": expected}, auth=service_auth(),
                       headers={ACTIVITY_CALLER_HEADER: ACTIVITY_CALLER},
                       timeout=BOARD_TIMEOUT_SECONDS)
    if expected is not None and resp.status_code == 409:
        logger.info("%s not changed, it moved on: %s", task_ref, resp.text[:300])
        return False
    resp.raise_for_status()
    return True


def block_card(task_ref: str, reason: str) -> None:
    """Mark the card BLOCKED, which shows ``reason`` as what the user must do."""
    patch_card(task_ref, {"status": "BLOCKED", "blockedReason": reason})


# -- the pass ----------------------------------------------------------------------

def _checkers(able: list[str], card: dict) -> list[str]:
    """The bots of ``able`` that can check this card: nobody checks their own work."""
    return [bot for bot in able if bot != owner(card)]


class ChainChecker:
    def __init__(self, engine, deliveries, *, on_enqueued=None,
                 settings: Callable[[], dict[str, Any]] | None = None,
                 board: Callable[[], list[dict]] = partial(board_rows, fresh=True),
                 activity: Callable[[str, str, dict], None] = post_activity,
                 block: Callable[[str, str], None] = block_card,
                 patch: Callable[[str, dict[str, Any], dict[str, Any]], bool] = patch_card,
                 fetch: Callable[[str], dict | None] = fetch_task,
                 reviews: Callable[[str], list[dict]] = fetch_reviews,
                 protected: Callable[[str], bool] | None = None):
        self.engine = engine
        self.deliveries = deliveries
        self.on_enqueued = on_enqueued
        self.settings = settings or (lambda: {})
        self.board = board
        self.activity = activity
        self.block = block
        self.patch = patch
        self.fetch = fetch
        self.reviews = reviews
        self.protected = protected or self._protected

    # -- entry ---------------------------------------------------------------------

    def run_pass(self, *, recheck_breaks: bool = True) -> dict[str, Any]:
        """One pass; returns what it did. Skips when another process holds the lock.

        Without new checks or events, only the timer (``recheck_breaks``) reads
        the board: for open breaks, and for cards a person moved to REVIEW.
        """
        with self.engine.connect() as lock:
            lock.detach()  # held across HTTP calls, so it must not occupy a pool slot
            if not lock.execute(text("SELECT pg_try_advisory_lock(hashtext(:k))"), {"k": LOCK_KEY}).scalar():
                return {"skipped": "locked"}
            lock.commit()
            try:
                return self._pass(recheck_breaks)
            finally:
                lock.execute(text("SELECT pg_advisory_unlock(hashtext(:k))"), {"k": LOCK_KEY})
                lock.commit()

    def _pass(self, recheck_breaks: bool) -> dict[str, Any]:
        self._record_settled()
        self._record_ops_events()
        with self.engine.connect() as conn:
            checks = [dict(r) for r in conn.execute(text(
                "SELECT id, turn_id, bot_id, task_ref FROM task_chain_checks"
                " WHERE processed_at IS NULL ORDER BY id LIMIT :n"), {"n": CHECK_BATCH}).mappings()]
            events = [dict(r) for r in conn.execute(text(
                "SELECT id, kind, note FROM task_chain_events WHERE processed_at IS NULL"
                " AND kind <> 'epoch' ORDER BY created_at, id")).mappings()]
            breaks = {r["task_ref"]: dict(r) for r in conn.execute(text(
                "SELECT * FROM task_chain_breaks WHERE state <> 'resolved'")).mappings()}
        if not checks and not events and not recheck_breaks:
            return {"checks": 0}
        board = self.board()
        able = self._coordinators()
        self._fill_coordinators(board, able)
        by_ref = {ref: card for card in board for ref in card_refs(card)}
        with self.engine.connect() as conn:
            evidence = gather(conn)
            turn_ids = [c["turn_id"] for c in checks if not c["turn_id"].startswith(SYNTHETIC_CHECK_PREFIXES)]
            worked = resolve_turn_tasks(conn, turn_ids=turn_ids) if turn_ids else []

        targets: dict[str, dict] = {}

        def add(card: dict | None) -> None:
            if card is not None and is_checked(card):
                targets.setdefault(card_key(card), card)

        ended_bots = {str(c["bot_id"]).lower() for c in checks}
        for card in board:
            if owner(card) in ended_bots:
                add(card)
        for ref in [c["task_ref"] for c in checks] + [t.task_ref for t in worked]:
            add(by_ref.get(normalize_task_ref(ref) or ""))
        for ref, brk in breaks.items():
            card = by_ref.get(ref)
            if card is None or not is_checked(card):
                self._resolve(brk, "the card is no longer open IN_PROGRESS or WAITING"
                              if card is None else f"the card is now {card.get('status')}")
            else:
                add(card)

        judged = {}
        for key, card in targets.items():
            try:
                judged[key] = self._judge(card, evidence, breaks.get(key), able)
            except Exception:  # one bad card (say, an owner that can't be messaged) can't stall the rest
                logger.exception("chain check of %s failed; judged again on its next check", key)
                judged[key] = "error"
        woken = [result for kind in dict.fromkeys(e["kind"] for e in events)
                 for result in self._fire_events([e for e in events if e["kind"] == kind], board)]
        untold = self._report_finished(board, by_ref, worked, evidence, able)
        if checks:
            with self.engine.begin() as conn:
                conn.execute(text("UPDATE task_chain_checks SET processed_at = now() WHERE id = ANY(:ids)"
                                  " AND (turn_id <> ALL(:untold) OR created_at < now() - make_interval(hours => :hours))"),
                             {"ids": [c["id"] for c in checks], "untold": untold, "hours": RETRY_HOURS})
        return {"checks": len(checks), "judged": judged, "events": woken}

    # -- coordinators ----------------------------------------------------------------

    def _coordinators(self) -> list[str]:
        """The bots that can coordinate, by the same rule BawtHub picks from (private ones left out).

        One read for all: a failed per-bot check would make a good coordinator look
        unable, and its cards would be picked again.
        """
        with self.engine.connect() as conn:
            return capability_holders(conn, COORDINATOR_CAPABILITY)

    def _fill_coordinators(self, board: list[dict], able: list[str]) -> None:
        """Have BawtHub pick for each open assigned card without a usable coordinator."""
        for card in board:
            holders = _checkers(able, card)
            if (not holders or owner(card) is None or coordinator_of(card) in holders
                    or card.get("status") not in STATUS_ORDER or card.get("archivedAt")):
                continue
            key = card_key(card)
            try:
                if self.patch(key, {"coordinatorBotId": None},
                              {"status": card["status"], "coordinatorBotId": card.get("coordinatorBotId")}):
                    card["coordinatorBotId"] = (self.fetch(key) or {}).get("coordinatorBotId")
            except Exception:  # retried on the next pass
                logger.exception("finding a coordinator for %s failed", key)

    # -- finished work ---------------------------------------------------------------

    def _report_finished(self, board: list[dict], by_ref: dict[str, dict], worked: list, evidence,
                         able: list[str]) -> list[str]:
        """Tell coordinators of the cards that entered REVIEW and of those finished without one.

        Returns the turns whose finished card nobody could be told of. Their end is
        the only trigger, so their checks stay pending and are tried again.
        """
        notices = ReviewNotices(self.deliveries, fetch=self.fetch, reviews=self.reviews,
                                protected=self.protected, announce=self.on_enqueued)
        ready = []
        for card in board:
            # A turn still on the card may be adding its answer; its end checks again.
            if card.get("status") != "REVIEW" or card.get("archivedAt") or running(card, evidence):
                continue
            try:
                holders = _checkers(able, card)
                if not holders:
                    self._leave_to_user(card, notices)
                elif coordinator_of(card) in holders:  # else the next pass asks for one again
                    ready.append(card)
            except Exception:  # retried on the next pass
                logger.exception("leaving %s to the user failed", card_key(card))
        for card, key in notices.unsent(ready):
            try:
                notices.review(card, key)
            except Exception:
                logger.exception("telling %s that %s is in REVIEW failed", coordinator_of(card), card_key(card))
        untold = []
        for turn in worked:
            try:
                bot = turn.bot_id.strip().lower()
                notices.finished(by_ref.get(turn.task_ref), turn.task_ref, bot,
                                 [b for b in able if b != bot])
            except Exception:
                logger.exception("telling a coordinator that %s is finished failed", turn.task_ref)
                untold.append(turn.turn_id)
        return untold

    def _leave_to_user(self, card: dict, notices: ReviewNotices) -> None:
        """No bot can check the card, so the user does; the bot a person asked still gives them the result."""
        key = card_key(card)
        full = self.fetch(key)
        if not full or full.get("status") != "REVIEW":
            return
        notices.tell_asked(full)
        links = full.get("checkLinks") or [{"label": "Finished work", "path": f"/tasks/board?taskModal={key}",
                                            "steps": ["Read what the bot did, then close the card or send it back."]}]
        self.patch(key, {"status": "NEEDS_USER", "checkLinks": links},
                   {"status": "REVIEW", "coordinatorBotId": full.get("coordinatorBotId")})

    # -- judging ---------------------------------------------------------------------

    def _judge(self, card: dict, evidence, brk: dict | None, able: list[str]) -> str:
        key, bot = card_key(card), owner(card)
        if self.protected(bot):
            return "protected"
        if brk is not None and brk["bot_id"] != bot:
            self._resolve(brk, f"the card was reassigned to {bot}")
            brk = None
        event = next_event(card, evidence)
        if event:
            if brk is not None:
                self._resolve(brk, event)
                return "restored"
            return "chained"
        if running(card, evidence) or bot in evidence.busy_bots:
            return "deferred"  # judged again when that turn ends
        failure = self._model_failure(bot)
        if failure is not None:
            self.block(key, failure.task_message)
            if brk is not None:
                self._resolve(brk, "blocked: its owner's model isn't answering")
            return "blocked"
        if brk is None:
            brk = self._open(key, bot, missing(card))
            if brk is None:
                return "deferred"  # another writer opened it first
        if brk["state"] == "notified" and not brk.get("owner_delivery_id"):
            self._notify_owner(card, brk)
            return "broken"
        if brk["state"] == "notified":
            holders = _checkers(able, card)
            if holders and coordinator_of(card) not in holders:
                return "deferred"  # the next pass asks for its coordinator again
            self._escalate(card, brk, coordinator_of(card) if holders else None)
            return "escalated"
        return "escalated-earlier"

    def _model_failure(self, bot: str):
        """Why ``bot``'s last turn got no answer from its model, when only the user can fix it."""
        with self.engine.connect() as conn:
            row = conn.execute(_LAST_TURN, {"bot": bot}).mappings().first()
        failure = failure_in(row["response_text"]) if row and row["status"] == "error" else None
        return failure if failure is not None and failure.needs_user else None

    def _open(self, key: str, bot: str, why: str) -> dict | None:
        with self.engine.begin() as conn:
            row = conn.execute(text(
                "INSERT INTO task_chain_breaks (task_ref, bot_id, state, missing)"
                " VALUES (:ref, :bot, 'notified', :why)"
                " ON CONFLICT (task_ref) WHERE state <> 'resolved' DO NOTHING RETURNING *"
            ), {"ref": key, "bot": bot, "why": why}).mappings().first()
        return dict(row) if row else None

    def _resolve(self, brk: dict, how: str) -> None:
        with self.engine.begin() as conn:
            done = conn.execute(text(
                "UPDATE task_chain_breaks SET state = 'resolved', resolved_at = now(), resolution = :how"
                " WHERE id = :id AND state <> 'resolved'"), {"id": brk["id"], "how": how[:500]}).rowcount
        if done:
            self.activity(brk["task_ref"], "task_chain.restored", {
                "owner": brk["bot_id"], "resolution": how[:500], "break_id": brk["id"],
                "escalated_to": brk.get("escalated_to")})

    def _facts(self, card: dict, brk: dict) -> dict[str, Any]:
        facts = {"task": card_key(card), "title": card.get("title"), "status": card.get("status"),
                 "waiting_on": card.get("waitingOn"), "waiting_reason": card.get("waitingReason"),
                 "owner": brk["bot_id"], "missing": brk.get("missing")}
        return {key: value for key, value in facts.items() if value}

    def _notify_owner(self, card: dict, brk: dict) -> None:
        facts = self._facts(card, brk)
        record = self._send(brk["bot_id"], prompts.OWNER_KEY, facts, card_key(card),
                            key=f"task-chain:{brk['id']}:owner", kind=OWNER_KIND)
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE task_chain_breaks SET owner_delivery_id = :d WHERE id = :id"),
                         {"d": record.id, "id": brk["id"]})
        self.activity(brk["task_ref"], "task_chain.break", {
            "owner": brk["bot_id"], "missing": brk.get("missing"), "break_id": brk["id"],
            "delivery_id": record.id})

    def _escalate(self, card: dict, brk: dict, target: str | None) -> None:
        delivery_id = None
        if target is not None:
            facts = self._facts(card, brk)
            record = self._send(target, prompts.ESCALATION_KEY, facts, card_key(card),
                                key=f"task-chain:{brk['id']}:escalate", kind=ESCALATION_KIND)
            delivery_id = record.id
        else:
            logger.error("chain break on %s (owner %s): no other bot holds the %s capability",
                         brk["task_ref"], brk["bot_id"], COORDINATOR_CAPABILITY)
        with self.engine.begin() as conn:
            conn.execute(text(
                "UPDATE task_chain_breaks SET state = 'escalated', escalated_at = now(),"
                " escalated_to = :t, escalation_delivery_id = :d WHERE id = :id"),
                {"t": target, "d": delivery_id, "id": brk["id"]})
        self.activity(brk["task_ref"], "task_chain.escalated", {
            "owner": brk["bot_id"], "escalated_to": target, "missing": brk.get("missing"),
            "break_id": brk["id"], "delivery_id": delivery_id})

    # -- events ------------------------------------------------------------------------

    def _patterns(self, setting: str) -> list[str]:
        from ..setting_definitions import SETTING_DEFINITIONS

        value = self.settings().get(setting)
        if value is None:
            value = SETTING_DEFINITIONS[setting].default
        return [p for p in value if isinstance(p, str) and p.strip()] if isinstance(value, list) else []

    def _record_ops_events(self) -> None:
        release, restart = self._patterns(RELEASE_SETTING), self._patterns(RESTART_SETTING)
        with self.engine.begin() as conn:
            for job in conn.execute(_SUCCEEDED_JOBS, {"hours": EVENT_WINDOW_HOURS,
                                                      "epoch": EPOCH_EVENT}).mappings().all():
                slug = job["operation_slug"] or ""
                # A sequence is one job: it counts once, by the operations it ran.
                ran = [step["op"] for step in json.loads(job["sequence_json"] or "{}").get("steps", ())] or [slug]
                kind = ("release" if any(fnmatch.fnmatchcase(op, p) for op in ran for p in release)
                        else "restart" if any(fnmatch.fnmatchcase(op, p) for op in ran for p in restart) else None)
                if kind:
                    conn.execute(text(
                        "INSERT INTO task_chain_events (id, kind, note) VALUES (:id, :kind, :note)"
                        " ON CONFLICT DO NOTHING"),
                        {"id": f"ops:{job['id']}", "kind": kind, "note": f"ops job {job['id']} {slug} succeeded"})

    def _fire_events(self, events: list[dict], board: list[dict]) -> list[dict[str, Any]]:
        """Wake each card waiting on these events, all of one kind and oldest first."""
        kind = events[0]["kind"]
        told = [{"id": e["id"], "kind": kind, "note": e.get("note")} for e in events]
        woken = []
        for card in board:
            bot = owner(card)
            if not waits_on(card, kind) or bot is None or self.protected(bot):
                continue
            key = card_key(card)
            try:
                record, duplicate = wake_owner(self.deliveries, bot, card, told)
            except Exception:
                logger.exception("chain events %s: waking %s for %s failed", [e["id"] for e in told], bot, key)
                continue
            self._announce(record, duplicate)
            for event in told:
                self.activity(key, "task_chain.event_wake", {"event": event["id"], "kind": kind,
                                                              "owner": bot, "delivery_id": record.id})
            woken.append(key)
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE task_chain_events SET processed_at = now() WHERE id = ANY(:ids)"),
                         {"ids": [e["id"] for e in told]})
        return [{"event": e["id"], "woken": woken} for e in told]

    def _announce(self, record, duplicate: bool) -> None:
        if self.on_enqueued is None:
            return
        try:
            self.on_enqueued(record, duplicate)
        except Exception:  # the row is durable; the dispatcher sweep still finds it
            logger.exception("chain notice %s could not be announced", record.id)

    def _record_settled(self) -> None:
        """Queue a check for each settled approval and each dropped delivery."""
        stage = text("INSERT INTO task_chain_checks (turn_id, bot_id, task_ref) VALUES (:t, :b, :r)"
                     " ON CONFLICT (turn_id) DO NOTHING")
        params = {"hours": EVENT_WINDOW_HOURS, "epoch": EPOCH_EVENT}
        with self.engine.begin() as conn:
            approvals = conn.execute(_RESOLVED_APPROVALS,
                                     {**params, "settle": APPROVAL_SETTLE_SECONDS}).mappings().all()
            turn_ids = list({row["turn_id"] for row in approvals})
            refs = {t.turn_id: t.task_ref for t in resolve_turn_tasks(conn, turn_ids=turn_ids)} if turn_ids else {}
            for row in approvals:
                conn.execute(stage, {"t": f"approval:{row['id']}"[:160], "b": row["bot_id"],
                                     "r": refs.get(row["turn_id"])})
            for row in conn.execute(_DROPPED_DELIVERIES, params).mappings().all():
                conn.execute(stage, {"t": f"dropped:{row['id']}"[:160], "b": row["target_bot_id"],
                                     "r": row["task_id"]})

    # -- sends ---------------------------------------------------------------------------

    def _send(self, bot_id: str, prompt_key: str, facts: dict[str, Any], task_ref: str | None,
              *, key: str, kind: str):
        record, _ = send_system_notice(
            self.deliveries, bot_id, with_facts(prompt_text(prompt_key, bot_id), facts),
            key=key, kind=kind, user=None, task_id=task_ref,
            metadata={"task_chain": {"kind": kind}}, announce=self.on_enqueued,
        )
        return record

    def _protected(self, bot: str | None) -> bool:
        if not bot:
            return True
        try:
            from ..working_memory.policy import is_protected

            return bool(is_protected(bot, self.engine))
        except Exception:  # noqa: BLE001 - unknown protection: leave the bot alone
            logger.warning("chain check: protection unknown for %s; skipping", bot, exc_info=True)
            return True


__all__ = ["COORDINATOR_CAPABILITY", "ChainChecker", "RELEASE_SETTING", "RESTART_SETTING",
           "block_card", "patch_card", "post_activity"]
