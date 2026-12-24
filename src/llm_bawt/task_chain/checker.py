"""The app-side chain-check pass (TASK-2700).

One pass, under a session advisory lock so only one app process runs it:

1. Expired holds queue a check of their card; so do settled approvals (the
   requester's wait is over) and deliveries dropped without a turn. Succeeded
   release and restart operations are recorded as events.
2. Due checks (one per ended turn) name the cards to judge: every open card
   of the bot whose turn ended, the card that turn worked on, and every card
   with an open break.
3. Each card is judged against :func:`.evidence.gather`. A card with a next
   event resolves its open break. A card whose owner is still busy, or with a
   turn running on it, waits for that turn's end. Otherwise the chain is
   broken: the first time its owner is woken; if the owner was already woken
   and is idle again, one coordinator is told, once. A card whose owner has no
   working model (its server is off or too slow) is marked BLOCKED for the
   user instead: a notice would only go to the bot that can't answer.
4. Each unprocessed release or restart event wakes the owner of every card
   WAITING on that kind of event.

Every notice is a durable system delivery with an idempotency key derived
from the break or event row, so a crash mid-pass resends nothing. Each break,
escalation, restore and event wake is also written to the card's activity.
"""
from __future__ import annotations

import fnmatch
import json
import logging
import os
from collections.abc import Callable
from typing import Any

from sqlalchemy import text

from ..bot_identities import SYSTEM_BOT_ID
from ..bot_tags.vocabulary import BehaviorTag
from ..message_authorship import AuthorReference
from ..prompt_text import prompt_text
from ..service.model_failure import failure_in
from ..turn_task import normalize_task_ref, resolve_turn_tasks
from . import prompts
from .evidence import ESCALATION_KIND, EVENT_KIND, OWNER_KIND, gather
from .rules import card_key, card_refs, is_checked, missing, next_event, owner, running
from .schema import EPOCH_EVENT, ensure_schema

logger = logging.getLogger(__name__)

#: The role capability whose holders receive escalations (as for the fleet line).
COORDINATOR_CAPABILITY = "coordinate"
RELEASE_SETTING = "task_chain_release_operations"
RESTART_SETTING = "task_chain_restart_operations"
LOCK_KEY = "llm_bawt.task_chain"
CHECK_BATCH = 500
#: Only ops jobs that finished this recently become events.
EVENT_WINDOW_HOURS = 24
BOARD_TIMEOUT_SECONDS = 10.0
#: BawtHub verifies a bearer-only call as a caller only with sign-in sessions
#: on; naming the checker as a cron job verifies it either way.
ACTIVITY_CALLER_HEADER = "X-Agent-Cron"
ACTIVITY_CALLER = "task-chain"

_COORDINATORS = text("""
    SELECT DISTINCT t.bot_slug FROM bot_profile_tags t
    JOIN bot_tag_catalog c ON c.slug = t.tag_slug AND c.kind = 'role'
    WHERE c.capabilities @> jsonb_build_array(CAST(:capability AS text))
      AND NOT EXISTS (SELECT 1 FROM bot_profile_tags p
                      WHERE p.bot_slug = t.bot_slug AND p.tag_slug = :private)
    ORDER BY t.bot_slug
""")

#: Seconds after an approval resolves before its requester is re-checked, so
#: the result delivery it queues is already visible (and the bot counts busy).
APPROVAL_SETTLE_SECONDS = 60
#: Check rows that stand for something other than an ended turn.
SYNTHETIC_CHECK_PREFIXES = ("hold-expired:", "approval:", "dropped:")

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
    SELECT j.id, j.operation_slug, j.finished_at FROM ops_jobs j
    WHERE j.state = 'succeeded'
      AND j.finished_at > now() - make_interval(hours => :hours)
      AND j.finished_at > (SELECT e.created_at FROM task_chain_events e WHERE e.id = :epoch)
      AND NOT EXISTS (SELECT 1 FROM task_chain_events e WHERE e.id = 'ops:' || j.id)
    ORDER BY j.finished_at
""")


# -- BawtHub task API ------------------------------------------------------------

def _task_api() -> str:
    from ..utils.config import DEFAULT_TASK_API_URL

    return os.getenv("LLM_BAWT_TASK_API_URL", DEFAULT_TASK_API_URL)


def fetch_board() -> list[dict]:
    """Every open row on the board, fresh (no cache: a card may have just changed)."""
    import httpx

    from ..bawthub_auth import service_auth

    resp = httpx.get(f"{_task_api()}/api/tasks/board",
                     params={"view": "status", "rows": "active", "updated": "all"},
                     auth=service_auth(), timeout=BOARD_TIMEOUT_SECONDS)
    resp.raise_for_status()
    return [row for lane in resp.json().get("lanes") or [] for row in lane.get("rows") or []
            if isinstance(row, dict)]


def post_activity(task_ref: str, kind: str, meta: dict[str, Any]) -> None:
    """Record ``kind`` on the card's activity. Never raises: the notice already went."""
    import httpx

    from ..bawthub_auth import service_auth

    try:
        resp = httpx.post(f"{_task_api()}/api/tasks/tasks/{task_ref}/activity",
                          json={"type": kind, "meta": meta}, auth=service_auth(),
                          headers={ACTIVITY_CALLER_HEADER: ACTIVITY_CALLER},
                          timeout=BOARD_TIMEOUT_SECONDS)
        resp.raise_for_status()
    except Exception:  # noqa: BLE001
        logger.warning("chain check activity %s on %s not recorded", kind, task_ref, exc_info=True)


def block_card(task_ref: str, reason: str) -> None:
    """Mark the card BLOCKED, which shows ``reason`` as what the user must do."""
    import httpx

    from ..bawthub_auth import service_auth

    resp = httpx.patch(f"{_task_api()}/api/tasks/tasks/{task_ref}",
                       json={"status": "BLOCKED", "blockedReason": reason}, auth=service_auth(),
                       headers={ACTIVITY_CALLER_HEADER: ACTIVITY_CALLER},
                       timeout=BOARD_TIMEOUT_SECONDS)
    resp.raise_for_status()


# -- the pass ----------------------------------------------------------------------

class ChainChecker:
    def __init__(self, engine, deliveries, *, on_enqueued=None,
                 settings: Callable[[], dict[str, Any]] | None = None,
                 board: Callable[[], list[dict]] = fetch_board,
                 activity: Callable[[str, str, dict], None] = post_activity,
                 block: Callable[[str, str], None] = block_card,
                 protected: Callable[[str], bool] | None = None):
        self.engine = engine
        self.deliveries = deliveries
        self.on_enqueued = on_enqueued
        self.settings = settings or (lambda: {})
        self.board = board
        self.activity = activity
        self.block = block
        self.protected = protected or self._protected

    # -- entry ---------------------------------------------------------------------

    def run_pass(self) -> dict[str, Any]:
        """One pass; returns what it did. Skips when another process holds the lock."""
        ensure_schema(self.engine)
        with self.engine.connect() as lock:
            if not lock.execute(text("SELECT pg_try_advisory_lock(hashtext(:k))"), {"k": LOCK_KEY}).scalar():
                return {"skipped": "locked"}
            lock.commit()
            try:
                return self._pass()
            finally:
                lock.execute(text("SELECT pg_advisory_unlock(hashtext(:k))"), {"k": LOCK_KEY})
                lock.commit()

    def next_deadline_seconds(self) -> float | None:
        """Seconds until the earliest live hold expires, if any."""
        with self.engine.connect() as conn:
            value = conn.execute(text(
                "SELECT EXTRACT(EPOCH FROM min(expires_at) - now()) FROM task_chain_holds"
                " WHERE released_at IS NULL AND expiry_checked_at IS NULL")).scalar()
        return None if value is None else max(0.0, float(value))

    def _pass(self) -> dict[str, Any]:
        self._expire_holds()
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
        if not checks and not events and not breaks:
            return {"checks": 0}
        board = self.board()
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
                judged[key] = self._judge(card, evidence, breaks.get(key))
            except Exception:  # one bad card (say, an owner that can't be messaged) can't stall the rest
                logger.exception("chain check of %s failed; judged again on its next check", key)
                judged[key] = "error"
        woken = [self._fire_event(event, board) for event in events]
        if checks:
            with self.engine.begin() as conn:
                conn.execute(text("UPDATE task_chain_checks SET processed_at = now()"
                                  " WHERE id = ANY(:ids)"), {"ids": [c["id"] for c in checks]})
        return {"checks": len(checks), "judged": judged, "events": woken}

    # -- judging ---------------------------------------------------------------------

    def _judge(self, card: dict, evidence, brk: dict | None) -> str:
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
            self._escalate(card, brk, evidence)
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
        return {"task": card_key(card), "title": card.get("title"), "status": card.get("status"),
                "waiting_on": card.get("waitingOn"), "waiting_reason": card.get("waitingReason"),
                "owner": brk["bot_id"], "missing": brk.get("missing"), "break_id": brk["id"]}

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

    def _escalate(self, card: dict, brk: dict, evidence) -> None:
        target = self._coordinator(brk["bot_id"], evidence)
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

    def _coordinator(self, owner_bot: str, evidence) -> str | None:
        """One coordinate-capable bot other than the owner, idle ones first."""
        with self.engine.connect() as conn:
            holders = [b for b in conn.execute(_COORDINATORS, {
                "capability": COORDINATOR_CAPABILITY, "private": BehaviorTag.PRIVATE.value}).scalars()
                if b != owner_bot and not self.protected(b)]
        idle = [b for b in holders if b not in evidence.busy_bots]
        return (idle or holders or [None])[0]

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
                kind = ("release" if any(fnmatch.fnmatchcase(slug, p) for p in release)
                        else "restart" if any(fnmatch.fnmatchcase(slug, p) for p in restart) else None)
                if kind:
                    conn.execute(text(
                        "INSERT INTO task_chain_events (id, kind, note) VALUES (:id, :kind, :note)"
                        " ON CONFLICT DO NOTHING"),
                        {"id": f"ops:{job['id']}", "kind": kind, "note": f"ops job {job['id']} {slug} succeeded"})

    def _fire_event(self, event: dict, board: list[dict]) -> dict[str, Any]:
        kind = str(event["kind"]).upper()
        woken = []
        for card in board:
            bot = owner(card)
            if (card.get("status") != "WAITING" or str(card.get("waitingOn") or "").upper() != kind
                    or card.get("archivedAt") or bot is None or self.protected(bot)):
                continue
            key = card_key(card)
            facts = {"event": {"id": event["id"], "kind": event["kind"], "note": event.get("note")},
                     "task": key, "title": card.get("title"), "waiting_on": card.get("waitingOn"),
                     "waiting_reason": card.get("waitingReason")}
            try:
                record = self._send(bot, prompts.EVENT_KEY, facts, key,
                                    key=f"task-chain-event:{event['id']}:{key}", kind=EVENT_KIND)
            except Exception:
                logger.exception("chain event %s: waking %s for %s failed", event["id"], bot, key)
                continue
            self.activity(key, "task_chain.event_wake", {"event": event["id"], "kind": event["kind"],
                                                          "owner": bot, "delivery_id": record.id})
            woken.append(key)
        with self.engine.begin() as conn:
            conn.execute(text("UPDATE task_chain_events SET processed_at = now() WHERE id = :id"),
                         {"id": event["id"]})
        return {"event": event["id"], "woken": woken}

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

    def _expire_holds(self) -> None:
        with self.engine.begin() as conn:
            for hold in conn.execute(text(
                "UPDATE task_chain_holds SET expiry_checked_at = now()"
                " WHERE released_at IS NULL AND expiry_checked_at IS NULL AND expires_at <= now()"
                " RETURNING id, task_ref, bot_id")).mappings().all():
                conn.execute(text(
                    "INSERT INTO task_chain_checks (turn_id, bot_id, task_ref) VALUES (:t, :b, :r)"
                    " ON CONFLICT (turn_id) DO NOTHING"),
                    {"t": f"hold-expired:{hold['id']}", "b": hold["bot_id"] or "*", "r": hold["task_ref"]})

    # -- sends ---------------------------------------------------------------------------

    def _send(self, bot_id: str, prompt_key: str, facts: dict[str, Any], task_ref: str | None,
              *, key: str, kind: str):
        message = (prompt_text(prompt_key, bot_id) + "\n"
                   + json.dumps(facts, ensure_ascii=False, sort_keys=True, default=str))
        record, duplicate = self.deliveries.enqueue(
            sender_bot_id=SYSTEM_BOT_ID, target_bot_id=bot_id, message=message,
            author=AuthorReference.bot(SYSTEM_BOT_ID), idempotency_key=key, message_kind=kind,
            task_id=task_ref, on_gate="hold",  # a system notice: held behind a gate, never refused
            metadata={"task_chain": {"kind": kind}},
            payload={
                "bot_id": bot_id, "user": None, "session_id": None,
                "messages": [{"role": "user", "content": message}],
                "prefer_steer": False, "reply_mode": "async",
                "augment_memory": False, "stream": True,
            },
        )
        if self.on_enqueued is not None:
            try:
                self.on_enqueued(record, duplicate)
            except Exception:  # the row is durable; the dispatcher sweep still finds it
                logger.exception("chain notice announce failed for %s", bot_id)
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
           "block_card", "fetch_board", "post_activity"]
