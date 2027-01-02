"""Automatic messages from BawtHub itself to a bot (TASK-3991).

:func:`send_system_notice` is the one way to queue one. It is authored by
``system``, held (never refused) by a live gate, and sent once per ``key``: a
second call with the same key returns the first row.

:class:`NoticePump` is the base of the leader's jobs that turn finished rows
into notices: one transaction per row, and a row whose transaction fails backs
off, so it neither retries on every pass nor keeps newer rows waiting.
"""
from __future__ import annotations

import json
import logging
import math
import time
import traceback
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from ..bot_identities import SYSTEM_BOT_ID
from .record import DeliveryRecord
from .steer_only import STEER_ONLY_KEY
from ..utils.db import is_postgresql

log = logging.getLogger(__name__)

#: A follow-up the bot's second model runs after its first ran out of quota.
QUOTA_FALLBACK_KIND = "QUOTA_FALLBACK"

#: ``(record, duplicate)``: tell the dispatcher about a committed notice.
Announce = Callable[[DeliveryRecord, bool], None]


def send_system_notice(
    store: Any, bot_id: str, message: str, *, key: str, kind: str, user: str | None,
    metadata: Mapping[str, Any], session_id: str | None = None, task_id: str | None = None,
    project_id: str | None = None, prefer_steer: bool = False, steer_only: bool = False,
    augment_memory: bool = False, connection: Any = None, announce: Announce | None = None,
) -> tuple[DeliveryRecord, bool]:
    """Queue ``message`` for ``bot_id`` once per ``key``; the row, and whether it already existed.

    Without ``session_id`` the notice runs in the bot's current conversation. Pin
    one only when the notice continues that exact thread: ``/new`` or a reset may
    have archived it since. With ``connection`` the notice joins the caller's
    transaction, and the caller announces it after committing.
    """
    if connection is not None and announce is not None:
        raise ValueError("a notice in the caller's transaction is announced after the commit")
    payload = {
        "bot_id": bot_id, "user": user, "session_id": session_id,
        "messages": [{"role": "user", "content": message}],
        "prefer_steer": prefer_steer or steer_only, "reply_mode": "async",
        "augment_memory": augment_memory, "stream": True,
    }
    if steer_only:
        payload[STEER_ONLY_KEY] = True
    record, duplicate = store.enqueue(
        sender_bot_id=SYSTEM_BOT_ID, target_bot_id=bot_id, message=message,
        idempotency_key=key, message_kind=kind, project_id=project_id, task_id=task_id,
        on_gate="hold", metadata=dict(metadata), payload=payload, connection=connection,
    )
    if announce is not None:
        try:
            announce(record, duplicate)
        except Exception:  # the row is durable; the dispatcher sweep still finds it
            log.exception("%s notice %s could not be announced", kind, record.id)
    return record, duplicate


def announcer(dispatcher: Any) -> Announce:
    """Announce a new row through ``dispatcher``; only wake it for a duplicate."""
    def announce(record: DeliveryRecord, duplicate: bool) -> None:
        if duplicate:
            dispatcher.wake(record.target_bot_id)
        else:
            dispatcher.announce_admitted(record)
    return announce


def with_facts(text: str, facts: Mapping[str, Any]) -> str:
    """``text`` followed by ``facts`` as one line of JSON."""
    return text + "\n" + json.dumps(facts, ensure_ascii=False, sort_keys=True, default=str)


BATCH_SIZE = 20
RETRY_BASE_S = 30.0
RETRY_MAX_S = 900.0
# Doublings that reach RETRY_MAX_S; the exponent saturates here, so a row that
# fails for days never overflows the float.
_MAX_DOUBLINGS = math.ceil(math.log2(RETRY_MAX_S / RETRY_BASE_S))
NOTIFY, REPORT, OFF = "notify", "report", "off"
MODES = (NOTIFY, REPORT, OFF)


@dataclass
class PassResult:
    """``skipped`` rows were decided without a notice."""

    notified: list[DeliveryRecord] = field(default_factory=list)
    skipped: int = 0
    errors: int = 0


class NoticePump:
    """One bounded pass at a time over the rows that may need a notice."""

    label = "notices"
    #: The global setting holding ``notify``, ``report`` or ``off``; None always notifies.
    mode_setting: str | None = None

    def __init__(self, store: Any, *, batch_size: int = BATCH_SIZE,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.store = store
        self.batch_size = batch_size
        self._clock = clock
        self._last_report: int | None = None
        # row key -> (consecutive failures, retry not before), on ``clock``.
        self._backoff: dict[str, tuple[int, float]] = {}

    @property
    def engine(self):
        return self.store.engine

    def pending(self) -> int:
        """How many rows a ``notify`` pass would decide on. Read-only."""
        raise NotImplementedError

    def decide_rows(self, result: PassResult) -> None:
        """Read the candidates and :meth:`attempt` each one."""
        raise NotImplementedError

    def mode(self) -> str:
        from ..runtime_setting_resolution import resolve_global_runtime_setting

        if self.mode_setting is None:
            return NOTIFY
        try:
            value = resolve_global_runtime_setting(self.store.config, self.mode_setting)
        except Exception:
            log.exception("Unreadable %s; %s report only this pass", self.mode_setting, self.label)
            return REPORT
        mode = str(value or NOTIFY).strip().lower()
        if mode not in MODES:
            log.warning("Unknown %s %r; %s report only", self.mode_setting, mode, self.label)
            return REPORT
        return mode

    def run_pass(self) -> PassResult:
        """One bounded pass; the notices it enqueued (the caller announces them)."""
        result = PassResult()
        if not is_postgresql(self.engine):
            return result
        mode = self.mode()
        if mode == REPORT:
            pending = self.pending()
            if pending != self._last_report:
                log.info("%s (report only): %d pending", self.label, pending)
                self._last_report = pending
        elif mode == NOTIFY:
            self.decide_rows(result)
            if result.notified or result.skipped or result.errors:
                log.info("%s: %d notified, %d skipped, %d errors", self.label,
                         len(result.notified), result.skipped, result.errors)
        return result

    def backing_off(self) -> list[str]:
        """The row keys a candidate read must leave out for now."""
        now = self._clock()
        return sorted(key for key, (_, retry_at) in self._backoff.items() if retry_at > now)

    def attempt(self, result: PassResult, key: str,
                decide: Callable[..., DeliveryRecord | bool], *args: Any) -> None:
        """Run ``decide`` for one row and count what it did.

        It owns one transaction and returns the notice it enqueued, True when it
        decided the row without one, or False when there was nothing to decide.
        """
        try:
            outcome = decide(*args)
        except Exception as exc:  # rolled back whole: retried after its backoff
            delay = self._defer(key)
            # Where it failed, never the exception's text: a database error
            # quotes the message it was about to store.
            log.warning("%s: %s failed with %s; retrying in %.0fs\n%s", self.label, key,
                        type(exc).__name__, delay, "".join(traceback.format_tb(exc.__traceback__)))
            result.errors += 1
            return
        self._backoff.pop(key, None)
        if isinstance(outcome, DeliveryRecord):
            result.notified.append(outcome)
        elif outcome:
            result.skipped += 1

    def _defer(self, key: str) -> float:
        failures = self._backoff.get(key, (0, 0.0))[0] + 1
        delay = min(RETRY_MAX_S, RETRY_BASE_S * 2 ** min(failures - 1, _MAX_DOUBLINGS))
        self._backoff[key] = (failures, self._clock() + delay)
        return delay
