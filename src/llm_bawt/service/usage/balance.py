"""Prepaid API balances: one anchor/counter row per provider plus a per-turn ledger.

Every pay-per-token usage adapter declares ``balance_mode``:

* ``"anchor"``: the user enters "$X left as of now". ``remaining = anchor_usd -
  spent_usd`` is one row read, never a scan or a cache.
* ``"provider"``: the provider's own balance API is authoritative. Turns are
  still ledgered (for spend detail), but nothing is counted down locally.

``spent_usd`` moves only inside the transaction that ends a turn
(``record_turn_charge``, from ``turn_terminal_effects``). The ledger holds the cost already charged for
each turn, so a replayed finalize changes nothing and a revised cost charges
only the difference. Only turns created after ``anchor_at`` whose usage carries
a frozen ``access_path`` count: a model alias is catalog intent, not proof of
the credential used. Charges and anchor writes serialize on one per-provider
transaction lock.

A counted turn with no recorded cost is never charged a guess. It increments
``unpriced_turns``, which the balance carries so readers show the remainder as
an estimate with that many uncounted turns (TASK-1821). Either the model has no
known rate, or the turn was interrupted: its usage then covers only the last
model iteration, so pricing it would understate the cost.
"""

from __future__ import annotations

import contextlib
import json
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from sqlalchemy import text

from . import credits as dated
from .canonical import UsageBalance, UsageCredit, UsageSpendDay

logger = logging.getLogger(__name__)

BALANCE_ANCHOR = "anchor"
BALANCE_PROVIDER = "provider"
_CENT_FRACTION = Decimal("0.00000001")  # NUMERIC(18,8): compare at stored precision
SOURCE_CHAT = "chat"
SOURCE_MAINTENANCE = "maintenance"
#: Ends the ledger ID of what a turn cost before it moved to the bot's fallback route (TASK-4798).
#: Readers find the turn as the part before "#", which no other ID contains.
EARLIER_ENTRY = "#earlier"


def balance_adapter_for_path(key: Any):
    """The balance-capable usage adapter that owns an access path, or None."""
    from . import usage_adapter_for_access_path

    adapter = usage_adapter_for_access_path(key if isinstance(key, str) else None)
    return adapter if adapter is not None and adapter.balance_mode else None


def _usage(raw: Any) -> dict | None:
    if isinstance(raw, dict):
        return raw
    try:
        parsed = json.loads(raw) if raw else None
    except (TypeError, ValueError):
        return None
    return parsed if isinstance(parsed, dict) else None


def _frozen_path(usage: dict | None) -> str | None:
    frozen = usage.get("access_path") if usage else None
    key = frozen.get("key") if isinstance(frozen, dict) else None
    return key if isinstance(key, str) and key else None


def _cost(usage: dict) -> Decimal | None:
    # Legacy rows are still bounded by their frozen, metered access-path adapter.
    # New explicitly non-billed amounts must never enter the spend ledger.
    if usage.get("cost_kind") not in (None, "billed"):
        return None
    raw = usage.get("total_cost_usd")
    if isinstance(raw, bool) or raw is None:
        return None
    try:
        cost = Decimal(str(raw))
    except (InvalidOperation, TypeError, ValueError):
        return None
    return cost.quantize(_CENT_FRACTION) if cost.is_finite() and cost >= 0 else None


def _upsert_ledger(conn, *, turn_id: str, provider: str, path: str,
                   created_at: datetime, cost: Decimal | None,
                   source: str = SOURCE_CHAT, usage_json: str | None = None) -> None:
    conn.execute(text("""
        INSERT INTO api_balance_ledger
            (turn_id, provider, access_path_key, turn_created_at, cost_usd, updated_at, source, usage_json)
        VALUES (:turn, :provider, :path, :created, :cost, :now, :source, :usage)
        ON CONFLICT (turn_id) DO UPDATE SET cost_usd = EXCLUDED.cost_usd, updated_at = EXCLUDED.updated_at
    """), {"turn": turn_id, "provider": provider, "path": path, "created": created_at,
           "cost": cost, "now": datetime.now(timezone.utc), "source": source, "usage": usage_json})


def _lock_provider(conn, provider: str) -> None:
    """Serialize a provider's charges with its anchor writes until commit.

    A row lock cannot do this: before the first anchor commits there is no row
    to lock, so a charge would miss an anchor whose ``anchor_at`` precedes it.
    """
    if conn.dialect.name == "postgresql":
        conn.execute(text("SELECT pg_advisory_xact_lock(hashtext(:k))"), {"k": f"api_balance:{provider}"})


def record_turn_charge(conn, *, turn_id: str, created_at: datetime, token_usage_json: Any) -> None:
    """Ledger a terminal turn's cost and move its provider's counter by the change.

    Runs inside the caller's turn-log transaction, which holds the turn row
    lock, so the prior-cost read cannot race another finalize of this turn.
    """
    if conn.dialect.name != "postgresql":
        return
    from ..route_switch import earlier_part

    usage = _usage(token_usage_json)
    entries = [(turn_id, usage, None)]
    if (before := earlier_part(usage)) is not None:
        # The turn's row can name only the model that finished it, so this entry names its own.
        model = (before.get("ref") or "").partition("@")[0]
        entries.append((turn_id + EARLIER_ENTRY, before, json.dumps({"model": model})))
    found = [(adapter, path, *entry) for entry in entries
             if (adapter := balance_adapter_for_path(path := _frozen_path(entry[1]))) is not None]
    # Each charge locks its provider: always in the same order, so two turns can't deadlock.
    for adapter, path, entry_id, part, facts in sorted(found, key=lambda item: item[0].provider):
        charge_ledger_entry(conn, entry_id=entry_id, adapter=adapter, path=path,
                            created_at=created_at, cost=_cost(part), usage_json=facts)


def charge_ledger_entry(conn, *, entry_id: str, adapter: Any, path: str, created_at: datetime,
                        cost: Decimal | None, source: str = SOURCE_CHAT,
                        usage_json: str | None = None) -> None:
    """Ledger one billed call and move its provider's counter by the change.

    The one charge path for chat turns and background calls. ``entry_id`` is the
    idempotency key: replaying the same entry charges nothing, and a revised
    cost charges only the difference. The caller's transaction serializes
    concurrent writes of the same entry (turn row lock, or a unique id).
    """
    provider = adapter.provider
    turn_id = entry_id

    def prior_row():
        return conn.execute(text("SELECT cost_usd FROM api_balance_ledger WHERE turn_id=:t"),
                            {"t": turn_id}).first()

    prior = prior_row()
    if prior is not None and prior.cost_usd == cost:
        return  # replayed finalize: already charged exactly this, so take no lock
    # Take the provider lock before the ledger row (anchor writes and repair
    # take it first too), then re-read: a repair may have ledgered this turn.
    _lock_provider(conn, provider)
    counted = adapter.balance_mode == BALANCE_ANCHOR and conn.execute(text(
        "SELECT 1 FROM api_balances WHERE provider=:p AND anchor_at < :created"
    ), {"p": provider, "created": created_at}).first() is not None
    prior = prior_row()
    if prior is not None and prior.cost_usd == cost:
        return
    _upsert_ledger(conn, turn_id=turn_id, provider=provider, path=path, created_at=created_at, cost=cost,
                   source=source, usage_json=usage_json)
    if not counted:
        return
    prior_cost = prior.cost_usd if prior is not None else None
    was_unpriced = prior is not None and prior_cost is None
    conn.execute(text("""
        UPDATE api_balances
        SET spent_usd = spent_usd + :delta, unpriced_turns = unpriced_turns + :unpriced, updated_at = :now
        WHERE provider = :p
    """), {"p": provider, "delta": (cost or Decimal(0)) - (prior_cost or Decimal(0)),
           "unpriced": int(cost is None) - int(was_unpriced), "now": datetime.now(timezone.utc)})


def _recount(conn, provider: str) -> None:
    conn.execute(text("""
        UPDATE api_balances b SET
            spent_usd = COALESCE((SELECT SUM(l.cost_usd) FROM api_balance_ledger l
                                  WHERE l.provider = b.provider AND l.turn_created_at > b.anchor_at), 0),
            unpriced_turns = (SELECT COUNT(*) FROM api_balance_ledger l
                              WHERE l.provider = b.provider AND l.turn_created_at > b.anchor_at
                                AND l.cost_usd IS NULL),
            updated_at = :now
        WHERE b.provider = :p
    """), {"p": provider, "now": datetime.now(timezone.utc)})


@dataclass(frozen=True)
class BalanceRow:
    provider: str
    anchor_usd: Decimal
    anchor_at: datetime
    spent_usd: Decimal
    unpriced_turns: int
    updated_at: datetime
    credits: tuple[dated.Credit, ...] | None = None  # None: one amount, no date
    # Spending before each credit that already expired, by its ``expires_at``.
    spent_by: dict[int, Decimal] = field(default_factory=dict)

    @property
    def version(self) -> str:
        """Names this balance until someone changes it.

        Counted spending isn't part of it: turns move that all the time.
        """
        ends = ",".join(str(credit.expires_at) for credit in _parts(self))
        return f"{self.anchor_at.astimezone(timezone.utc).isoformat()}/{ends}"


class BalanceChanged(Exception):
    """The balance is no longer the one an edit started from."""


def _parts(row: BalanceRow) -> tuple[dated.Credit, ...]:
    return row.credits or (dated.Credit(row.anchor_usd, None),)


def _still(row: BalanceRow | None, expected: str) -> BalanceRow:
    if row is None or row.version != expected:
        raise BalanceChanged
    return row


class ApiBalanceStore:
    """Reads and writes the per-provider anchor/counter rows."""

    def __init__(self, engine) -> None:
        if engine is None:
            raise RuntimeError("balance database unavailable")
        self.engine = engine

    @staticmethod
    def load(conn, provider: str) -> BalanceRow | None:
        """The row as ``conn`` sees it, with the spending each expired credit absorbed."""
        row = conn.execute(text(
            "SELECT provider, anchor_usd, anchor_at, spent_usd, unpriced_turns, updated_at, credits"
            " FROM api_balances WHERE provider=:p"
        ), {"p": provider}).first()
        if row is None:
            return None
        *fields, raw = row
        credits = dated.from_json(raw)
        now = datetime.now(timezone.utc)
        spent_by = {credit.expires_at: conn.execute(text("""
            SELECT COALESCE(SUM(cost_usd), 0) FROM api_balance_ledger
            WHERE provider = :p AND turn_created_at > :since AND turn_created_at < :until
        """), {"p": provider, "since": row.anchor_at,
               "until": datetime.fromtimestamp(credit.expires_at, timezone.utc)}).scalar_one()
            for credit in credits or () if credit.expired(now)}
        return BalanceRow(*fields, credits=credits, spent_by=spent_by)

    def read(self, provider: str) -> BalanceRow | None:
        with self.engine.connect() as conn:
            return self.load(conn, provider)

    def confirm_absent(self, provider: str, *, connection=None) -> tuple[BalanceRow | None, float]:
        """Re-read a missing row under the write lock: (row, unix time that orders it).

        Every write stamps its time under this lock, so a balance set after this
        read always carries a later time, and a clear before it an earlier one.
        """
        with self._writing(connection) as conn:
            _lock_provider(conn, provider)
            row = self.load(conn, provider)
            if row is not None:
                return row, row.updated_at.timestamp()
            return None, time.time()

    def _writing(self, connection):
        """The caller's transaction, or one of our own."""
        return contextlib.nullcontext(connection) if connection is not None else self.engine.begin()

    def set_anchor(self, provider: str, amount: Decimal, credits: Sequence[dated.Credit] | None = None,
                   *, expected: str | None = None, connection=None) -> BalanceRow:
        """Anchor = amount as of now (app clock, like turn created_at); counter restarts.

        ``credits`` are the dated parts ``amount`` is made of. Raises
        :class:`BalanceChanged` when ``expected`` is given and isn't its version now.

        The recount charges any turn created after ``anchor_at`` that finished
        while this write waited for the provider lock.
        """
        with self._writing(connection) as conn:
            _lock_provider(conn, provider)
            if expected is not None:
                _still(self.load(conn, provider), expected)
            now = datetime.now(timezone.utc)
            conn.execute(text("""
                INSERT INTO api_balances (provider, anchor_usd, anchor_at, spent_usd, unpriced_turns, updated_at, credits)
                VALUES (:p, :amount, :now, 0, 0, :now, CAST(:credits AS JSONB))
                ON CONFLICT (provider) DO UPDATE SET anchor_usd = EXCLUDED.anchor_usd,
                    anchor_at = EXCLUDED.anchor_at, spent_usd = 0, unpriced_turns = 0,
                    updated_at = EXCLUDED.updated_at, credits = EXCLUDED.credits
            """), {"p": provider, "amount": amount, "now": now,
                   "credits": json.dumps(dated.to_json(credits)) if credits else None})
            _recount(conn, provider)
            return self.load(conn, provider)

    def set_expiries(self, provider: str, expiries: Sequence[int | None],
                     expected: str) -> BalanceRow:
        """Change only when each credit ends; amounts and counted spending stay.

        ``expiries`` follow the stored order. Raises :class:`BalanceChanged`
        when ``expected`` isn't its version now.
        """
        with self.engine.begin() as conn:
            _lock_provider(conn, provider)
            row = _still(self.load(conn, provider), expected)
            if len(expiries) != len(_parts(row)):
                raise BalanceChanged
            changed = [dated.Credit(c.amount_usd, end) for c, end in zip(_parts(row), expiries, strict=True)]
            conn.execute(text("UPDATE api_balances SET credits = CAST(:credits AS JSONB), updated_at = :now"
                              " WHERE provider = :p"),
                         {"p": provider, "credits": json.dumps(dated.to_json(changed)),
                          "now": datetime.now(timezone.utc)})
            return self.load(conn, provider)

    def clear(self, provider: str, *, connection=None) -> bool:
        with self._writing(connection) as conn:
            _lock_provider(conn, provider)
            return conn.execute(text("DELETE FROM api_balances WHERE provider=:p"),
                                {"p": provider}).rowcount > 0

    def recount(self, provider: str) -> BalanceRow | None:
        """Refresh an anchor from the ledger, including provider-reported periods."""
        with self.engine.begin() as conn:
            _lock_provider(conn, provider)
            _recount(conn, provider)
            return self.load(conn, provider)

    def spend(self, provider: str, *, since: datetime, starts: tuple[datetime, ...]) -> tuple[Decimal, ...]:
        """Ledgered cost after ``since`` within each window start (indexed, no turn-log scan)."""
        sums = ", ".join(
            f"COALESCE(SUM(cost_usd) FILTER (WHERE turn_created_at >= :s{i}), 0)" for i in range(len(starts)))
        params: dict[str, Any] = {f"s{i}": start for i, start in enumerate(starts)}
        params.update({"p": provider, "since": since, "floor": min(starts)})
        with self.engine.connect() as conn:
            row = conn.execute(text(f"""
                SELECT {sums} FROM api_balance_ledger
                WHERE provider = :p AND turn_created_at > :since AND turn_created_at >= :floor
            """), params).one()
        return tuple(Decimal(value) for value in row)

    def daily_spend(self, provider: str, *, since: datetime, start: datetime) -> list[UsageSpendDay]:
        """Ledgered cost per UTC day from ``start``, chat vs maintenance (indexed scan)."""
        with self.engine.connect() as conn:
            rows = conn.execute(text("""
                SELECT to_char(turn_created_at AT TIME ZONE 'UTC', 'YYYY-MM-DD') AS day,
                       COALESCE(SUM(cost_usd) FILTER (WHERE source = :maint), 0) AS maint,
                       COALESCE(SUM(cost_usd) FILTER (WHERE source <> :maint), 0) AS chat,
                       COUNT(*) FILTER (WHERE cost_usd IS NULL) AS unpriced
                FROM api_balance_ledger
                WHERE provider = :p AND turn_created_at > :since AND turn_created_at >= :start
                GROUP BY 1 ORDER BY 1
            """), {"p": provider, "since": since, "start": start, "maint": SOURCE_MAINTENANCE}).all()
        return [UsageSpendDay(date=day, chat_usd=float(chat), maintenance_usd=float(maint),
                              unpriced_calls=int(unpriced)) for day, maint, chat, unpriced in rows]


def anchored_balance(row: BalanceRow | None, connected_at: datetime | None) -> tuple[UsageBalance | None, str | None]:
    """The canonical balance for an anchor row, or (None, reason) when it can't be trusted."""
    if row is None:
        return None, None
    if connected_at is not None and row.anchor_at < connected_at:
        # A replaced key may bill another account: never keep counting silently.
        return None, "API key changed after the balance was set; set the balance again"
    # Unpriced turns degrade the balance to an estimate, never void it: a turn
    # cut off before its cost arrived must not blank the balance until re-entry.
    now = datetime.now(timezone.utc)
    credits = row.credits or ()
    # One that expired since the row was read absorbed everything spent until then.
    left, over = dated.remaining(
        credits, row.spent_usd, spent_by=lambda end: row.spent_by.get(end, row.spent_usd), now=now)
    total = sum(left) - over if credits else row.anchor_usd - row.spent_usd
    return UsageBalance(
        amount_usd=float(row.anchor_usd), remaining_usd=float(total),
        credits=[UsageCredit(amount_usd=float(c.amount_usd), remaining_usd=float(rest), expires_at=c.expires_at)
                 for c, rest in zip(credits, left, strict=True)],
        version=row.version,
        used_usd=float(row.spent_usd), as_of=int(row.anchor_at.timestamp()),
        source="bawt_recorded_estimate", updated_at=row.updated_at.timestamp(),
        unpriced_turns=int(row.unpriced_turns or 0),
    ), None


def balance_update_for_turn(engine, token_usage_json: Any, *, connection=None) -> dict | None:
    """``turn_complete.balance_update``: the one builder every producer calls.

    ``None`` means the turn's committed usage names no balance path, so it moved
    no balance. Never raises: a balance read that fails degrades to the
    ``refresh`` form instead of dropping turn_complete. Every finished turn on a
    reported path also asks for a ``provider_usage`` push (TASK-3179), which is
    how windows learn a provider-reported credit or new subscription windows.
    """
    from .usage_push import request_usage_push

    try:
        path = _frozen_path(_usage(token_usage_json))
        request_usage_push(path)
        adapter = balance_adapter_for_path(path)
    except Exception:
        logger.warning("balance_update skipped: usage lookup failed", exc_info=True)
        return None
    if adapter is None:
        return None
    update: dict[str, Any] = {"provider": adapter.provider, "access_path_key": path}
    refresh = {**update, "balance": None, "updated_at": time.time(), "refresh": True}
    if adapter.balance_mode == BALANCE_PROVIDER:
        return refresh  # only the provider knows what is left: the push carries it
    try:
        if connection is None:
            row = ApiBalanceStore(engine).read(adapter.provider)
        else:
            # A terminal snapshot is frozen in the charge's transaction. Read
            # that transaction's new counter, not a second connection's old one.
            row = ApiBalanceStore.load(connection, adapter.provider)
        if row is None:
            row, updated = ApiBalanceStore(engine).confirm_absent(adapter.provider, connection=connection)
        else:
            updated = row.updated_at.timestamp()
        balance, _reason = anchored_balance(row, adapter.credential_connected_at(connection))
    except Exception:
        logger.warning("balance_update read failed for %s; sending refresh", adapter.provider, exc_info=True)
        return refresh
    return {**update, "balance": balance.model_dump() if balance else None, "updated_at": updated}
