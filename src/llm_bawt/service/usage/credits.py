"""What is left of each dated credit behind one API balance (TASK-4548).

Providers spend the credit that ends first, and what is unused on its last day
is gone. So a balance made of several credits is walked in expiry order: each
one absorbs the spending up to its date, and later ones pay for the rest.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal

ZERO = Decimal(0)


@dataclass(frozen=True)
class Credit:
    """One credit as it stood when the balance was set."""

    amount_usd: Decimal
    expires_at: int | None  # unix seconds; None never expires

    def expired(self, now: datetime) -> bool:
        return self.expires_at is not None and self.expires_at <= now.timestamp()


def from_json(raw: object) -> tuple[Credit, ...] | None:
    if not isinstance(raw, list):
        return None
    return tuple(Credit(Decimal(item["amount_usd"]), item.get("expires_at")) for item in raw)


def to_json(credits: Sequence[Credit]) -> list[dict]:
    return [{"amount_usd": str(c.amount_usd), "expires_at": c.expires_at} for c in credits]


def remaining(credits: Sequence[Credit], spent: Decimal, *, spent_by: Callable[[int], Decimal],
              now: datetime) -> tuple[list[Decimal], Decimal]:
    """(what is left of each credit, spending beyond all of them), in the given order.

    ``spent`` is everything since the balance was set and ``spent_by(t)`` the
    part of it before ``t``, asked only for credits that already expired.
    """
    left = [c.amount_usd for c in credits]
    order = sorted(range(len(credits)), key=lambda i: (credits[i].expires_at is None, credits[i].expires_at or 0))
    paid = over = ZERO

    def pay(total: Decimal, start: int) -> None:
        nonlocal paid, over
        due, paid = total - paid, total
        for i in order[start:]:
            take = min(left[i], due)
            left[i] -= take
            due -= take
        over += due

    for place, i in enumerate(order):
        if not credits[i].expired(now):
            break
        pay(max(spent_by(credits[i].expires_at), paid), place)
        left[i] = ZERO
    pay(max(spent, paid), 0)
    return left, over
