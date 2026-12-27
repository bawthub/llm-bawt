"""Dated credits: the one that ends first is spent first, and leftovers expire (TASK-4548)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal as D

import pytest
from fastapi import HTTPException

from llm_bawt.service.routes.usage import balance_credits
from llm_bawt.service.usage.balance import BalanceRow, anchored_balance
from llm_bawt.service.usage.credits import Credit, from_json, remaining, to_json

NOW = datetime(2030, 6, 10, tzinfo=timezone.utc)


def _at(days: float) -> int:
    return int((NOW + timedelta(days=days)).timestamp())


def _left(credits, spent, spent_by=None):
    left, over = remaining(credits, D(spent), spent_by=lambda end: D((spent_by or {})[end]), now=NOW)
    return [float(x) for x in left], float(over)


def test_the_credit_that_ends_first_is_spent_first_whatever_the_order():
    credits = [Credit(D(50), None), Credit(D(20), _at(30)), Credit(D(10), _at(5))]
    assert _left(credits, 0) == ([50, 20, 10], 0)
    assert _left(credits, 12) == ([50, 18, 0], 0)
    assert _left(credits, 45) == ([35, 0, 0], 0)
    assert _left(credits, 85) == ([0, 0, 0], 5)


def test_an_expired_credit_loses_what_was_unused_by_its_date():
    first, second = _at(-3), _at(20)
    credits = [Credit(D(40), first), Credit(D(100), second)]
    # $15 of it was used in time; the $5 spent later comes from the other credit.
    assert _left(credits, 20, {first: 15}) == ([0, 95], 0)
    # Spent past it before it ended: the rest came from the other credit too.
    assert _left(credits, 60, {first: 55}) == ([0, 80], 0)


def test_two_expired_credits_each_absorb_their_own_stretch():
    a, b = _at(-10), _at(-2)
    credits = [Credit(D(10), a), Credit(D(30), b), Credit(D(50), None)]
    assert _left(credits, 25, {a: 4, b: 20}) == ([0, 0, 45], 0)


def test_a_balance_reports_each_credit_and_the_next_date_with_money_left():
    soon, later = _soon(2), _soon(40)
    row = BalanceRow("p", D(130), datetime.now(timezone.utc) - timedelta(days=1), D(30), 0,
                     datetime.now(timezone.utc), (Credit(D(100), later), Credit(D(30), soon)))
    balance, _ = anchored_balance(row, None)
    assert [(c.remaining_usd, c.expires_at) for c in balance.credits] == [(100, later), (0, soon)]
    assert balance.remaining_usd == 100 and balance.next_expiry == later  # the spent one's date is not next


def _soon(days: float) -> int:
    return int((datetime.now(timezone.utc) + timedelta(days=days)).timestamp())


def test_a_balance_without_dates_is_one_amount():
    row = BalanceRow("p", D(10), NOW, D(12), 0, NOW)
    balance, _ = anchored_balance(row, None)
    assert balance.remaining_usd == -2 and balance.credits == [] and balance.next_expiry is None


def test_amounts_survive_storage_exactly():
    credits = (Credit(D("98.19"), _at(3)), Credit(D("0.1"), None))
    assert from_json(to_json(credits)) == credits and from_json(None) is None


@pytest.mark.parametrize("raw", [
    [], "x", [1], [{"amount_usd": 5, "expires_at": "2030-01-01"}], [{"amount_usd": 5, "expires_at": True}],
    [{"amount_usd": 5, "expires_at": -1}], [{"amount_usd": -5}], [{"amount_usd": 5}, {"expires_at": 5}],
])
def test_bad_credits_are_refused(raw):
    with pytest.raises(HTTPException) as refused:
        balance_credits(raw)
    assert refused.value.status_code == 400


def test_leaving_every_amount_out_changes_only_dates():
    assert balance_credits([{"expires_at": 5}, {"expires_at": None}]) == (None, [5, None])
    assert balance_credits([{"amount_usd": "5.5", "expires_at": 9}]) == ([D("5.5")], [9])
