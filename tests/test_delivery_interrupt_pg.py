"""PostgreSQL tests for TASK-4895: the user's Interrupt now, sent to several bots at once."""
from __future__ import annotations

import uuid

import pytest

from llm_bawt.delivery import live_call_hold
from llm_bawt.delivery.preclaim import WAITING_FOR_TURN_END
from llm_bawt.message_authorship import AuthorReference
from tests.support.gates import _open, gated  # noqa: F401  (gated is a fixture)

pytestmark = [pytest.mark.usefixtures("private_app_pg"), pytest.mark.integration]


def _send(gated, bot, message, **payload):  # noqa: F811
    from llm_bawt.delivery.store import InterBotDeliveryStore

    deliveries = InterBotDeliveryStore(gated.store.config)
    record, _ = deliveries.enqueue(
        sender_bot_id="unknown", target_bot_id=bot, message=message, author=AuthorReference.user("operator"),
        payload={"messages": [{"role": "user", "content": message}], "bot_id": bot, "user": "operator",
                 "stream": True, **payload},
    )
    return deliveries, record


def _claim(deliveries, bot, caps=True):
    return deliveries.claim_next(bot, claim_owner="worker", steer_capable=caps)


def test_it_goes_into_the_running_turn_ahead_of_the_users_own_waiting_message(gated):  # noqa: F811
    bot = gated.bot()
    deliveries, waiting = _send(gated, bot, "after this", prefer_steer=False)
    _, stop = _send(gated, bot, "stop", interrupt=True)
    turn = _open(gated.store, bot)

    claimed = _claim(deliveries, bot)

    assert (claimed.id, claimed.status, claimed.target_turn_id) == (stop.id, "STEERING", turn)
    assert claimed.metadata["steer_interrupts"] is True
    assert deliveries.get(waiting.id).status == "QUEUED"


def test_a_run_that_cannot_be_interrupted_takes_it_at_its_next_step(gated):  # noqa: F811
    bot = gated.bot()
    deliveries, stop = _send(gated, bot, "stop", interrupt=True)
    _open(gated.store, bot)

    claimed = _claim(deliveries, bot, frozenset({"next"}))

    assert (claimed.id, claimed.status) == (stop.id, "STEERING")
    assert claimed.metadata["steer_interrupts"] is False


def test_a_run_that_takes_nothing_leaves_it_waiting_with_the_reason(gated):  # noqa: F811
    bot = gated.bot()
    deliveries, stop = _send(gated, bot, "stop", interrupt=True)
    _open(gated.store, bot)

    assert _claim(deliveries, bot, False) is None
    row = deliveries.get(stop.id)
    assert (row.status, row.last_error) == ("QUEUED", WAITING_FOR_TURN_END)


def test_an_idle_bot_starts_a_turn_with_it(gated):  # noqa: F811
    bot = gated.bot()
    deliveries, stop = _send(gated, bot, "stop", interrupt=True)

    claimed = _claim(deliveries, bot)

    assert (claimed.id, claimed.status) == (stop.id, "DISPATCHING")
    assert "steer_interrupts" not in claimed.metadata


@pytest.mark.parametrize("interrupt", [True, False])
def test_only_an_interrupt_passes_a_live_call(gated, interrupt):  # noqa: F811
    bot, call = gated.bot(), uuid.uuid4().hex
    deliveries, _ = _send(gated, bot, "stop", **({"interrupt": True} if interrupt else {}))
    _open(gated.store, bot)
    live_call_hold.hold(bot, call, 60)
    try:
        assert (_claim(deliveries, bot) is not None) is interrupt
    finally:
        live_call_hold.hold(bot, call, 0)


def test_a_retry_keeps_what_the_first_try_decided(gated):  # noqa: F811
    bot = gated.bot()
    deliveries, _ = _send(gated, bot, "stop", interrupt=True)
    _open(gated.store, bot)
    first = _claim(deliveries, bot)
    deliveries.requeue(first.id, first.claim_token, "timed out", delay_seconds=0)

    again = _claim(deliveries, bot, frozenset({"next"}))

    assert (again.id, again.target_turn_id) == (first.id, first.target_turn_id)
    assert again.metadata["steer_interrupts"] is True
