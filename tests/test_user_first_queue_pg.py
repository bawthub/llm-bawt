"""PostgreSQL tests for TASK-3257: after a restart the user goes before bots.

Replay of the incident: while a turn ran, a bot delivery queued, the user sent
two messages, the ops resume notice queued, more bot deliveries queued and the
user sent one more as a steer. The queue drained in plain creation order, so
the bot rows ran first and the user's newest message steered in ahead of his
older ones. Now the resume heads, then the user's messages in order, then bots.
"""
from __future__ import annotations

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery.preclaim import head_candidate, user_bypass_candidate
from tests.test_delivery_claim_gate_pg import _enqueue
from tests.test_steer_order_pg import _send, _steer_in
from tests.support.gates import _open, gated  # noqa: F401  (gated is a fixture)

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _set(engine, delivery_id, sql):
    with engine.begin() as conn:
        conn.execute(sa_text(f"UPDATE inter_bot_deliveries SET {sql} WHERE id=:id"),
                     {"id": delivery_id})


def _head(engine, bot):
    with engine.connect() as conn:
        row = head_candidate(conn, bot)
    return row and row["id"]


def test_resume_then_user_in_order_then_bots(gated):
    bot = gated.bot()
    turn = _open(gated.store, bot)  # the turn running before the restart
    deliveries, early_bot = _enqueue(gated, bot, "bot delivery queued during the turn")
    _, user_one = _send(gated, bot, "first message during the hold")
    _, user_two = _send(gated, bot, "second message during the hold")
    for row in (user_one, user_two):  # the hold queued them as their own turns
        _set(deliveries.engine, row,
             "payload_json=payload_json || '{\"prefer_steer\": false}'::jsonb")
    _, resume = _enqueue(gated, bot, "ops resume")
    _set(deliveries.engine, resume.id, "message_kind='OPS_RESUME'")
    _, late_bot = _enqueue(gated, bot, "handoff after the restart")
    _, user_three = _send(gated, bot, "what is going on")  # a ready steer row
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET ended_at=now() WHERE id=:id"), {"id": turn})

    order = []
    for _ in range(6):
        head = _head(deliveries.engine, bot)
        order.append(head)
        _set(deliveries.engine, head, "status='DELIVERED'")
    assert order == [resume.id, user_one, user_two, user_three, early_bot.id, late_bot.id]
    assert _head(deliveries.engine, bot) is None


def test_a_users_newer_steer_never_jumps_their_older_queued_message(gated):
    bot = gated.bot()
    _open(gated.store, bot)  # a bot delivery's turn is running
    deliveries, _ = _enqueue(gated, bot, "bot row")
    _, older = _send(gated, bot, "queued for after the turn")
    _set(deliveries.engine, older,
         "payload_json=payload_json || '{\"prefer_steer\": false}'::jsonb")
    _, newer = _send(gated, bot, "sent a minute later")
    _set(deliveries.engine, newer,
         "payload_json=payload_json || '{\"prefer_steer\": true}'::jsonb")

    deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)
    with deliveries.engine.connect() as conn:
        status = conn.execute(sa_text(
            "SELECT status FROM inter_bot_deliveries WHERE id=:id"), {"id": newer}).scalar_one()
    assert status == "QUEUED"


def _turn_requeued_by_a_restart(gated, bot, *, meanwhile):
    """A bot delivery's turn is running, ``meanwhile`` queues, then the app restarts."""
    deliveries, running = _enqueue(gated, bot, "work running across the restart")
    claim = deliveries.claim_next(bot, claim_owner="app-old", steer_capable=False)
    assert claim.id == running.id
    assert deliveries.mark_transport_accepted(claim.id, claim.claim_token)
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='streaming' WHERE id=:id"), {"id": claim.turn_id})
    waiting = meanwhile()
    deliveries.expire_own_claims(claim_owner="app-old", turn_ids=[claim.turn_id])
    deliveries.recover_expired(live_owner="app-new")
    assert deliveries.get(claim.id).status == "QUEUED"
    return deliveries, claim, waiting


@pytest.mark.parametrize("ahead", ["ops_resume", "user_chat", "send_now"])
def test_a_requeued_running_turn_goes_before_anything_that_waits_for_it(gated, ahead):
    """TASK-3830: the row ranked first saw the bot reserved by the requeued turn
    and gave up, on every pass, so the turn was never picked up again."""
    bot = gated.bot()

    def meanwhile():
        if ahead == "ops_resume":
            deliveries, row = _enqueue(gated, bot, "ops resume")
            _set(deliveries.engine, row.id, "message_kind='OPS_RESUME'")
            return row.id
        deliveries, row = _send(gated, bot, "are you there?")
        if ahead == "send_now":
            _set(deliveries.engine, row, "metadata_json=metadata_json"
                 " || '{\"send_now\": {\"user_id\": \"operator\", \"gate_ids\": []}}'::jsonb")
        return row

    deliveries, before, waiting = _turn_requeued_by_a_restart(gated, bot, meanwhile=meanwhile)

    again = deliveries.claim_next(bot, claim_owner="app-new", steer_capable=False)
    # The same delivery and turn, so the same bridge request: it reattaches.
    assert again is not None and (again.id, again.turn_id) == (before.id, before.turn_id)
    assert deliveries.get(waiting).status == "QUEUED"

    # Once that turn's end is recorded, the waiting row runs.
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"),
                     {"id": again.turn_id})
    _set(deliveries.engine, again.id, "status='DELIVERED', claim_token=NULL")
    following = deliveries.claim_next(bot, claim_owner="app-new", steer_capable=False)
    assert following is not None and following.id == waiting


# ---- TASK-4933: a message waiting for its retry keeps its place ---------------

_IN_RETRY = "available_at=now() + interval '30 seconds', next_retry_at=now() + interval '30 seconds'"
_RETRY_DUE = "available_at=now(), next_retry_at=now()"


def _refused_as_the_reply_ended(gated, bot, *, newer_user="operator"):
    """The older message is steered into a reply, refused, and waits for its retry; a newer one is ready."""
    turn = _open(gated.store, bot)
    deliveries, older = _send(gated, bot, "sent just as the reply ended")
    claim = _steer_in(deliveries, bot, older)
    _, newer = _send(gated, bot, "sent right after it", user=newer_user)
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"), {"id": turn})
    deliveries.requeue(older, claim.claim_token, "no_active_run", delay_seconds=30,
                       reject_steer_target=True, refund_attempt=True)
    return deliveries, older, newer


def test_a_newer_message_waits_for_the_older_ones_retry(gated):
    bot = gated.bot()
    deliveries, older, newer = _refused_as_the_reply_ended(gated, bot)

    assert deliveries.claim_next(bot, claim_owner="worker", steer_capable=True) is None
    assert deliveries.get(newer).status == "QUEUED"

    _set(deliveries.engine, older, _RETRY_DUE)
    first = deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)
    assert first.id == older and first.status == "DISPATCHING"
    # Both wait by now, so the newer one shares the older one's turn, after it.
    joined = deliveries.get(newer)
    assert (joined.status, joined.batch_head_id) == ("DISPATCHING", older)
    content = deliveries.get(older).metadata["batch_prompt"]
    assert content.index("sent just as the reply ended") < content.index("sent right after it")

    _set(deliveries.engine, older, "status='DELIVERED', claim_token=NULL")
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"),
                     {"id": first.turn_id})
    assert deliveries.get(newer).status == "DELIVERED"
    assert deliveries.claim_next(bot, claim_owner="worker", steer_capable=True) is None  # once each


def test_a_retry_holds_only_its_own_authors_messages(gated):
    bot = gated.bot()
    deliveries, _, other = _refused_as_the_reply_ended(gated, bot, newer_user="someone-else")
    assert _head(deliveries.engine, bot) == other


def test_a_refused_message_holds_no_other_sender_while_that_reply_runs(gated):
    bot = gated.bot()
    turn = _open(gated.store, bot)
    deliveries, refused = _send(gated, bot, "the run can't take this")
    _, newer = _send(gated, bot, "sent right after it")
    _, first_bot = _enqueue(gated, bot, "a bot's steer")
    _, second_bot = _enqueue(gated, bot, "another bot's steer")

    def refuse(row):
        claim = _steer_in(deliveries, bot, row)
        assert claim.target_turn_id == turn
        deliveries.requeue(row, claim.claim_token, "steer_not_supported", delay_seconds=0,
                           reject_steer_target=True, refund_attempt=True)

    refuse(refused)
    refuse(first_bot.id)  # passes the refused message, not the user's newer one
    refuse(second_bot.id)  # and a second refusal holds nobody either
    assert deliveries.claim_next(bot, claim_owner="worker", steer_capable=True) is None
    assert deliveries.get(newer).status == "QUEUED"

    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"), {"id": turn})
    assert deliveries.claim_next(bot, claim_owner="worker", steer_capable=True).id == refused


def test_a_bots_earlier_message_still_runs_during_the_retry(gated):
    bot = gated.bot()
    deliveries, earlier_bot = _enqueue(gated, bot, "bot delivery")
    _, older = _send(gated, bot, "older")
    _, newer = _send(gated, bot, "newer")
    _set(deliveries.engine, older, _IN_RETRY)
    assert _head(deliveries.engine, bot) == earlier_bot.id
    _set(deliveries.engine, older, _RETRY_DUE)
    assert _head(deliveries.engine, bot) == older
    assert deliveries.get(newer).status == "QUEUED"


@pytest.mark.parametrize("send_now", [False, True])
def test_passing_a_hold_keeps_the_order_too(gated, send_now):
    bot = gated.bot()
    deliveries, older = _send(gated, bot, "older")
    _, newer = _send(gated, bot, "newer")
    if send_now:
        for row in (older, newer):
            _set(deliveries.engine, row, "metadata_json=metadata_json"
                 " || '{\"send_now\": {\"user_id\": \"operator\", \"gate_ids\": []}}'::jsonb")

    def bypass():
        with deliveries.engine.connect() as conn:
            row = user_bypass_candidate(conn, bot, send_now=send_now)
        return row and row["id"]

    _set(deliveries.engine, older, _IN_RETRY)
    assert bypass() is None
    _set(deliveries.engine, older, _RETRY_DUE)
    assert bypass() == older


def test_send_now_still_passes_the_users_own_waiting_message(gated):
    """The user picked the newer one, so it goes first."""
    bot = gated.bot()
    deliveries, older = _send(gated, bot, "older")
    _, newer = _send(gated, bot, "newer, sent now")
    _set(deliveries.engine, older, _IN_RETRY)
    _set(deliveries.engine, newer, "metadata_json=metadata_json"
         " || '{\"send_now\": {\"user_id\": \"operator\", \"gate_ids\": []}}'::jsonb")
    with deliveries.engine.connect() as conn:
        assert user_bypass_candidate(conn, bot, send_now=True)["id"] == newer
