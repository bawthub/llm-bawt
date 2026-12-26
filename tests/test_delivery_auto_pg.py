"""PostgreSQL tests for TASK-2773: ``auto`` delivery steers only the same card.

An ``auto`` row (the bot default) steers the target's running turn only when
the app attributes that turn to the row's ``task_id``. Any other running turn
holds it for the target's next turn, for good. An idle target starts one turn;
explicit ``steer_or_idle`` rows still steer whatever runs.
"""

from __future__ import annotations

import uuid

import pytest
from sqlalchemy import text as sa_text

import json

from llm_bawt.delivery.auto import ALIASES_KEY, AUTO_KEY, CLAIMED_GENERATION_KEY
from tests.support.gates import _open, gated  # noqa: F401  (gated is a fixture)

pytestmark = pytest.mark.usefixtures("private_app_pg")


def _send(ctx, bot, message, *, task_id=None, auto=True, sender=None, aliases=None):
    from llm_bawt.delivery.store import InterBotDeliveryStore

    deliveries = InterBotDeliveryStore(ctx.store.config)
    if sender is None:
        sender = f"test-auto-sender-{uuid.uuid4().hex}"
        ctx.senders.append(sender)
    payload = {"messages": [{"role": "user", "content": message}],
               "bot_id": bot, "user": "operator", "stream": True}
    if auto:
        payload[AUTO_KEY] = True
    if aliases:
        payload[ALIASES_KEY] = aliases
    record, _ = deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=bot, message=message,
        payload=payload, task_id=task_id,
    )
    return deliveries, record


def _on_card(ctx, turn_id, task_ref):
    with ctx.store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET task_ref=:ref WHERE id=:id"),
                     {"ref": task_ref, "id": turn_id})


def _end(ctx, turn_id):
    with ctx.store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"),
                     {"id": turn_id})


def _row(deliveries, delivery_id):
    with deliveries.engine.connect() as conn:
        return conn.execute(sa_text(
            "SELECT status, attempt_count, target_turn_id, delivery_mode, payload_json, metadata_json"
            " FROM inter_bot_deliveries"
            " WHERE id=:id"), {"id": delivery_id}).mappings().one()


def _claim(deliveries, bot):
    return deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)


@pytest.mark.integration
def test_same_card_steers_the_running_turn(gated):
    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "feedback on your card", task_id="task-41")
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-41")

    claimed = _claim(deliveries, bot)

    assert claimed is not None and claimed.id == auto.id
    assert claimed.status == "STEERING" and claimed.target_turn_id == turn


@pytest.mark.parametrize("turn_card,message_card", [
    ("TASK-41", "TASK-42"),  # another card
    (None, "TASK-42"),       # the running turn has no known card
    ("TASK-41", None),       # an untagged message
])
@pytest.mark.integration
def test_anything_else_waits_for_the_next_turn(gated, turn_card, message_card):
    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "unrelated request", task_id=message_card)
    turn = _open(gated.store, bot)
    if turn_card:
        _on_card(gated, turn, turn_card)

    assert _claim(deliveries, bot) is None
    held = _row(deliveries, auto.id)
    assert held["status"] == "QUEUED" and held["attempt_count"] == 0
    assert held["payload_json"]["prefer_steer"] is False

    # Held for good: re-attributing the running turn does not pull it back in.
    if message_card:
        _on_card(gated, turn, message_card)
    assert _claim(deliveries, bot) is None

    _end(gated, turn)
    claimed = _claim(deliveries, bot)
    assert claimed is not None and claimed.id == auto.id and claimed.status == "DISPATCHING"


@pytest.mark.integration
def test_an_idle_target_starts_one_turn(gated):
    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "start on this", task_id="TASK-43")

    claimed = _claim(deliveries, bot)

    assert claimed is not None and claimed.id == auto.id and claimed.status == "DISPATCHING"
    assert _row(deliveries, auto.id)["payload_json"].get("prefer_steer") is not False


@pytest.mark.integration
def test_explicit_steer_still_steers_another_card(gated):
    bot = gated.bot()
    deliveries, steer = _send(gated, bot, "on purpose", task_id="TASK-44", auto=False)
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-45")

    claimed = _claim(deliveries, bot)

    assert claimed is not None and claimed.id == steer.id
    assert claimed.status == "STEERING" and claimed.target_turn_id == turn


@pytest.mark.integration
def test_a_held_auto_row_does_not_block_a_same_card_steer_behind_it(gated):
    bot = gated.bot()
    deliveries, other = _send(gated, bot, "other card", task_id="TASK-46")
    _, also_other = _send(gated, bot, "also other card", task_id="TASK-47")
    _, same = _send(gated, bot, "same card", task_id="TASK-48")
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-48")

    claimed = _claim(deliveries, bot)

    assert claimed is not None and claimed.id == same.id
    assert claimed.status == "STEERING" and claimed.target_turn_id == turn
    for held in (other, also_other):
        row = _row(deliveries, held.id)
        assert row["status"] == "QUEUED" and row["payload_json"]["prefer_steer"] is False


@pytest.mark.parametrize("message_card,aliases,turn_card", [
    ("ck-card-49", ["TASK-49", "ck-card-49"], "TASK-49"),  # canonical id on the row
    ("TASK-50", ["TASK-50", "ck-card-50"], "ck-card-50"),  # canonical id on the turn
])
@pytest.mark.integration
def test_either_name_of_the_card_matches(gated, message_card, aliases, turn_card):
    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "same card, other name",
                             task_id=message_card, aliases=aliases)
    turn = _open(gated.store, bot)
    _on_card(gated, turn, turn_card)

    claimed = _claim(deliveries, bot)

    assert claimed is not None and claimed.id == auto.id and claimed.status == "STEERING"
    assert _row(deliveries, auto.id)["metadata_json"][CLAIMED_GENERATION_KEY] == 0


@pytest.mark.integration
def test_recorded_card_names_are_used_before_asking_bawthub(gated, monkeypatch):
    import asyncio

    from llm_bawt.delivery.auto import resolve_task_aliases

    asked = []

    def unreachable():
        asked.append(True)
        raise TimeoutError

    monkeypatch.setattr("llm_bawt.service_urls.web_url", unreachable)
    names = ["TASK-990052", "ckCard990052"]
    deliveries, _ = _send(gated, gated.bot(), "first on the card", task_id=names[0], aliases=names)

    # By either name, in any case of TASK-N, and spelled as recorded.
    for ref in (names[0], "task-990052", names[1]):
        assert asyncio.run(resolve_task_aliases(ref, engine=deliveries.engine)) == names
    assert asked == []

    # A card no delivery has named yet still asks; a failure leaves it unknown.
    assert asyncio.run(resolve_task_aliases("TASK-990053", engine=deliveries.engine)) == []
    assert asked == [True]


def _requeue_steer(deliveries, delivery_id, *, generation, claimed):
    meta = {"steer_generation": generation, CLAIMED_GENERATION_KEY: claimed}
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text(
            "UPDATE inter_bot_deliveries SET status='QUEUED',"
            " metadata_json=COALESCE(metadata_json, '{}'::jsonb) || CAST(:meta AS jsonb)"
            " WHERE id=:id"), {"id": delivery_id, "meta": json.dumps(meta)})


@pytest.mark.integration
def test_an_unsent_steer_generation_is_checked_again(gated):
    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "card moved", task_id="TASK-51")
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-51")
    assert _claim(deliveries, bot).status == "STEERING"

    # The bridge definitively rejected generation 0; the turn moved to another card.
    _requeue_steer(deliveries, auto.id, generation=1, claimed=0)
    _on_card(gated, turn, "TASK-52")

    assert _claim(deliveries, bot) is None
    held = _row(deliveries, auto.id)
    assert held["status"] == "QUEUED" and held["payload_json"]["prefer_steer"] is False
    assert held["delivery_mode"] is None and held["target_turn_id"] is None
    assert held["metadata_json"]["steer_generation"] == 1

    _end(gated, turn)
    claimed = _claim(deliveries, bot)
    assert claimed is not None and claimed.id == auto.id and claimed.status == "DISPATCHING"


@pytest.mark.integration
def test_a_possibly_sent_steer_replays_to_the_same_turn(gated):
    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "maybe delivered", task_id="TASK-53")
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-53")
    assert _claim(deliveries, bot).status == "STEERING"

    # Generation 0 may have reached the bridge: the replay keeps its target.
    _requeue_steer(deliveries, auto.id, generation=0, claimed=0)
    _on_card(gated, turn, "TASK-54")

    claimed = _claim(deliveries, bot)
    assert claimed is not None and claimed.id == auto.id
    assert claimed.status == "STEERING" and claimed.target_turn_id == turn


@pytest.mark.integration
def test_a_first_attempt_refused_before_any_rpc_checks_the_card_again(gated):
    from llm_bawt.delivery.auto import unclaim

    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "run not ready yet", task_id="TASK-55")
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-55")
    claimed = _claim(deliveries, bot)
    assert claimed.status == "STEERING"

    # The app refused before publishing (run not ready); the turn then moved cards.
    assert deliveries.requeue(claimed.id, claimed.claim_token, "Active bridge run is not ready",
                              delay_seconds=0, refund_attempt=True,
                              metadata_merge=unclaim(claimed.metadata))
    _on_card(gated, turn, "TASK-56")

    assert _claim(deliveries, bot) is None
    held = _row(deliveries, auto.id)
    assert held["status"] == "QUEUED" and held["payload_json"]["prefer_steer"] is False
    assert held["delivery_mode"] is None and held["target_turn_id"] is None


@pytest.mark.integration
def test_a_refusal_after_an_earlier_attempt_of_that_generation_stays_a_replay(gated):
    from llm_bawt.delivery.auto import unclaim

    bot = gated.bot()
    deliveries, auto = _send(gated, bot, "maybe already sent", task_id="TASK-57")
    turn = _open(gated.store, bot)
    _on_card(gated, turn, "TASK-57")
    first = _claim(deliveries, bot)
    # Attempt 1 timed out (it may have reached the bridge): same generation requeued.
    assert deliveries.requeue(first.id, first.claim_token, "timeout", delay_seconds=0)
    second = _claim(deliveries, bot)
    assert second.status == "STEERING"
    # Attempt 2 is refused before any RPC; that says nothing about attempt 1.
    assert unclaim(second.metadata) == {}
    assert deliveries.requeue(second.id, second.claim_token, "Active bridge run is not ready",
                              delay_seconds=0, refund_attempt=True,
                              metadata_merge=unclaim(second.metadata))
    _on_card(gated, turn, "TASK-58")

    replay = _claim(deliveries, bot)
    assert replay is not None and replay.id == auto.id
    assert replay.status == "STEERING" and replay.target_turn_id == turn
