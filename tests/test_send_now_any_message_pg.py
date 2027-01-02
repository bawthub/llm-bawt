"""PostgreSQL tests for TASK-4824: Send now on any message waiting in the user's chat.

The chosen message joins the running turn once, ahead of whatever is queued
before it. What the turn can't take is refused at the click and stays queued.
"""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery import live_call_hold
from llm_bawt.delivery.gate_steer_escalation import SENT_INTO_TURN_KEY, SendNowRefused, stamp_send_now
from llm_bawt.delivery.turn_gates import GateScope, release_gates
from llm_bawt.delivery.user_stop_hold import hold_owner
from llm_bawt.service.delivery_wait_reason import annotate_rows, record_wait_reason
from llm_bawt.service.gate_change_republisher import republish_waiting
from tests.support.gates import _activate, _spec
from tests.test_turn_admission_pg import _voice_queue, _voice_send

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = pytest.mark.usefixtures("private_app_pg")


@pytest.fixture
def chat(rig, monkeypatch):
    """The rig's bot mid-reply in its user's conversation, and ways to queue behind it."""
    _, rig.deliveries, rig.queue = _voice_queue(rig)
    monkeypatch.setattr(rig.deliveries.config, "DEFAULT_USER", rig.user, raising=False)  # whose a row naming nobody is
    return rig


@pytest.fixture
def on_call(chat):
    live_call_hold.hold(chat.bot, "call", 60)
    yield
    live_call_hold.hold(chat.bot, "call", 0)


def _own(chat, message):
    _, sent = _voice_send(chat, chat.queue, message=message, tts_mode=False, after_turn=True)
    return sent.delivery_id


def _from_bot(chat, message, *, sender=None, named=True, metadata=None, **payload):
    record, _ = chat.deliveries.enqueue(
        sender_bot_id=sender or f"sender-{uuid.uuid4().hex}", target_bot_id=chat.bot, message=message,
        payload={"messages": [{"role": "user", "content": message}], "bot_id": chat.bot, "stream": True,
                 "prefer_steer": False, **({"user": chat.user} if named else {}), **payload},
        **({"metadata": metadata} if metadata else {}),
    )
    return record.id


def _send_now(chat, delivery_id, user=None):
    return stamp_send_now(chat.engine, delivery_id, user or chat.user, steer_turn_end_wait=True,
                          default_user=chat.user)


def _refused(chat, delivery_id, user=None):
    before = chat.deliveries.payload(delivery_id)
    with pytest.raises(SendNowRefused) as refused:
        _send_now(chat, delivery_id, user)
    assert chat.deliveries.payload(delivery_id) == before
    assert chat.deliveries.get(delivery_id).status == "QUEUED"
    return refused.value.status_code, refused.value.detail


def _claim(chat):
    return chat.deliveries.claim_next(chat.bot, claim_owner="worker", steer_capable=True)


def _end_turn(chat):
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"), {"id": chat.turn_id})


@pytest.mark.integration
@pytest.mark.parametrize("named", [True, False])
def test_a_bots_message_goes_in_once_and_the_rest_keep_waiting(chat, named):
    first, chosen, last = _from_bot(chat, "first"), _from_bot(chat, "chosen", named=named), _from_bot(chat, "last")
    assert _claim(chat) is None  # they all wait for the turn to end

    assert _send_now(chat, chosen)["steer"] is True
    claimed = _claim(chat)

    assert (claimed.id, claimed.status, claimed.target_turn_id) == (chosen, "STEERING", chat.turn_id)
    assert _claim(chat) is None  # nothing else starts or steers
    assert {chat.deliveries.get(row).status for row in (first, last)} == {"QUEUED"}


@pytest.mark.integration
def test_the_users_later_message_passes_their_earlier_one_when_they_choose_it(chat):
    first, second = _own(chat, "first"), _own(chat, "second")
    assert _send_now(chat, second)["steer"] is True

    claimed = _claim(chat)

    assert (claimed.id, claimed.status) == (second, "STEERING")
    payload = chat.deliveries.payload(second)
    assert payload["user_text_steer"] is True and "after_turn" not in payload
    assert chat.deliveries.get(first).status == "QUEUED"


@pytest.mark.integration
def test_an_auto_message_held_for_another_card_goes_in(chat):
    from llm_bawt.delivery.auto import AUTO_KEY

    row = _from_bot(chat, "other card", prefer_steer=True, **{AUTO_KEY: True})
    assert _claim(chat) is None
    assert chat.deliveries.payload(row)[AUTO_KEY] == "held"
    _send_now(chat, row)
    assert _claim(chat).id == row


@pytest.mark.integration
def test_a_reply_that_ended_first_leaves_the_message_its_place(chat):
    first, chosen = _own(chat, "first"), _from_bot(chat, "chosen")
    _send_now(chat, chosen)
    _end_turn(chat)
    claimed = _claim(chat)
    assert (claimed.id, claimed.status) == (first, "DISPATCHING")
    # It starts no turn ahead of the user's: it rides theirs (TASK-5186).
    assert chat.deliveries.get(chosen).batch_head_id == first
    assert claimed.metadata["batch_prompt"] == "first"


@pytest.mark.integration
def test_a_reply_that_refused_the_message_does_not_get_it_again(chat):
    first, chosen = _from_bot(chat, "first"), _from_bot(chat, "chosen")
    _send_now(chat, chosen)
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET delivery_mode='steer_rejected', target_turn_id=:turn"
                             " WHERE id=:id"), {"id": chosen, "turn": chat.turn_id})
    assert _claim(chat) is None
    assert _refused(chat, chosen) == (409, "steer_not_possible")
    assert _send_now(chat, first)["steer"] is True  # it holds nothing else back
    assert _claim(chat).id == first


@pytest.mark.integration
def test_what_the_reply_cannot_take_is_refused_and_stays_queued(chat):
    scheduled = _from_bot(chat, "wake up", metadata={"prompt_schedule": {"owner_user_id": chat.user}})
    picture = _from_bot(chat, "look")
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET payload_json=jsonb_set(payload_json,"
                             " '{messages,0,attachment_ids}', '[\"ma_x\"]'::jsonb) WHERE id=:id"), {"id": picture})
    plain = _from_bot(chat, "plain")

    assert _refused(chat, scheduled) == (409, "steer_not_possible")
    assert _refused(chat, picture) == (409, "steer_images_unsupported")
    assert _refused(chat, plain, "someone-else")[0] == 403
    other_chat = _from_bot(chat, "other user", user="someone-else")
    assert _refused(chat, other_chat)[0] == 403

    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_steer_caps='' WHERE id=:id"), {"id": chat.turn_id})
    assert _refused(chat, plain) == (409, "steer_unsupported_transport")
    _end_turn(chat)
    assert _refused(chat, plain) == (409, "not_held")


@pytest.mark.integration
def test_a_bots_message_never_passes_a_hold_or_a_stop(chat, on_call):
    row = _from_bot(chat, "callback")
    owners = [f"job-{uuid.uuid4().hex}", hold_owner(chat.bot)]
    for owner in owners:
        _activate(chat.deliveries, _spec(owner, GateScope.for_bots(chat.bot)))
        assert _refused(chat, row) == (409, "system_held")
        with chat.engine.begin() as conn:
            release_gates(conn, owner_id=owner)
    assert SENT_INTO_TURN_KEY not in chat.deliveries.payload(row)
    assert _send_now(chat, row)["steer"] is True


@pytest.mark.integration
def test_on_a_call_the_chosen_message_joins_the_reply_and_the_rest_wait(chat, on_call):
    first, chosen = _from_bot(chat, "first"), _from_bot(chat, "chosen")
    assert _claim(chat) is None

    assert _send_now(chat, chosen)["steer"] is True
    claimed = _claim(chat)

    assert (claimed.id, claimed.status, claimed.target_turn_id) == (chosen, "STEERING", chat.turn_id)
    assert _claim(chat) is None
    assert chat.deliveries.get(first).status == "QUEUED"


@pytest.mark.integration
@pytest.mark.parametrize("sender", [None, "system"])
def test_on_a_call_the_chosen_message_starts_an_idle_bot_and_the_rest_ride_along(chat, on_call, monkeypatch, sender):
    monkeypatch.setattr("llm_bawt.delivery.batch.enabled", lambda conn, target: True)
    first, chosen, last = _from_bot(chat, "first"), _from_bot(chat, "chosen", sender=sender), _from_bot(chat, "last")
    _end_turn(chat)
    assert _claim(chat) is None  # the call holds them all

    _send_now(chat, chosen)
    claimed = _claim(chat)

    assert (claimed.id, claimed.status) == (chosen, "DISPATCHING")
    assert claimed.metadata["batch_member_ids"] == [first, last]


@pytest.mark.integration
def test_on_a_call_a_held_message_says_so_until_it_is_chosen(chat, on_call):
    """The page shows a message as queued, with Send now, only when told it waits."""
    own, held, chosen = _own(chat, "mine"), _from_bot(chat, "held"), _from_bot(chat, "chosen")
    _send_now(chat, chosen)
    rows = [chat.deliveries.get(row) for row in (own, held, chosen)]
    turn, call = {"kind": "turn_running", "gate": None}, {"kind": "live_call", "gate": None}

    assert [record_wait_reason(chat.engine, row) for row in rows] == [turn, call, turn]
    views = annotate_rows(chat.engine, rows, [{} for _ in rows], held=True)
    assert [view["wait_reason"] for view in views] == [turn, call, turn]

    _activate(chat.deliveries, _spec("job:test-live-call", GateScope.for_bots(chat.bot)))  # a gate outranks the call
    assert record_wait_reason(chat.engine, rows[1]) == {"kind": "system_hold", "gate": "quiesce"}
    with chat.engine.begin() as conn:
        release_gates(conn, owner_id="job:test-live-call")

    announced = []
    dispatcher = SimpleNamespace(store=chat.deliveries, announce_lifecycle=announced.append, wake=lambda: None)
    assert republish_waiting(dispatcher, chat.bot) == len(announced) == 3
    assert republish_waiting(dispatcher, "someone-else") == 0


@pytest.mark.integration
def test_on_a_call_a_reply_that_ended_first_does_not_lose_the_click(chat, on_call):
    first, chosen = _from_bot(chat, "first"), _from_bot(chat, "chosen")
    _send_now(chat, chosen)
    _end_turn(chat)
    claimed = _claim(chat)
    assert (claimed.id, claimed.status) == (chosen, "DISPATCHING")
    assert chat.deliveries.get(first).batch_head_id == chosen


@pytest.mark.integration
def test_on_a_call_the_users_own_words_still_go_before_a_chosen_message(chat, on_call):
    chosen = _from_bot(chat, "chosen")
    _end_turn(chat)
    _send_now(chat, chosen)
    own = _own(chat, "mine")
    assert _claim(chat).id == own
