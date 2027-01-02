"""PostgreSQL tests for TASK-5186: once one waiting message goes into a running turn, the rest go with it."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery.auto import AUTO_KEY
from llm_bawt.delivery.into_running_turn import SENT_INTO_TURN_KEY, follow_composer
from llm_bawt.delivery.notice import send_system_notice
from llm_bawt.delivery.turn_gates import GateScope
from llm_bawt.delivery.user_stop_hold import hold_owner
from tests.support.gates import _activate, _spec
from tests.test_send_now_any_message_pg import _claim, _end_turn, _from_bot, _own, _send_now, chat, on_call  # noqa: F401
from tests.test_user_batch_pg import _patch_payload, _spoken, _typed

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _auto(chat, message):  # noqa: F811
    return _from_bot(chat, message, prefer_steer=True, **{AUTO_KEY: True})


def _notice(chat, message, kind="TASK_REVIEW"):  # noqa: F811
    return send_system_notice(chat.deliveries, chat.bot, message, key=uuid.uuid4().hex, kind=kind,
                              user=None, metadata={})[0].id


def _steered(chat):  # noqa: F811
    """Claim and hand over everything that goes into the running turn, in order."""
    went = []
    while claimed := _claim(chat):
        assert (claimed.status, claimed.target_turn_id) == ("STEERING", chat.turn_id), claimed
        went.append(claimed.id)
        with chat.engine.begin() as conn:  # as an accepted steer is left
            conn.execute(sa_text("UPDATE inter_bot_deliveries SET transport_accepted_at=now(), claim_token=NULL"
                                 " WHERE id=:id"), {"id": claimed.id})
    return went


def _queued(chat, *ids):  # noqa: F811
    return all(chat.deliveries.get(row).status == "QUEUED" for row in ids)


def test_on_a_call_four_from_other_senders_and_cards_go_in_with_the_one_sent_on(chat, on_call):  # noqa: F811
    """Five were waiting and only one went through."""
    four = [_auto(chat, "caid's"), _auto(chat, "rivet's"), _notice(chat, "card one"), _notice(chat, "card two")]
    chosen = _auto(chat, "nova's")
    assert _claim(chat) is None  # none goes by itself

    _send_now(chat, chosen)

    assert _steered(chat) == [chosen, *four]


def test_without_a_call_they_go_in_with_a_steer_too(chat):  # noqa: F811
    held = [_auto(chat, "another card"), _notice(chat, "a notice"),
            _from_bot(chat, "a card handed over", metadata={"card_event": "handoff"}),
            _from_bot(chat, "mail", sender="helper@elsewhere")]
    assert _claim(chat) is None
    steer = _from_bot(chat, "now", prefer_steer=True)
    assert _steered(chat) == [steer, *held]


def test_the_callers_words_go_first_and_bring_the_rest(chat, on_call):  # noqa: F811
    held = [_auto(chat, "a bot's"), _notice(chat, "a notice")]
    assert _claim(chat) is None
    said = _spoken(chat, "are you there", session_id=chat.session_id)
    assert _steered(chat) == [said, *held]


def test_the_users_waiting_words_go_before_the_message_that_was_sent_on(chat):  # noqa: F811
    chosen = _from_bot(chat, "a bot's")
    mine = _typed(chat, "mine")
    _patch_payload(chat, mine, prefer_steer=False)  # the turn couldn't take it when it was sent
    _send_now(chat, chosen)
    assert _steered(chat) == [mine, chosen]
    assert chat.deliveries.payload(mine)["user_text_steer"] is True


def test_the_users_typed_message_brings_the_rest_from_the_composer(chat, on_call):  # noqa: F811
    held = [_auto(chat, "a bot's"), _notice(chat, "a notice")]
    woken = []
    service = SimpleNamespace(_turn_log_store=SimpleNamespace(engine=chat.engine), config=chat.deliveries.config,
                              dispatcher=SimpleNamespace(wake=woken.append))
    follow_composer(service, bot_id=chat.bot, user_id=chat.user, turn_id=chat.turn_id)
    assert woken == [chat.bot] and _steered(chat) == held


def test_what_asked_to_wait_or_is_for_elsewhere_stays(chat):  # noqa: F811
    when_idle = _from_bot(chat, "when idle")
    after_this = _own(chat, "after this turn")
    elsewhere = _from_bot(chat, "another conversation", prefer_steer=True, session_id=str(uuid.uuid4()))
    fresh = _from_bot(chat, "a session of its own", prefer_steer=True, metadata={"session": "fresh"})
    moved = _notice(chat, "carry on in the house", kind="HOUSE_MOVE_CONTINUE")
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET task_id='TASK-1' WHERE id=:id"), {"id": fresh})
    goes = _from_bot(chat, "goes")
    _send_now(chat, goes)
    claimed = _claim(chat)
    assert claimed.id == goes
    assert _queued(chat, when_idle, after_this, elsewhere, fresh, moved)
    for row in (when_idle, after_this, elsewhere, fresh, moved):
        assert SENT_INTO_TURN_KEY not in chat.deliveries.payload(row)


def test_after_a_stop_bots_stay_held_when_the_users_words_go_in(chat):  # noqa: F811
    held = _auto(chat, "a bot's")
    _activate(chat.deliveries, _spec(hold_owner(chat.bot), GateScope.for_bots(chat.bot)))
    said = _spoken(chat, "go on", session_id=chat.session_id)
    assert _steered(chat) == [said] and _queued(chat, held)


def test_if_the_reply_ends_first_the_call_holds_them_again(chat, on_call):  # noqa: F811
    held = _auto(chat, "a bot's")
    said = _spoken(chat, "one thing", session_id=chat.session_id)
    assert _claim(chat).id == said
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='DELIVERED' WHERE id=:id"), {"id": said})
    _end_turn(chat)
    assert _claim(chat) is None and _queued(chat, held)
    again = _spoken(chat, "another")
    assert _claim(chat).id == again and chat.deliveries.get(held).batch_head_id == again
