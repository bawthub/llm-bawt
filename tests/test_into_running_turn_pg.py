"""PostgreSQL tests for TASK-5186: once one waiting message goes into a running turn, the rest go with it."""

from __future__ import annotations

import uuid
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery import claim as claim_module
from llm_bawt.delivery.auto import AUTO_KEY
from llm_bawt.delivery.into_running_turn import BEFORE_KEY, GOES_AFTER_KEY, SENT_INTO_TURN_KEY, follow_composer
from llm_bawt.delivery.notice import send_system_notice
from llm_bawt.delivery.turn_gates import GateScope
from llm_bawt.delivery.user_stop_hold import hold_owner
from llm_bawt.service.approval_fanout import claim_fence
from tests.support.gates import _activate, _spec
from tests.test_send_now_any_message_pg import _claim, _end_turn, _from_bot, _own, _send_now, chat, on_call  # noqa: F401
from tests.test_user_batch_pg import _patch_payload, _spoken, _typed

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _auto(chat, message, sender=None):  # noqa: F811
    return _from_bot(chat, message, sender=sender, prefer_steer=True, **{AUTO_KEY: True})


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


def _composer(chat):  # noqa: F811
    """The user's typed message went into the running turn; the bots woken."""
    woken = []
    service = SimpleNamespace(_turn_log_store=SimpleNamespace(engine=chat.engine), config=chat.deliveries.config,
                              dispatcher=SimpleNamespace(wake=woken.append))
    follow_composer(service, bot_id=chat.bot, user_id=chat.user, turn_id=chat.turn_id, fence=claim_fence)
    return woken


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
    assert _composer(chat) == [chat.bot] and _steered(chat) == held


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


def test_old_mark_does_not_steer_into_replacement(chat):  # noqa: F811
    follower = _auto(chat, 'another card')
    assert _claim(chat) is None
    assert chat.deliveries.payload(follower)[AUTO_KEY] == 'held'
    lead = _from_bot(chat, 'selected')
    _send_now(chat, lead)
    assert _claim(chat).id == lead
    assert chat.deliveries.payload(follower)[SENT_INTO_TURN_KEY] == chat.turn_id
    _end_turn(chat)
    next_turn = f'turn-{uuid.uuid4().hex}'
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='DELIVERED' WHERE id=:id"), {'id': lead})
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                response_text, trigger_message_id, agent_backend, agent_steer_caps, agent_session_key, agent_request_id)
            SELECT :new, now(), path, stream, bot_id, user_id, 'streaming', 'unrelated', '', trigger_message_id,
              agent_backend, agent_steer_caps, agent_session_key, 'req-replacement'
            FROM turn_logs WHERE id=:old
        """), {'new': next_turn, 'old': chat.turn_id})
    claim = _claim(chat)
    assert claim is None, (claim.id, claim.target_turn_id, next_turn)


def test_excluded_row_does_not_hide_others_after_send_past_call(chat, on_call):  # noqa: F811
    exception = _from_bot(chat, 'needs its own conversation', session_id=str(uuid.uuid4()))
    plain = _from_bot(chat, 'earlier plain message')
    lead = _from_bot(chat, 'selected')
    _end_turn(chat)
    _send_now(chat, lead)
    assert _claim(chat).id == lead
    assert chat.deliveries.get(exception).status == 'QUEUED'
    assert chat.deliveries.get(plain).batch_head_id == lead


def test_refused_lead_does_not_release_call_hold(chat, on_call):  # noqa: F811
    follower = _auto(chat, 'the user did not send this on')
    lead = _from_bot(chat, 'selected')
    assert _claim(chat) is None
    _send_now(chat, lead)
    assert _claim(chat).id == lead
    with chat.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET status='QUEUED', delivery_mode='steer_rejected', claim_token=NULL
            WHERE id=:id
        """), {'id': lead})
    claim = _claim(chat)
    assert claim is None, (claim.id, follower)


def test_user_words_do_not_pass_older_words_waiting_to_retry(chat):  # noqa: F811
    older = _typed(chat, 'First, do not change anything')
    later = _typed(chat, 'After that, check the file')
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET available_at=now()+interval '60 seconds' WHERE id=:id"), {'id': older})
    lead = _from_bot(chat, 'selected')
    _send_now(chat, lead)
    claim = _claim(chat)
    assert claim is not None
    assert claim.id == lead, (claim.id, later, older)


def test_send_now_turn_end_between_reads_is_a_clean_conflict(chat, monkeypatch):  # noqa: F811
    from llm_bawt.delivery import turn_admission
    from llm_bawt.delivery.gate_steer_escalation import SendNowRefused

    lead = _from_bot(chat, 'selected')
    classify = turn_admission.classify_target

    def ends_after_first_read(conn, bot, **kwargs):
        state = classify(conn, bot, **kwargs)
        if state.executing is not None:
            _end_turn(chat)  # terminal write does not take the target advisory lock
        return state

    monkeypatch.setattr(turn_admission, 'classify_target', ends_after_first_read)
    try:
        _send_now(chat, lead)
    except SendNowRefused as conflict:
        assert conflict.status_code == 409
    assert chat.deliveries.get(lead).status == 'QUEUED'


def _refuse(chat, row):  # noqa: F811
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='QUEUED', delivery_mode='steer_rejected',"
                             " claim_token=NULL WHERE id=:id"), {"id": row})


def test_one_the_run_refuses_gets_back_what_its_sender_asked_for(chat):  # noqa: F811
    follower = _auto(chat, "another card")
    assert _claim(chat) is None
    before = chat.deliveries.payload(follower)
    lead = _from_bot(chat, "now", prefer_steer=True)
    assert _claim(chat).id == lead
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET transport_accepted_at=now(), claim_token=NULL"
                             " WHERE id=:id"), {"id": lead})
    assert _claim(chat).id == follower
    _refuse(chat, follower)
    assert _claim(chat) is None
    assert chat.deliveries.payload(follower) == before


def test_a_senders_later_message_stays_behind_one_waiting_to_retry(chat):  # noqa: F811
    older, later = (_auto(chat, text, sender="helper") for text in ("first", "second"))
    other = _notice(chat, "a notice")
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET available_at=now()+interval '60 seconds'"
                             " WHERE id=:id"), {"id": older})
    lead = _typed(chat, "look at this")
    _send_now(chat, lead)
    assert _steered(chat) == [lead, other]
    assert _queued(chat, older, later)


def test_the_callers_turn_takes_bots_behind_one_that_cannot_join(chat, on_call):  # noqa: F811
    exception = _from_bot(chat, "its own conversation", session_id=str(uuid.uuid4()))
    plain = _from_bot(chat, "plain")
    _end_turn(chat)
    said = _spoken(chat, "hello", session_id=chat.session_id)
    assert _claim(chat).id == said
    assert _queued(chat, exception)
    assert chat.deliveries.get(plain).batch_head_id == said


def _accept(chat, row_id):  # noqa: F811
    with chat.engine.begin() as conn:
        conn.execute(sa_text('UPDATE inter_bot_deliveries SET transport_accepted_at=now(), claim_token=NULL WHERE id=:id'), {'id': row_id})


def test_later_sender_row_cannot_pass_new_refusal(chat, on_call):  # noqa: F811
    older, later = [_auto(chat, words, sender='helper') for words in ('First do not change anything', 'Then check the file')]
    lead = _from_bot(chat, 'selected', sender='someone-else')
    _send_now(chat, lead)
    assert _claim(chat).id == lead
    _accept(chat, lead)
    assert _claim(chat).id == older
    _refuse(chat, older)
    claimed = _claim(chat)
    assert claimed is None, (claimed.id, later, claimed.target_turn_id)
    assert chat.deliveries.get(later).status == 'QUEUED'


def test_marked_follower_cannot_start_a_new_turn_inside_call(chat, on_call, monkeypatch):  # noqa: F811
    follower = _auto(chat, 'do not start separately')
    lead = _from_bot(chat, 'selected', sender='someone-else')
    _send_now(chat, lead)
    assert _claim(chat).id == lead
    _accept(chat, lead)
    assert chat.deliveries.payload(follower).get(GOES_AFTER_KEY)
    assert BEFORE_KEY not in chat.deliveries.payload(follower)
    original = claim_module._Claim.look_at_target

    def end_before_read(self, head):
        assert head['id'] == follower
        assert BEFORE_KEY in head['payload_json']
        _end_turn(chat)
        return original(self, head)

    monkeypatch.setattr(claim_module._Claim, 'look_at_target', end_before_read)
    claimed = _claim(chat)
    assert claimed is None, (claimed.id, follower, claimed.status, claimed.target_turn_id)
    assert chat.deliveries.get(follower).status == 'QUEUED'


def test_composer_does_not_promote_user_message_waiting_behind_retry(chat, on_call):  # noqa: F811
    older = _typed(chat, 'First do not change anything')
    later = _typed(chat, 'Then check the file')
    _composer(chat)
    assert _claim(chat).id == older
    _refuse(chat, older)
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET available_at=now()+interval '60 seconds' WHERE id=:id"), {'id': older})
    assert _steered(chat) == []
    assert chat.deliveries.get(later).status == 'QUEUED'


def test_retry_in_other_conversation_does_not_hold_same_sender_follower(chat, on_call):  # noqa: F811
    other_session = str(uuid.uuid4())
    with chat.engine.begin() as conn:
        conn.execute(sa_text("INSERT INTO sessions (id, bot_id, user_id, status) VALUES (:id, :bot, :user, 'archived')"),
                     {'id': other_session, 'bot': chat.bot, 'user': chat.user})
    elsewhere = _from_bot(chat, 'retry in the other conversation', sender='helper', session_id=other_session, prefer_steer=True)
    follower = _auto(chat, 'follow up in this conversation', sender='helper')
    lead = _from_bot(chat, 'selected', sender='another-sender')
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET available_at=now()+interval '60 seconds' WHERE id=:id"), {'id': elsewhere})
    _send_now(chat, lead)
    assert _claim(chat).id == lead
    assert chat.deliveries.payload(follower)[SENT_INTO_TURN_KEY] == chat.turn_id
    with chat.engine.begin() as conn:
        conn.execute(sa_text('UPDATE inter_bot_deliveries SET transport_accepted_at=now(), claim_token=NULL WHERE id=:id'), {'id': lead})
    claimed = _claim(chat)
    assert claimed is not None
    assert (claimed.id, claimed.target_turn_id) == (follower, chat.turn_id)
    assert chat.deliveries.get(elsewhere).status == 'QUEUED'
