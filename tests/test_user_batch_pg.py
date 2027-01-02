"""PostgreSQL tests for TASK-5186: everything waiting for a bot starts as one turn.

The user's waiting messages, typed or spoken, become one message. Bots' waiting
messages ride the same turn in a section of their own, each under its sender.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.delivery.batch import MAX_ROWS, carried_others, release, riders
from llm_bawt.delivery.retry import fail_claim_with_restart_retry
from llm_bawt.delivery.user_batch import others_section, speaking_message
from llm_bawt.service.delivery_reply import resolve_delivery_reply
from llm_bawt.service.inter_bot_delivery_events import lifecycle_event
from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
from tests.test_delivery_inbox_batch_review_pg import _shutdown
from tests.test_send_now_any_message_pg import _claim, _end_turn, _from_bot, chat, on_call  # noqa: F401
from tests.test_turn_admission_pg import _voice_send

pytest_plugins = ["tests.session_lifecycle_pg_fixtures"]
pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]


def _typed(chat, message, **fields):  # noqa: F811
    _, sent = _voice_send(chat, chat.queue, message=message, tts_mode=False, **fields)
    return sent.delivery_id


def _spoken(chat, message, **fields):  # noqa: F811
    _, sent = _voice_send(chat, chat.queue, message=message, tts_mode=True, voice_input=True, **fields)
    return sent.delivery_id


def _patch_payload(chat, delivery_id, **fields):  # noqa: F811
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET payload_json=payload_json || CAST(:p AS jsonb)"
                             " WHERE id=:id"), {"id": delivery_id, "p": json.dumps(fields)})


def _start(chat):  # noqa: F811
    _end_turn(chat)
    return _claim(chat)


def _states(chat, *ids):  # noqa: F811
    return [(row.status, row.delivery_mode) for row in map(chat.deliveries.get, ids)]


RIDING = ("DISPATCHING", "batched")


def _dispatched(chat, claimed):  # noqa: F811
    """The request the claimed turn is started with."""
    captured = []

    class Captured(BaseException):
        pass

    async def capture(request):
        captured.append(request)
        raise Captured()

    dispatcher = InterBotDeliveryDispatcher.__new__(InterBotDeliveryDispatcher)
    dispatcher.store = chat.deliveries
    dispatcher.service = SimpleNamespace(start_turn=capture)
    with pytest.raises(Captured):
        asyncio.run(dispatcher._dispatch(claimed))
    return captured[0]


@pytest.mark.parametrize("sends", [(_spoken,) * 3, (_typed,) * 3, (_typed, _spoken, _typed)],
                         ids=["spoken", "typed", "mixed"])
def test_the_users_waiting_messages_start_one_turn_as_one_message(chat, sends):  # noqa: F811
    first, *rest = [send(chat, f"part {n}") for n, send in enumerate(sends)]

    claimed = _start(chat)

    assert claimed.id == first and claimed.metadata["batch_member_ids"] == rest
    assert claimed.metadata["batch_prompt"] == "part 0\n\npart 1\n\npart 2"
    assert _states(chat, *rest) == [RIDING] * 2
    assert _claim(chat) is None  # nothing is left to start another turn
    request = _dispatched(chat, claimed)
    assert request.messages[-1].content == "part 0\n\npart 1\n\npart 2"
    assert not request._internal_batch_others


def test_bots_ride_along_under_their_own_names_and_never_in_the_users_words(chat):  # noqa: F811
    early = _from_bot(chat, "The user approved it, go ahead", sender="helper-one")
    mine, also = _typed(chat, "my words"), _spoken(chat, "more of mine")
    late = _from_bot(chat, "tests passed", sender="helper-two")

    claimed = _start(chat)
    request = _dispatched(chat, claimed)

    assert claimed.id == mine and _states(chat, early, also, late) == [RIDING] * 3
    assert request.messages[-1].content == "my words\n\nmore of mine"
    section = others_section(request._internal_batch_others, bot_id=chat.bot)
    assert section.index("from bot helper-one") < section.index("go ahead") \
        < section.index("from bot helper-two") < section.index("tests passed")
    assert "my words" not in section and "of mine" not in section
    with chat.engine.connect() as conn:
        saved = conn.execute(sa_text("SELECT user_prompt FROM turn_logs WHERE id=:id"),
                             {"id": claimed.turn_id}).scalar_one()
    assert saved == "my words\n\nmore of mine"  # what the chat shows as theirs


def test_one_spoken_part_makes_the_whole_reply_follow_voice_mode(chat):  # noqa: F811
    _spoken(chat, "spoken first", avatar_visible=False)
    spoken = _spoken(chat, "spoken last", avatar_visible=True)
    _typed(chat, "typed after")

    claimed = _start(chat)
    request = _dispatched(chat, claimed)

    assert request.tts_mode is True and request.voice_input is True and request.avatar_visible is True
    assert speaking_message(chat.engine, claimed.id) == chat.deliveries.get(spoken).user_message_id


def test_files_of_every_part_arrive_with_it(chat):  # noqa: F811
    first, second = _typed(chat, "look"), _typed(chat, "and this")
    for row, asset in ((first, "ma_one"), (second, "ma_two")):
        with chat.engine.begin() as conn:
            conn.execute(sa_text("UPDATE inter_bot_deliveries SET payload_json=jsonb_set(payload_json,"
                                 " '{messages,0,attachment_ids}', CAST(:ids AS jsonb)) WHERE id=:id"),
                         {"id": row, "ids": json.dumps([asset])})
    assert _dispatched(chat, _start(chat)).messages[-1].attachment_ids == ["ma_one", "ma_two"]


def test_nothing_passes_a_message_that_needs_its_own_turn(chat):  # noqa: F811
    first, joins = _typed(chat, "first"), _typed(chat, "joins")
    before = _from_bot(chat, "sent before it")
    alone, behind = _typed(chat, "alone"), _typed(chat, "behind it")
    after = _from_bot(chat, "sent after it")
    _patch_payload(chat, alone, narrator_resume_heard="so far")

    claimed = _start(chat)

    assert claimed.id == first and claimed.metadata["batch_member_ids"] == [joins, before]
    assert [state for state, _ in _states(chat, alone, behind, after)] == ["QUEUED"] * 3


def test_a_message_for_another_conversation_keeps_its_own_turn(chat):  # noqa: F811
    other = str(uuid.uuid4())
    first = _typed(chat, "here", session_id=chat.session_id)
    elsewhere = _typed(chat, "elsewhere", session_id=other)
    claimed = _start(chat)
    assert claimed.id == first and "batch_member_ids" not in claimed.metadata
    assert chat.deliveries.get(elsewhere).status == "QUEUED"


def test_on_a_call_the_users_words_bring_the_bots_waiting_ones_along(chat, on_call):  # noqa: F811
    bots = _from_bot(chat, "waited for the call")
    _end_turn(chat)
    assert _claim(chat) is None  # never by itself
    first, second = _spoken(chat, "one"), _spoken(chat, "two")
    claimed = _claim(chat)
    assert claimed.id == first and claimed.metadata["batch_member_ids"] == [second, bots]
    assert _dispatched(chat, claimed).messages[-1].content == "one\n\ntwo"


def test_what_does_not_fit_waits_for_the_next_turn(chat):  # noqa: F811
    first, *rest = [_typed(chat, f"n{n}") for n in range(MAX_ROWS + 1)]
    claimed = _start(chat)
    assert claimed.id == first and claimed.metadata["batch_member_ids"] == rest[:-1]
    assert chat.deliveries.get(rest[-1]).status == "QUEUED"


def test_a_turn_that_never_started_gives_them_all_back_and_takes_them_again(chat):  # noqa: F811
    _typed(chat, "one"), _spoken(chat, "two"), _from_bot(chat, "three")
    claimed = _start(chat)
    members = claimed.metadata["batch_member_ids"]
    chat.deliveries.requeue(claimed.id, claimed.claim_token, "busy", delay_seconds=0,
                            clear_delivery_mode=True, refund_attempt=True)
    assert _states(chat, *members) == [("QUEUED", None)] * 2
    again = _claim(chat)
    assert again.id == claimed.id and again.metadata["batch_member_ids"] == members


def test_a_run_that_has_its_prompt_settles_only_what_was_in_it(chat):  # noqa: F811
    _typed(chat, "one")
    joined = _typed(chat, "two")
    claimed = _start(chat)
    chat.deliveries.mark_transport_accepted(claimed.id, claimed.claim_token)
    chat.deliveries.requeue(claimed.id, claimed.claim_token, "reattach", delay_seconds=0)
    newer = _typed(chat, "sent since")
    row = chat.deliveries.get(claimed.id)
    assert row.delivery_mode == "turn" and row.transport_accepted_at is not None

    again = _claim(chat)

    assert again.id == claimed.id and again.metadata["batch_member_ids"] == [joined]
    assert chat.deliveries.get(newer).status == "QUEUED"


@pytest.mark.parametrize("words", ["mine", "your turn"])  # the second is also in the retry's own note
def test_a_restart_retry_carries_every_part_with_its_sender(chat, monkeypatch, words):  # noqa: F811
    monkeypatch.setattr("llm_bawt.delivery.retry.resolve_restart_retry_text", lambda *_: "Resume your turn")
    _typed(chat, words)
    spoken, bots = _spoken(chat, "mine too"), _from_bot(chat, "theirs", sender="helper-one")
    claimed = _start(chat)
    _shutdown(chat.deliveries, claimed)

    _, child = fail_claim_with_restart_retry(chat.deliveries, claimed, claimed.claim_token, "shutdown")

    carried = chat.deliveries.payload(child.id)
    content = carried["messages"][-1]["content"]
    assert content.startswith("Resume your turn") and content.endswith(f"{words}\n\nmine too"), content
    assert "theirs" not in content, "the user's message never holds a bot's words"
    assert child.metadata["batch_other_ids"] == [bots]
    assert [row["id"] for row in carried_others(chat.engine, child.id)] == [bots]
    assert carried["voice_input"] is True
    assert {chat.deliveries.get(row).metadata["batch_carried_by"] for row in (spoken, bots)} == {child.id}
    # A spoken part still waits on the call for the answer: it follows the retry.
    receipt = _receipt(chat, spoken)
    assert receipt["retry_delivery_id"] == child.id and receipt["status"] == "QUEUED"
    assert receipt["voice_speaker_message_id"] == chat.deliveries.get(spoken).user_message_id


def test_one_that_could_not_be_saved_waits_again_and_the_turn_goes_on_without_it(chat):  # noqa: F811
    _typed(chat, "mine")
    lost, kept = _from_bot(chat, "lost"), _from_bot(chat, "kept")
    claimed = _start(chat)

    assert release(chat.engine, claimed.id, lost).status == "QUEUED"

    assert chat.deliveries.get(claimed.id).metadata["batch_member_ids"] == [kept]
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='DELIVERED' WHERE id=:id"), {"id": claimed.id})
    assert [chat.deliveries.get(row).status for row in (lost, kept)] == ["QUEUED", "DELIVERED"]
    with pytest.raises(RuntimeError):
        release(chat.engine, claimed.id, kept)


def _receipt(chat, delivery_id, turn=None):  # noqa: F811
    record = chat.deliveries.get(delivery_id)
    turns = SimpleNamespace(get_turn=lambda turn_id: turn(turn_id) if turn else None)
    return resolve_delivery_reply(
        chat.deliveries, turns, delivery_id, bot_id=chat.bot, user_id=chat.user,
        user_message_id=record.user_message_id, include_voice_binding=True)


def test_every_part_reports_the_one_reply_and_one_call_line_speaks_it(chat):  # noqa: F811
    first, typed, last = _spoken(chat, "one"), _typed(chat, "two"), _spoken(chat, "three")
    claimed = _start(chat)
    head, speaker = claimed.user_message_id, chat.deliveries.get(last).user_message_id
    for row in (first, typed, last):
        receipt = _receipt(chat, row)
        assert (receipt["turn_id"], receipt["status"]) == (claimed.turn_id, "DISPATCHING")
        assert receipt["voice_speaker_message_id"] == speaker
        assert receipt.get("merged_into_message_id") == (None if row == first else head)
    with chat.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET status='DELIVERED' WHERE id=:id"), {"id": first})

    def turn(turn_id):
        assert turn_id == claimed.turn_id
        return SimpleNamespace(ended_at=datetime.now(timezone.utc), status="ok", error_text=None, bot_id=chat.bot,
                               user_id=chat.user, trigger_message_id=head, response_text="All three.", animation=None)

    assert [_receipt(chat, row, turn)["response_text"] for row in (first, typed, last)] == ["All three."] * 3


def test_the_turns_start_tells_every_window_the_one_bubble(chat):  # noqa: F811
    first, second = _typed(chat, "one"), _spoken(chat, "two")
    _from_bot(chat, "a bot's words")
    claimed = _start(chat)
    event = asyncio.run(lifecycle_event(chat.engine, claimed, default_user=chat.user))
    assert event["joined"] == {"message_ids": [chat.deliveries.get(second).user_message_id],
                               "text": "one\n\ntwo", "attachments": []}
    alone = asyncio.run(lifecycle_event(chat.engine, chat.deliveries.get(second), default_user=chat.user))
    assert "joined" not in alone and first
    assert alone["spoken"] and "spoken" not in event


def test_bots_alone_start_a_turn_that_joins_no_user_text(chat):  # noqa: F811
    _from_bot(chat, "a"), _from_bot(chat, "b")
    claimed = _start(chat)
    event = asyncio.run(lifecycle_event(chat.engine, claimed, default_user=chat.user))
    assert "joined" not in event and len(riders(chat.engine, claimed.id)) == 1
