"""PostgreSQL admission lock and reservation fencing integration tests."""

from __future__ import annotations

import asyncio
import json
import threading
import uuid
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.service import session_resumption as receipts
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.delivery.turn_admission import AdmissionClaim, AdmissionFenceLost, TargetBusy
from tests.pg_isolation import isolated_pg_store
from tests.pg_lock_wait import wait_blocked_by
from tests.support.gates import _mcp_claim
from tests.turn_fakes import finished_turn
from tests.support.terminal_turns import end_turn, start_run

pytestmark = pytest.mark.usefixtures("private_app_pg")


# ---------------------------------------------------------------------------
# PostgreSQL: the real lock, classification and reservation fence
#
# The shared guard refuses a non-*_test database BEFORE any store construction.
# A skipped integration test is not evidence of passing PostgreSQL behavior.
# ---------------------------------------------------------------------------


@pytest.fixture
def pg_turns():
    from llm_bawt.service.turn_logs import TurnLogStore

    store = isolated_pg_store(TurnLogStore)
    if store.engine is None:
        pytest.skip("PostgreSQL unavailable")
    bot = f"test-admission-{uuid.uuid4().hex}"
    yield store, bot
    with store.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM turn_logs WHERE bot_id=:bot"), {"bot": bot})


def _open(store, bot, status="streaming", turn_id=None):
    turn_id = turn_id or f"turn-{uuid.uuid4().hex}"
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id,
                                   status, user_prompt, response_text, ended_at)
            VALUES (:id, now(), '/test', true, :bot, 'operator', :status, '', '', NULL)
        """), {"id": turn_id, "bot": bot, "status": status})
    return turn_id


def _owner_claim(owner="owner-a", fence=None):
    return AdmissionClaim(owner=owner, fence=fence or (lambda conn: True))


def _save(
    store, bot, *, turn_id=None, admission=None, claim=None, connection=None,
    assistant_id=None,
):
    payload = {"messages": []}
    if admission:
        payload["admission"] = admission
    return store.save_turn(
        turn_id=turn_id or f"turn-{uuid.uuid4().hex}", request_id="r",
        path="/v1/chat/completions", stream=True, model="m", bot_id=bot,
        user_id="operator", status="streaming", latency_ms=None, user_prompt="hi",
        request_payload=payload, response_text="", tool_calls=None,
        admission_claim=claim, connection=connection,
        assistant_message_id=assistant_id or str(uuid.uuid4()),
    )


def _reserve(store, bot, turn_id, *, owner="owner-a", fence=None):
    return store.reserve_idle_turn(
        turn_id=turn_id, bot_id=bot, user_id="operator", user_prompt="continuation",
        request_json={"admission": "idle_only"}, trigger_message_id=str(uuid.uuid4()),
        # One turn keeps one reply id, however often it is reserved again.
        assistant_message_id=str(uuid.uuid5(uuid.NAMESPACE_URL, turn_id)), owner=owner, fence=fence,
    )


def _assert_waiting_on_holder(engine, holding_conn, worker, *, timeout=5.0):
    """Observe a real PG lock wait, not merely a thread that has not run yet."""
    holder_pid = holding_conn.execute(sa_text("SELECT pg_backend_pid()")).scalar_one()
    wait_blocked_by(engine, holder_pid, worker, timeout=timeout)


@pytest.mark.integration
def test_protocol_admission_returns_the_initial_committed_lease(pg_turns):
    from llm_bawt.service.turn_terminal_protocol import TurnTerminalProtocol

    turns, bot = pg_turns
    turn_id = f"turn-{uuid.uuid4().hex}"
    assistant_id = str(uuid.uuid4())
    lease = _save(turns, bot, turn_id=turn_id, assistant_id=assistant_id)
    row = turns.get_turn(turn_id)
    assert row.terminal_protocol_state == "binding"
    assert row.assistant_message_id == assistant_id and row.history_session_id is None
    assert row.follower_owner == lease.token and row.follower_lease_until == lease.expires_at
    assert row.id == lease.turn_id
    protocol = TurnTerminalProtocol(turns)
    assert turn_id not in protocol.recoverable_ids()
    assert protocol.claim(turn_id) is None
    assert protocol.renew(lease).token == lease.token


@pytest.mark.integration
def test_protocol_admission_lease_and_marker_rollback_with_the_shared_transaction(pg_turns):
    turns, bot = pg_turns
    turn_id = f"turn-{uuid.uuid4().hex}"
    with pytest.raises(RuntimeError, match="rollback admission"):
        with turns.engine.begin() as connection:
            lease = _save(
                turns, bot, turn_id=turn_id,
                assistant_id=str(uuid.uuid4()), connection=connection,
            )
            row = connection.execute(sa_text(
                "SELECT terminal_protocol_state, follower_owner FROM turn_logs WHERE id=:id"
            ), {"id": turn_id}).mappings().one()
            assert row["terminal_protocol_state"] == "binding" and row["follower_owner"] == lease.token
            raise RuntimeError("rollback admission")
    assert turns.get_turn(turn_id) is None


@pytest.mark.integration
@pytest.mark.parametrize("committed", [False, True], ids=["binding", "committed"])
def test_durable_retry_reservation_never_rearms_a_protocol_attempt(pg_turns, committed):
    from llm_bawt.delivery.turn_admission import write_reservation
    from llm_bawt.service.turn_terminal_protocol import TurnTerminalProtocol

    turns, bot = pg_turns
    turn_id = f"turn-{uuid.uuid4().hex}"
    lease = _save(turns, bot, turn_id=turn_id, assistant_id=str(uuid.uuid4()))
    if committed:
        TurnTerminalProtocol(turns).commit(
            lease, status="error", end_reason="setup_error", error_text="immutable outcome",
        )
    before = turns.get_turn(turn_id).model_dump()
    with turns.engine.begin() as conn:
        assert not write_reservation(
            conn, turn_id=turn_id, bot_id=bot, user_id="operator", user_prompt="retry",
            request_json={"inter_bot_delivery_id": "delivery"},
            trigger_message_id=str(uuid.uuid4()), assistant_message_id=str(uuid.uuid4()),
        )
    assert turns.get_turn(turn_id).model_dump() == before


@pytest.mark.integration
def test_ordinary_agent_starts_enqueue_atomically_and_claim_fifo(pg_turns):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.ordinary_turn_queue import OrdinaryTurnQueue

    turns, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    queue = OrdinaryTurnQueue(turns, deliveries)

    def send(message, *, message_id=None, assistant_id=None, after_turn=False):
        request = ChatCompletionRequest(
            bot_id=bot, user="operator", model="test-model", stream=True,
            messages=[ChatMessage(role="user", content=message)],
            user_message_id=message_id or str(uuid.uuid4()),
            assistant_message_id=assistant_id or str(uuid.uuid4()),
            augment_memory=False, after_turn=after_turn,
        )
        result = queue.decide(
            request=request, bot_id=bot, user_id="operator", user_prompt=message,
        )
        return request, result

    try:
        first_req, first = send("first")
        assert first.state == "queued" and first.delivery_id
        assert turns.get_turn(first.turn_id) is None  # HTTP admission never opens a turn
        _, active_retry = send("first", message_id=first_req.user_message_id,
                               assistant_id=first_req.assistant_message_id)
        assert active_retry.delivery_id == first.delivery_id
        second_assistant = str(uuid.uuid4())
        second_req, second = send("second", assistant_id=second_assistant)
        assert second.state == "queued" and second.delivery_id
        assert turns.get_turn(second.turn_id) is None
        payload = deliveries.payload(second.delivery_id)
        assert payload["messages"] == [{"role": "user", "content": "second"}]
        # TASK-3406: typed text may steer a running turn; idle, it still starts one.
        assert payload["prefer_steer"] is True and payload["user_text_steer"] is True
        # TASK-3514: "Send after this turn" never steers; it waits for its own turn.
        _, later = send("later", after_turn=True)
        later_payload = deliveries.payload(later.delivery_id)
        assert later_payload["prefer_steer"] is False and "user_text_steer" not in later_payload
        assert payload["assistant_message_id"] == second_assistant
        assert payload["augment_memory"] is False
        _, duplicate = send("second", message_id=second_req.user_message_id,
                            assistant_id=second_assistant)
        assert duplicate.delivery_id == second.delivery_id
        from llm_bawt.request_identity import IdentityConflict
        with pytest.raises(IdentityConflict):
            send("changed", message_id=second_req.user_message_id,
                 assistant_id=second_assistant)
        claimed_first = deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)
        assert claimed_first and claimed_first.id == first.delivery_id
        assert claimed_first.status == "DISPATCHING" and claimed_first.turn_id == first.turn_id
        assert turns.get_turn(first.turn_id).status == "reserved"
        assert deliveries.claim_next(bot, claim_owner="other", steer_capable=True) is None
        with turns.engine.begin() as conn:
            conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"),
                         {"id": first.turn_id})
        deliveries.mark_delivered(first.delivery_id, claimed_first.claim_token,
                                  response_model=None, response_chars=0)
        _, terminal_retry = send("first", message_id=first_req.user_message_id,
                                 assistant_id=first_req.assistant_message_id)
        assert terminal_retry.delivery_id == first.delivery_id
        assert terminal_retry.receipt()["status"] == "DELIVERED"
        claimed = deliveries.claim_next(bot, claim_owner="worker", steer_capable=True)
        assert claimed and claimed.id == second.delivery_id
        assert claimed.status == "DISPATCHING" and claimed.turn_id == second.turn_id
        assert first_req.user_message_id == first.user_message_id
    finally:
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE target_bot_id=:bot"),
                         {"bot": bot})


def _voice_queue(rig):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.ordinary_turn_queue import OrdinaryTurnQueue
    from llm_bawt.service.turn_logs import TurnLogStore

    turns = TurnLogStore(rig.config)
    deliveries = InterBotDeliveryStore(rig.config)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""UPDATE turn_logs SET ended_at=NULL,status='streaming',
            agent_backend='claude-code',agent_steer_caps='next',
            agent_session_key=:key,agent_request_id='req-active' WHERE id=:id"""),
                     {"id": rig.turn_id, "key": f"{rig.bot}:{rig.user}"})
        conn.execute(sa_text("""UPDATE bot_profiles SET bot_type='agent',harness='claude-code'
            WHERE slug=:bot"""), {"bot": rig.bot})
    return turns, deliveries, OrdinaryTurnQueue(turns, deliveries)


def _voice_send(rig, queue, **fields):
    message = fields.pop("message", "spoken request")
    request = ChatCompletionRequest(
        bot_id=rig.bot, user=rig.user, stream=True, tts_mode=fields.pop("tts_mode", True),
        messages=[ChatMessage(role="user", content=message)],
        user_message_id=str(uuid.uuid4()), **fields,
    )
    return request, queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt=message)


@pytest.mark.integration
@pytest.mark.parametrize("first_has_proof", [False, True])
def test_ordinary_queue_keeps_only_the_first_verified_admission(rig, monkeypatch, first_has_proof):
    from llm_bawt import inspection_admission as inspection
    from llm_bawt.message_authorship import AuthorReference
    from llm_bawt.service.inter_bot_claims import validate_inter_bot_claim

    origin = "https://tenant.invalid"
    now = 1_700_000_000
    monkeypatch.setenv("BAWTHUB_INSPECTION_ORIGIN", origin)
    monkeypatch.setattr(inspection, "time", SimpleNamespace(time=lambda: now))
    _, deliveries, queue = _voice_queue(rig)
    prompt = "Inspect Tasks"
    request = ChatCompletionRequest(
        bot_id=rig.bot, user=rig.user, stream=True, user_message_id=str(uuid.uuid4()),
        messages=[ChatMessage(role="user", content=prompt)],
    )
    original = inspection.WebInspectionAdmission(rig.bot, rig.user, "owner-account", origin, now - 10)
    request._inspection_web_admission = original if first_has_proof else None
    decision = queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt=prompt)
    new_proof = original._replace(admitted_at=now)
    request._inspection_web_admission = new_proof
    replay = queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt=prompt)
    assert replay.delivery_id == decision.delivery_id
    payload = deliveries.payload(decision.delivery_id)
    assert payload.pop(inspection.INSPECTION_QUEUE_FIELD, None) == (list(original) if first_has_proof else None)

    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET ended_at=now(),status='ok' WHERE id=:id"), {"id": rig.turn_id})
    claim = deliveries.claim_next(rig.bot, claim_owner="inspection-test", steer_capable=False)
    assert claim.id == decision.delivery_id and claim.status == "DISPATCHING"
    queued = ChatCompletionRequest.model_validate({**payload, "inter_bot_claim_token": claim.claim_token})
    service = SimpleNamespace(dispatcher=SimpleNamespace(store=deliveries))
    # Even a fresh first-party web proof cannot upgrade a dispatcher claim.
    queued._inspection_web_admission = new_proof
    assert validate_inter_bot_claim(service, queued) == AuthorReference.user(rig.user)
    assert queued._inspection_web_admission == (original if first_has_proof else None)
    if first_has_proof:
        monkeypatch.setattr(inspection, "time", SimpleNamespace(time=lambda: now + 291))
        validate_inter_bot_claim(service, queued)
        assert queued._inspection_web_admission is None


@pytest.mark.integration
def test_voice_steers_next_past_same_authors_typed_wait_without_changing_author(rig, monkeypatch):
    from llm_bawt.message_authorship import AuthorReference
    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
    from llm_bawt.service import steer_turn
    from llm_bawt.service.routes import chat

    turns, deliveries, queue = _voice_queue(rig)
    # TTS output does NOT mean voice input. Typed text for another conversation
    # can't steer this run, so it waits for the turn to end (TASK-3406).
    _, typed = _voice_send(rig, queue, session_id=str(uuid.uuid4()))
    request, voice = _voice_send(rig, queue, voice_input=True, tts_mode=False, session_id=rig.session_id)
    assert deliveries.payload(typed.delivery_id)["prefer_steer"] is True
    assert "steer_capable" not in typed.receipt() and "busy" not in typed.receipt()
    assert deliveries.payload(voice.delivery_id)["prefer_steer"] is True
    assert voice.receipt()["steer_capable"] is True and voice.receipt()["busy"] is True
    claimed = deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=False)
    assert claimed.id == voice.delivery_id and claimed.status == "STEERING"
    assert claimed.target_turn_id == rig.turn_id and turns.get_turn(voice.turn_id) is None
    assert deliveries.get(typed.delivery_id).status == "QUEUED"
    assert claimed.author == AuthorReference.user(rig.user)
    steer = AsyncMock(return_value=SimpleNamespace(ok=True, persisted=True))
    monkeypatch.setattr(steer_turn, "steer_active_turn", steer)
    monkeypatch.setattr("llm_bawt.delivery.reply_channel.delivery_reply_channel_note", lambda record: "")
    service = SimpleNamespace(config=rig.config)
    dispatcher = InterBotDeliveryDispatcher(service)
    asyncio.run(dispatcher._steer(claimed))
    sent = steer.await_args.args[1]
    assert sent.priority == "next" and sent.turn_id == rig.turn_id
    assert sent.session_id == rig.session_id and sent.message_id == request.user_message_id
    assert steer.await_args.kwargs["author"] == AuthorReference.user(rig.user)
    # C1: persistence accepts the steer; only its own STARTED proves delivery.
    parked = deliveries.get(voice.delivery_id)
    assert parked.status == "STEERING" and parked.claim_token is None
    assert parked.delivered_at is None


@pytest.mark.integration
@pytest.mark.parametrize("selected", ["none", "same"])
def test_typed_text_queued_behind_a_running_turn_steers_it_in_order(rig, monkeypatch, selected):
    """TASK-3406: a `/msg` (no session) or a composer send in the run's own
    conversation joins the running turn at its next step, oldest first."""
    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
    from llm_bawt.service import steer_turn

    turns, deliveries, queue = _voice_queue(rig)
    fields = {} if selected == "none" else {"session_id": rig.session_id}
    first_req, first = _voice_send(rig, queue, tts_mode=False, message="stop please", **fields)
    _, second = _voice_send(rig, queue, tts_mode=False, message="and then this", **fields)
    claimed = deliveries.claim_next(rig.bot, claim_owner="w", steer_capable=False)
    assert claimed.id == first.delivery_id and claimed.status == "STEERING"
    assert claimed.target_turn_id == rig.turn_id and turns.get_turn(first.turn_id) is None
    steer = AsyncMock(return_value=SimpleNamespace(ok=True, persisted=True))
    monkeypatch.setattr(steer_turn, "steer_active_turn", steer)
    monkeypatch.setattr("llm_bawt.delivery.reply_channel.delivery_reply_channel_note", lambda record: "")
    asyncio.run(InterBotDeliveryDispatcher(SimpleNamespace(config=rig.config))._steer(claimed))
    sent = steer.await_args.args[1]
    assert sent.message_id == first_req.user_message_id and sent.priority == "next"
    assert sent.session_id == fields.get("session_id")
    assert deliveries.get(second.delivery_id).status == "QUEUED"


@pytest.mark.integration
def test_accepted_typed_steer_retries_its_pinned_target_after_the_run_ends(rig):
    """Review r1 B1: a requeued, possibly-accepted typed steer never becomes a
    fresh turn because the readiness fence no longer passes."""
    turns, deliveries, queue = _voice_queue(rig)
    _, decision = _voice_send(rig, queue, tts_mode=False, message="stop please")
    claimed = deliveries.claim_next(rig.bot, claim_owner="w", steer_capable=True)
    assert claimed.status == "STEERING" and claimed.target_turn_id == rig.turn_id
    assert deliveries.requeue(decision.delivery_id, claimed.claim_token, "steer_not_persisted",
                              delay_seconds=0)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"),
                     {"id": rig.turn_id})
    again = deliveries.claim_next(rig.bot, claim_owner="w2", steer_capable=True)
    assert again.id == decision.delivery_id
    assert again.status == "STEERING" and again.target_turn_id == rig.turn_id
    assert turns.get_turn(decision.turn_id) is None


def _stop_swept(message_id, content, session_id, *, readmit=True):
    meta = {"message_id": message_id, "state": "cancelled", "origin": "user", "proof": "stop_sweep"}
    if readmit:
        meta["readmit"] = json.dumps({"content": content, "session_id": session_id, "attachment_ids": []})
    return meta


def _stop_service(turns, deliveries, queue):
    dispatcher = SimpleNamespace(store=deliveries, announce_admitted=Mock(), wake=Mock())
    return SimpleNamespace(_turn_log_store=turns, _ordinary_turn_queue=queue,
                           dispatcher=dispatcher)


def _history_count(rig, *ids):
    with rig.engine.begin() as conn:
        return conn.execute(sa_text("SELECT count(*) FROM messages WHERE bot_id=:bot AND id = ANY(:ids)"),
                            {"bot": rig.bot, "ids": list(ids)}).scalar()


@pytest.mark.integration
def test_stop_swept_user_steers_queue_once_in_order_before_their_history_commits(rig):
    """TASK-3406: a user steer Stop proved unstarted becomes the next ordinary
    turn in its conversation, oldest first, under its own UUID. Review B1:
    admission needs no history row; the route's later write is the one row."""
    from llm_bawt.service.stop_swept_steer import readmit_stop_swept_steer

    turns, deliveries, queue = _voice_queue(rig)
    service = _stop_service(turns, deliveries, queue)
    first, second = str(uuid.uuid4()), str(uuid.uuid4())

    def readmit(message_id, content):
        return readmit_stop_swept_steer(service, _stop_swept(message_id, content, rig.session_id),
                                        bot_id=rig.bot, user_id=rig.user)

    a, b = readmit(first, "steer one"), readmit(second, "steer two")
    assert _history_count(rig, first, second) == 0  # the route has not committed yet
    assert readmit(first, "steer one").delivery_id == a.delivery_id  # a replay is the same row
    assert (a.user_message_id, b.user_message_id) == (first, second)
    payload = deliveries.payload(a.delivery_id)
    assert payload["session_id"] == rig.session_id
    assert payload["messages"] == [{"role": "user", "content": "steer one"}]
    assert payload["prefer_steer"] is False and "user_text_steer" not in payload
    # The route's history write lands now, then dispatch persists the same UUID:
    # both upsert, leaving exactly one row per message.
    from llm_bawt.memory.postgresql_short_term import PostgreSQLShortTermManager
    memory = PostgreSQLShortTermManager(rig.config, bot_id=rig.bot, user_id=rig.user)
    for _ in range(2):
        memory.add_message("user", "steer one", message_id=first, session_id=rig.session_id)
    assert _history_count(rig, first) == 1
    with rig.engine.begin() as conn:
        rows = conn.execute(sa_text(
            "SELECT count(*) FROM inter_bot_deliveries WHERE target_bot_id=:bot"), {"bot": rig.bot}).scalar()
    assert rows == 2


@pytest.mark.integration
def test_stop_swept_steer_claimed_before_teardown_waits_for_its_own_turn(rig):
    """Review: a claim while the stopped run's row is still open must not steer
    the message into the dying run; it starts as the next ordinary turn."""
    from llm_bawt.service.stop_swept_steer import readmit_stop_swept_steer

    turns, deliveries, queue = _voice_queue(rig)  # the run is still streaming, steer-ready
    service = _stop_service(turns, deliveries, queue)
    message_id = str(uuid.uuid4())
    decision = readmit_stop_swept_steer(
        service, _stop_swept(message_id, "after stop", rig.session_id), bot_id=rig.bot, user_id=rig.user)
    assert deliveries.claim_next(rig.bot, claim_owner="w", steer_capable=True) is None
    record = deliveries.get(decision.delivery_id)
    assert record.status == "QUEUED" and record.target_turn_id is None
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='aborted', ended_at=now() WHERE id=:id"),
                     {"id": rig.turn_id})
    claimed = deliveries.claim_next(rig.bot, claim_owner="w", steer_capable=True)
    assert claimed.id == decision.delivery_id and claimed.status == "DISPATCHING"
    assert claimed.turn_id == decision.turn_id


@pytest.mark.integration
def test_stop_swept_steer_without_readmit_falls_back_to_history_or_fails(rig):
    from llm_bawt.service.stop_swept_steer import readmit_stop_swept_steer

    turns, deliveries, queue = _voice_queue(rig)
    service = _stop_service(turns, deliveries, queue)
    saved, missing = str(uuid.uuid4()), str(uuid.uuid4())
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO messages (bot_id, id, role, content, timestamp, session_id)
            VALUES (:bot, :id, 'user', 'saved text', 2, :session)
        """), {"bot": rig.bot, "id": saved, "session": rig.session_id})
    decision = readmit_stop_swept_steer(service, _stop_swept(saved, "", None, readmit=False),
                                        bot_id=rig.bot, user_id=rig.user)
    assert deliveries.payload(decision.delivery_id)["messages"] == [{"role": "user", "content": "saved text"}]
    with pytest.raises(LookupError):
        readmit_stop_swept_steer(service, _stop_swept(missing, "", None, readmit=False),
                                 bot_id=rig.bot, user_id=rig.user)
    assert _history_count(rig, saved) == 1


class _RunStream:
    """Fake async Redis holding one run stream; pages like XRANGE."""

    def __init__(self, request_id, metas):
        from agent_bridge.publisher import RUN_STREAM_PREFIX

        self.key = f"{RUN_STREAM_PREFIX}{request_id}"
        noise = {"kind": "assistant_delta", "text": "hi", "raw": None}
        events = [noise] + [{"kind": "steer_lifecycle", "raw": meta} for meta in metas]
        self.rows = [(f"{i + 1}-0".encode(), {b"payload": json.dumps(e).encode()}) for i, e in enumerate(events)]

    async def xrange(self, key, min, max, count):
        if key != self.key:
            return []
        start = 0
        if min.startswith("("):
            start = next(i for i, (rid, _) in enumerate(self.rows) if rid.decode() == min[1:]) + 1
        return self.rows[start:start + count]


@pytest.mark.integration
def test_startup_queues_stop_swept_steers_a_restart_lost_once(rig, monkeypatch):
    """TASK-3437: the app restarted after the bridge's stop_sweep event but
    before admission committed. The startup step rereads the run stream and
    queues the steer as the next turn once; a steer already queued live, a
    user's own Cancel and a completed turn's stream are left alone."""
    from datetime import datetime, timedelta, timezone

    from llm_bawt.service.recovery import stop_swept
    from llm_bawt.service.recovery.base import SweepScope
    from llm_bawt.service.stop_swept_steer import readmit_stop_swept_steer

    monkeypatch.setattr(stop_swept, "PAGE", 2)  # exercise paging
    turns, deliveries, queue = _voice_queue(rig)
    service = _stop_service(turns, deliveries, queue)
    lost, live = str(uuid.uuid4()), str(uuid.uuid4())
    cancel = {**_stop_swept(str(uuid.uuid4()), "own cancel", rig.session_id), "proof": "sweep_receipt"}
    queued_live = readmit_stop_swept_steer(service, _stop_swept(live, "queued live", rig.session_id),
                                           bot_id=rig.bot, user_id=rig.user)
    redis = _RunStream("req-active", [_stop_swept(lost, "lost in restart", rig.session_id),
                                      cancel, _stop_swept(live, "queued live", rig.session_id)])
    step = stop_swept.StopSweptSteersStep(
        started_at=datetime.now(timezone.utc) + timedelta(seconds=5),
        redis=lambda: redis, service=lambda: service)

    def run():
        scope = SweepScope(engine=rig.engine, now=datetime.now(timezone.utc), dry_run=False,
                           bots=frozenset({rig.bot}))
        return asyncio.run(step.run(scope))

    report = run()
    assert [c["message_id"] for c in report.found] == [lost, live]
    assert [d["message_id"] for d in report.done] == [lost]
    record = deliveries.get(report.done[0]["delivery_id"])
    assert record.user_message_id == lost and record.status == "QUEUED"
    assert deliveries.payload(record.id)["messages"] == [{"role": "user", "content": "lost in restart"}]
    assert record.id != queued_live.delivery_id
    assert run().done == []  # a second boot finds it queued
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"),
                     {"id": rig.turn_id})
    assert run().found == []  # a completed turn was never stopped


@pytest.mark.integration
@pytest.mark.parametrize("case", ["other_session", "new", "send_anyway"])
def test_typed_sends_that_must_not_steer_wait_for_the_turn(rig, case):
    _, deliveries, queue = _voice_queue(rig)
    fields = {"tts_mode": False}
    message = "later"
    if case == "other_session":
        fields["session_id"] = str(uuid.uuid4())
    elif case == "new":
        message = "/new"
    elif case == "send_anyway":
        fields["send_past_freeze"] = True
    _, decision = _voice_send(rig, queue, message=message, **fields)
    if case != "other_session":
        assert deliveries.payload(decision.delivery_id)["prefer_steer"] is False
    claimed = deliveries.claim_next(rig.bot, claim_owner="w", steer_capable=True)
    assert claimed is None or claimed.status != "STEERING"


@pytest.mark.integration
def test_stored_images_queue_as_a_steer_the_claim_gates_on_image_caps(rig):
    """TASK-3718: a queued send with stored images may join a run that takes images."""
    _, deliveries, queue = _voice_queue(rig)
    request = ChatCompletionRequest(
        bot_id=rig.bot, user=rig.user, stream=True, tts_mode=False,
        messages=[ChatMessage(role="user", content="look", attachment_ids=["ma_test"])],
        user_message_id=str(uuid.uuid4()),
    )
    decision = queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt="look")
    payload = deliveries.payload(decision.delivery_id)
    assert payload["prefer_steer"] is True and payload["user_text_steer"] is True
    claimed = deliveries.claim_next(rig.bot, claim_owner="w", steer_capable=frozenset({"next"}))
    assert claimed is None or claimed.status != "STEERING"  # this run can't take images


@pytest.mark.integration
@pytest.mark.parametrize("caps,count,joins", [("images,next", 1, True), ("next", 1, False), ("images,next", 9, False)])
def test_words_with_images_join_only_a_run_that_can_take_them(rig, caps, count, joins):
    """TASK-5031: otherwise they get a turn of their own, images included."""
    _, deliveries, queue = _voice_queue(rig)
    ids = [f"ma_{n}" for n in range(count)]
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_steer_caps=:caps WHERE id=:id"),
                     {"caps": caps, "id": rig.turn_id})
    request = ChatCompletionRequest(
        bot_id=rig.bot, user=rig.user, stream=True, voice_input=True, session_id=rig.session_id,
        messages=[ChatMessage(role="user", content="look", attachment_ids=ids)],
        user_message_id=str(uuid.uuid4()),
    )
    decision = queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt="look")
    assert decision.receipt()["steer_capable"] is joins
    claimed = deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True)
    if joins:
        assert claimed.status == "STEERING" and claimed.target_turn_id == rig.turn_id
        return
    assert claimed is None
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok',ended_at=now() WHERE bot_id=:bot"), {"bot": rig.bot})
    own = deliveries.claim_next(rig.bot, claim_owner="voice-fallback", steer_capable=True)
    assert own.id == decision.delivery_id and own.status == "DISPATCHING"
    assert deliveries.payload(own.id)["messages"][-1]["attachment_ids"] == ids


@pytest.mark.integration
def test_voice_images_are_rechecked_at_claim_when_the_run_was_still_starting(rig):
    _, deliveries, queue = _voice_queue(rig)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_request_id=NULL WHERE id=:id"), {"id": rig.turn_id})
    request = ChatCompletionRequest(
        bot_id=rig.bot, user=rig.user, stream=True, voice_input=True, session_id=rig.session_id,
        messages=[ChatMessage(role="user", content="look", attachment_ids=["ma_1"])],
        user_message_id=str(uuid.uuid4()),
    )
    queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt="look")
    with rig.engine.begin() as conn:  # it turns out to take text only
        conn.execute(sa_text("UPDATE turn_logs SET agent_request_id='req-active' WHERE id=:id"), {"id": rig.turn_id})
    assert deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True) is None


@pytest.mark.integration
def test_voice_selected_session_is_rechecked_at_claim_not_just_receipt(rig):
    _, deliveries, queue = _voice_queue(rig)
    _, decision = _voice_send(rig, queue, voice_input=True, session_id=rig.session_id)
    assert decision.receipt()["steer_capable"] is True
    moved = str(uuid.uuid4())
    with rig.engine.begin() as conn:
        conn.execute(sa_text("INSERT INTO sessions (id,bot_id,user_id,status) VALUES (:id,:bot,:user,'archived')"),
                     {"id": moved, "bot": rig.bot, "user": rig.user})
        conn.execute(sa_text("UPDATE messages SET session_id=:session WHERE bot_id=:bot AND id=:id"),
                     {"session": moved, "bot": rig.bot, "id": rig.message_id})
    assert deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True) is None
    assert deliveries.get(decision.delivery_id).status == "QUEUED"


@pytest.mark.integration
@pytest.mark.parametrize("voice", [True, False])
def test_a_merged_reply_comes_only_from_the_persisted_injections_exact_target(rig, voice):
    """TASK-4014: typed messages and API callers get it too, not just calls."""
    from llm_bawt.service.delivery_reply import resolve_delivery_reply

    turns, deliveries, queue = _voice_queue(rig)
    request, decision = _voice_send(rig, queue, voice_input=voice, session_id=rig.session_id)
    claimed = deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True)
    assert claimed.target_turn_id == rig.turn_id
    assert deliveries.mark_transport_accepted(claimed.id, claimed.claim_token)
    deliveries.mark_delivered(claimed.id, claimed.claim_token, response_model=None, response_chars=0)

    def reply():
        return resolve_delivery_reply(deliveries, turns, decision.delivery_id, bot_id=rig.bot,
                                      user_id=rig.user, user_message_id=request.user_message_id)

    # DELIVERED without the persisted injected message is never an answer.
    assert reply()["status"] == "UNRESOLVED"
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""INSERT INTO messages (bot_id,id,role,content,timestamp,session_id,
            author_entity_type,author_entity_id,interrupt_source_message_id)
            VALUES (:bot,:message,'user','spoken request',2,:session,'user',:user,:trigger)"""),
                     {"bot": rig.bot, "message": request.user_message_id, "session": rig.session_id,
                      "user": rig.user, "trigger": rig.message_id})
    assert reply()["status"] == "IN_FLIGHT"  # Do not mistake steer acceptance for a completed reply.
    binding = resolve_delivery_reply(
        deliveries, turns, decision.delivery_id, bot_id=rig.bot, user_id=rig.user,
        user_message_id=request.user_message_id, include_voice_binding=True,
    )["voice_binding"]
    assert binding == {"turn_id": rig.turn_id, "session_id": rig.session_id,
                       "run_request_id": "req-active",
                       "steer_rpc_id": f"steer_{decision.delivery_id.replace('-', '_')}"}
    # TASK-2596: a mixed-case sign-in id binds to the same normalized injection.
    assert resolve_delivery_reply(
        deliveries, turns, decision.delivery_id, bot_id=rig.bot, user_id=rig.user.upper(),
        user_message_id=request.user_message_id, include_voice_binding=True,
    )["voice_binding"] == binding
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET ended_at=now(),status='ok',response_text='exact answer' WHERE id=:id"),
                     {"id": rig.turn_id})
    assert reply() == {"delivery_id": decision.delivery_id, "status": "DELIVERED", "turn_id": rig.turn_id,
                       "user_message_id": request.user_message_id, "response_text": "exact answer",
                       "merged_into_message_id": rig.message_id}
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE messages SET interrupt_source_message_id='unrelated' WHERE bot_id=:bot AND id=:message"),
                     {"bot": rig.bot, "message": request.user_message_id})
    assert reply()["status"] == "UNRESOLVED"  # A mismatched anchor is not permission to replay.
    assert turns.get_turn(decision.turn_id) is None


@pytest.mark.integration
@pytest.mark.parametrize("case", ["unsupported", "unready", "ambiguous", "reserved", "session_mismatch", "foreign_user", "idle"])
def test_voice_receipt_and_claim_fail_closed_for_unsafe_targets(rig, case):
    turns, deliveries, queue = _voice_queue(rig)
    selected = rig.session_id
    with rig.engine.begin() as conn:
        if case == "unsupported":
            conn.execute(sa_text("UPDATE turn_logs SET agent_steer_caps='' WHERE id=:id"), {"id": rig.turn_id})
        elif case == "unready":
            conn.execute(sa_text("UPDATE turn_logs SET agent_request_id=NULL WHERE id=:id"), {"id": rig.turn_id})
        elif case == "reserved":
            conn.execute(sa_text("UPDATE turn_logs SET status='reserved' WHERE id=:id"), {"id": rig.turn_id})
        elif case == "foreign_user":
            conn.execute(sa_text("UPDATE turn_logs SET user_id='other-user' WHERE id=:id"), {"id": rig.turn_id})
        elif case == "idle":
            conn.execute(sa_text("UPDATE turn_logs SET status='ok',ended_at=now() WHERE id=:id"), {"id": rig.turn_id})
        elif case == "session_mismatch":
            selected = str(uuid.uuid4())
            conn.execute(sa_text("INSERT INTO sessions (id,bot_id,user_id,status) VALUES (:id,:bot,:user,'archived')"),
                         {"id": selected, "bot": rig.bot, "user": rig.user})
    if case == "ambiguous":
        _open(turns, rig.bot)
    _, decision = _voice_send(rig, queue, voice_input=True, session_id=selected)
    # TASK-4807: a run still starting may take them; until it is ready the claim waits.
    assert decision.receipt()["steer_capable"] is (case == "unready")
    assert decision.receipt()["busy"] is (case != "idle")
    claimed = deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True)
    if case == "idle":
        assert claimed.id == decision.delivery_id and claimed.status == "DISPATCHING"
    else:
        assert claimed is None and deliveries.get(decision.delivery_id).attempt_count == 0
        with rig.engine.begin() as conn:
            conn.execute(sa_text("UPDATE turn_logs SET status='ok',ended_at=now() WHERE bot_id=:bot"), {"bot": rig.bot})
        fallback = deliveries.claim_next(rig.bot, claim_owner="voice-fallback", steer_capable=True)
        assert fallback.id == decision.delivery_id and fallback.status == "DISPATCHING"
        assert turns.get_turn(decision.turn_id).status == "reserved"


@pytest.mark.integration
def test_voice_receipt_without_steer_stays_its_own_turn_when_target_readies(rig):
    # TASK-3212: the call waits for this delivery's own reply, so a target
    # that becomes steer-ready before the claim must not convert it to a steer.
    turns, deliveries, queue = _voice_queue(rig)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_steer_caps='' WHERE id=:id"), {"id": rig.turn_id})
    _, decision = _voice_send(rig, queue, voice_input=True, session_id=rig.session_id)
    assert decision.receipt()["busy"] is True and decision.receipt()["steer_capable"] is False
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_steer_caps='next' WHERE id=:id"), {"id": rig.turn_id})
    assert deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True) is None
    assert deliveries.get(decision.delivery_id).delivery_mode != "steer"
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET status='ok',ended_at=now() WHERE bot_id=:bot"), {"bot": rig.bot})
    claimed = deliveries.claim_next(rig.bot, claim_owner="voice-fallback", steer_capable=True)
    assert claimed.id == decision.delivery_id and claimed.delivery_mode == "turn"


@pytest.mark.integration
def test_words_said_as_a_run_starts_join_it_once_it_is_ready(rig):
    """TASK-4807"""
    _, deliveries, queue = _voice_queue(rig)
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_request_id=NULL WHERE id=:id"), {"id": rig.turn_id})
    _, decision = _voice_send(rig, queue, voice_input=True, session_id=rig.session_id)
    assert deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True) is None
    with rig.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_request_id='req-active' WHERE id=:id"), {"id": rig.turn_id})
    claimed = deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True)
    assert claimed.id == decision.delivery_id and claimed.target_turn_id == rig.turn_id


@pytest.mark.integration
@pytest.mark.parametrize("mode,gate", [("hold", "quiesce"), ("deny", "freeze")])
def test_voice_system_hold_receipt_does_not_promise_steering(rig, mode, gate):
    from llm_bawt.delivery.turn_admission import activate_hold
    from llm_bawt.delivery.turn_gates import GateScope, GateSpec

    _, deliveries, queue = _voice_queue(rig)
    owner = f"test-voice-{uuid.uuid4().hex}"
    try:
        with rig.engine.begin() as conn:
            activate_hold(conn, GateSpec(owner_kind="operator", owner_id=owner, mode=mode,
                                        scope=GateScope.for_bots(rig.bot), ttl_seconds=60, reason="test"))
        # TASK-3295: the user's own message queues under a freeze too.
        _, decision = _voice_send(rig, queue, voice_input=True)
        assert decision.receipt()["busy"] is True and decision.receipt()["steer_capable"] is False
        assert decision.receipt()["wait_reason"] == {"kind": "system_hold", "gate": gate}
        assert deliveries.claim_next(rig.bot, claim_owner="voice-worker", steer_capable=True) is None
    finally:
        with rig.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM gate_members WHERE gate_id IN (SELECT id FROM system_gates WHERE owner_id=:o)"), {"o": owner})
            conn.execute(sa_text("DELETE FROM system_gates WHERE owner_id=:o"), {"o": owner})


@pytest.mark.integration
def test_spoken_new_remains_ordered_reset_and_preserves_internal_sender(rig):
    from llm_bawt.message_authorship import AuthorReference

    _, deliveries, queue = _voice_queue(rig)
    request = ChatCompletionRequest(voice_input=True, bot_id=rig.bot, user=rig.user,
                                    messages=[ChatMessage(role="user", content="/new")])
    request._internal_inter_bot_sender_id = "original-sender"
    decision = queue.decide(request=request, bot_id=rig.bot, user_id=rig.user, user_prompt="/new")
    assert deliveries.payload(decision.delivery_id)["prefer_steer"] is False
    assert deliveries.get(decision.delivery_id).author == AuthorReference.bot("original-sender")
    assert decision.receipt()["steer_capable"] is False


@pytest.mark.integration
def test_explicit_other_session_waits_durably_then_executes_its_own_binding(rig):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
    from llm_bawt.service.ordinary_turn_queue import OrdinaryTurnQueue
    from llm_bawt.service.session_lifecycle.admission import accept_session_binding
    from llm_bawt.delivery.steer_session import owned_turn_sessions
    from llm_bawt.service.turn_logs import TurnLogStore

    turns = TurnLogStore(rig.config)
    deliveries = InterBotDeliveryStore(rig.config)
    selected = str(uuid.uuid4())
    with rig.engine.begin() as conn:
        conn.execute(sa_text("""UPDATE turn_logs SET ended_at=NULL,status='streaming',
            agent_session_key=:key,agent_request_id='req-original' WHERE id=:id"""),
                     {"id": rig.turn_id, "key": f"{rig.bot}:{rig.user}"})
        conn.execute(sa_text("""INSERT INTO sessions (id,bot_id,user_id,status)
            VALUES (:session,:bot,:user,'archived')"""),
                     {"session": selected, "bot": rig.bot, "user": rig.user})
        conn.execute(sa_text("""INSERT INTO messages (bot_id,id,role,content,timestamp,session_id)
            VALUES (:bot,:id,'assistant','earlier selected conversation',1,:session)"""),
                     {"bot": rig.bot, "id": str(uuid.uuid4()), "session": selected})
    request = ChatCompletionRequest(
        bot_id=rig.bot, user=rig.user, session_id=selected, stream=True,
        messages=[ChatMessage(role="user", content="continue selected conversation")],
        user_message_id=str(uuid.uuid4()), assistant_message_id=str(uuid.uuid4()),
    )
    decision = OrdinaryTurnQueue(turns, deliveries).decide(
        request=request, bot_id=rig.bot, user_id=rig.user, user_prompt="continue selected conversation",
    )
    assert decision.state == "queued" and turns.get_turn(decision.turn_id) is None
    assert owned_turn_sessions(rig.engine, [turns.get_turn(rig.turn_id)]) == {rig.turn_id: rig.session_id}
    # Enqueue/navigation is not accepted execution and cannot move the pointer
    # or create a RETURN receipt. A fresh store must keep exactly the same intent.
    restarted = InterBotDeliveryStore(rig.config)
    payload = restarted.payload(decision.delivery_id)
    assert payload["session_id"] == selected and payload["prefer_steer"] is True
    assert payload["user_message_id"] == request.user_message_id
    assert restarted.get(decision.delivery_id).metadata["ordinary_chat"]["session_id"] == selected
    assert restarted.claim_next(rig.bot, claim_owner="waiting", steer_capable=True) is None
    waiting = restarted.get(decision.delivery_id)
    assert waiting.status == "QUEUED" and waiting.attempt_count == 0
    assert turns.get_turn(decision.turn_id) is None
    with rig.engine.begin() as conn:
        assert conn.execute(sa_text("SELECT last_session_id FROM bot_profiles WHERE slug=:bot"),
                            {"bot": rig.bot}).scalar_one() == rig.session_id
        assert conn.execute(sa_text("SELECT count(*) FROM session_resumption_receipts WHERE bot_id=:bot"),
                            {"bot": rig.bot}).scalar_one() == 0
        conn.execute(sa_text("UPDATE turn_logs SET status='ok',ended_at=now(),response_text='original answer' WHERE id=:id"),
                     {"id": rig.turn_id})
    claimed = restarted.claim_next(rig.bot, claim_owner="after-original", steer_capable=True)
    assert claimed.id == decision.delivery_id and claimed.status == "DISPATCHING"
    assert turns.get_turn(claimed.turn_id).status == "reserved"
    accepted = []

    async def execute(queued_request):
        # Keep the real dispatcher deserialization, claim and accepted-binding
        # transaction; replace only provider execution with deterministic output.
        assert queued_request.session_id == selected
        assert queued_request.user_message_id == request.user_message_id
        with rig.engine.begin() as conn:
            conn.execute(sa_text("UPDATE turn_logs SET status='streaming',trigger_message_id=:message WHERE id=:id"),
                         {"id": claimed.turn_id, "message": queued_request.user_message_id})
        accepted.append(accept_session_binding(
            rig.engine, turn_id=claimed.turn_id, bot_id=rig.bot, user_id=rig.user,
            session_id=queued_request.session_id, record_resumption=True,
        ))
        with rig.engine.begin() as conn:
            conn.execute(sa_text("""INSERT INTO messages (bot_id,id,role,content,timestamp,session_id)
                VALUES (:bot,:id,'user','continue selected conversation',2,:session)"""),
                         {"bot": rig.bot, "id": queued_request.user_message_id, "session": queued_request.session_id})
            conn.execute(sa_text("UPDATE turn_logs SET status='ok',ended_at=now(),response_text='selected answer' WHERE id=:id"),
                         {"id": claimed.turn_id})
        return finished_turn()

    dispatcher = InterBotDeliveryDispatcher.__new__(InterBotDeliveryDispatcher)
    dispatcher.store = restarted
    dispatcher.service = SimpleNamespace(_turn_log_store=turns, start_turn=execute)
    dispatcher._heartbeat = AsyncMock()
    dispatcher._await_turn_finalized = AsyncMock()
    dispatcher._finish_delivered = AsyncMock()
    asyncio.run(dispatcher._dispatch(claimed))
    assert restarted.get(claimed.id).status == "DELIVERED"
    assert accepted[0]["session_id"] == selected and accepted[0]["previous_session_id"] == rig.session_id
    assert owned_turn_sessions(rig.engine, [turns.get_turn(rig.turn_id), turns.get_turn(claimed.turn_id)]) == {
        rig.turn_id: rig.session_id, claimed.turn_id: selected,
    }
    assert turns.get_turn(rig.turn_id).response_text == "original answer"
    assert receipts.for_messages(rig.engine, bot_id=rig.bot, user_id=rig.user,
                                 messages=[{"id": request.user_message_id, "role": "user"}]) == {
        request.user_message_id: accepted[0],
    }
    with rig.engine.connect() as conn:
        statuses = dict(conn.execute(sa_text("SELECT id,status FROM sessions WHERE bot_id=:bot"),
                                     {"bot": rig.bot}).all())
    assert statuses == {rig.session_id: "active", selected: "archived"}


@pytest.mark.integration
def test_idle_http_ack_survives_dispatcher_crash_before_bridge_send(pg_turns):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.ordinary_turn_queue import OrdinaryTurnQueue

    turns, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    request = ChatCompletionRequest(
        bot_id=bot, user="operator", model="test-model", stream=True,
        messages=[ChatMessage(role="user", content="recover my exact reply")],
        user_message_id=str(uuid.uuid4()), assistant_message_id=str(uuid.uuid4()),
    )
    message_id = request.user_message_id
    try:
        decision = OrdinaryTurnQueue(turns, deliveries).decide(
            request=request, bot_id=bot, user_id="operator", user_prompt="recover my exact reply",
        )
        assert decision.receipt()["object"] == "chat.completion.queued"
        assert turns.get_turn(decision.turn_id) is None
        first = deliveries.claim_next(bot, claim_owner="dead-worker", steer_capable=True)
        assert first and first.id == decision.delivery_id
        assert deliveries.mark_transport_accepted(first.id, first.claim_token)
        original = deliveries.payload(first.id)
        with turns.engine.begin() as conn:
            conn.execute(sa_text("""
                UPDATE inter_bot_deliveries SET lease_expires_at=now() - interval '1 second'
                WHERE id=:id
            """), {"id": first.id})
        recovered = deliveries.recover_expired()
        assert [row.id for row in recovered if row.id == first.id] == [first.id]
        assert deliveries.get(first.id).status == "QUEUED"
        second = deliveries.claim_next(bot, claim_owner="recovery-worker", steer_capable=True)
        assert second and second.id == first.id and second.turn_id == first.turn_id
        assert second.claim_token != first.claim_token
        assert deliveries.payload(second.id) == original
        identity = original["inter_bot_bridge_request_id"]
        assert identity.startswith("req_delivery_")
        assert not deliveries.validate_claim(
            delivery_id=first.id, claim_token=first.claim_token,
            target_bot_id=bot, turn_id=first.turn_id,
            user_message_id=message_id, bridge_request_id=identity,
        )
        assert deliveries.validate_claim(
            delivery_id=second.id, claim_token=second.claim_token,
            target_bot_id=bot, turn_id=second.turn_id,
            user_message_id=message_id, bridge_request_id=identity,
        )
        with turns.engine.connect() as conn:
            assert conn.execute(sa_text(
                "SELECT count(*) FROM inter_bot_deliveries WHERE target_bot_id=:bot"
            ), {"bot": bot}).scalar_one() == 1
    finally:
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE target_bot_id=:bot"),
                         {"bot": bot})


@pytest.mark.integration
def test_terminal_takeover_blocks_bridge_binding_under_row_lock(pg_turns):
    from llm_bawt.service.turn_execution import TurnExecution, TurnExecutionCancelled
    from llm_bawt.service.turn_terminal_follower import TerminalFollower
    from llm_bawt.service.turn_terminal_protocol import TurnTerminalProtocol

    turns, bot = pg_turns
    turn_id = _open(turns, bot)
    owner = TurnExecution(turn_id, threading.Event(), is_agent=True, store=turns)
    TerminalFollower(TurnTerminalProtocol(turns), start_run(turns.engine, turn_id), owner)
    errors = []

    def bind():
        try:
            owner.bind_bridge(backend="claude-code", session_key=f"{bot}:operator", request_id="req-A")
        except Exception as exc:
            errors.append(exc)

    worker = threading.Thread(target=bind)
    with turns.engine.begin() as holder:
        holder.execute(sa_text("SELECT id FROM turn_logs WHERE id=:id FOR UPDATE"), {"id": turn_id})
        worker.start()
        _assert_waiting_on_holder(turns.engine, holder, worker)
        holder.execute(sa_text("""
            UPDATE turn_logs SET status='error', ended_at=now() WHERE id=:id
        """), {"id": turn_id})
    worker.join(timeout=5)
    assert not worker.is_alive()
    assert len(errors) == 1 and isinstance(errors[0], TurnExecutionCancelled)
    assert turns.get_turn(turn_id).agent_request_id is None


@pytest.mark.integration
@pytest.mark.parametrize("stream", [True, False], ids=["stream", "nonstream"])
@pytest.mark.parametrize("busy", [False, True], ids=["idle", "busy"])
def test_ordinary_agent_new_enqueues_without_http_execution(pg_turns, monkeypatch, stream, busy):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.ordinary_turn_queue import OrdinaryTurnQueue
    from tests.support.turn_service import _service

    turns, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    running = _open(turns, bot) if busy else None
    service = _service(Mock(side_effect=AssertionError("queued request reached inference")))
    service._turn_log_store = turns
    service._ordinary_turn_queue = OrdinaryTurnQueue(turns, deliveries)
    service.dispatcher = SimpleNamespace(
        store=deliveries, announce_admitted=Mock(), wake=Mock(),
    )
    message_id, assistant_id = str(uuid.uuid4()), str(uuid.uuid4())
    request = ChatCompletionRequest(
        bot_id=bot, user="operator", model="test-model", stream=stream,
        messages=[ChatMessage(
            role="user", content="/new" if stream else [{"type": "text", "text": "/new"}],
        )],
        user_message_id=message_id, assistant_message_id=assistant_id,
    )
    if stream:
        monkeypatch.setattr(
            "llm_bawt.service.chat_streaming.prepare_stream_request_attachments",
            AsyncMock(return_value=("/new", [], [], None)),
        )
    try:
        if stream:
            async def consume():
                return [chunk async for chunk in service.chat_completion_stream(request)]
            chunks = asyncio.run(consume())
            payloads = [json.loads(chunk[6:]) for chunk in chunks if chunk.startswith("data: {")]
            assert chunks[-1] == "data: [DONE]\n\n"
            receipt = payloads[0]
        else:
            receipt = asyncio.run(service.chat_completion(request))
        assert receipt["object"] == "chat.completion.queued"
        assert receipt["user_message_id"] == message_id
        assert receipt["assistant_message_id"] == assistant_id
        assert deliveries.get(receipt["delivery_id"]).status == "QUEUED"
        active = turns.active_turn_for_bot(bot)
        assert (active.id if active else None) == running
        assert turns.get_turn(receipt["turn_id"]) is None
        service._persist_turn_log.assert_not_called()
        service._maybe_summarize_on_new.assert_not_called()
        service._maybe_rotate_agent_session.assert_not_called()
        service.dispatcher.announce_admitted.assert_called_once()
        assert service.dispatcher.announce_admitted.call_args.args[0].id == receipt["delivery_id"]
        service.dispatcher.wake.assert_not_called()
    finally:
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE target_bot_id=:bot"),
                         {"bot": bot})


@pytest.mark.integration
def test_ordinary_start_can_commit_or_rollback_with_its_admission_connection(pg_turns):
    from llm_bawt.utils.bot_lock import lock_target

    store, bot = pg_turns
    turn_id = f"turn-{uuid.uuid4().hex}"
    with pytest.raises(RuntimeError, match="roll back start"):
        with store.engine.begin() as conn:
            lock_target(conn, bot)
            _save(store, bot, turn_id=turn_id, connection=conn)
            assert conn.execute(sa_text(
                "SELECT status FROM turn_logs WHERE id=:id"
            ), {"id": turn_id}).scalar_one() == "streaming"
            raise RuntimeError("roll back start")
    assert store.get_turn(turn_id) is None
    with store.engine.begin() as conn:
        lock_target(conn, bot)
        _save(store, bot, turn_id=turn_id, connection=conn)
    assert store.get_turn(turn_id).status == "streaming"


@pytest.mark.integration
def test_ordinary_start_first_makes_continuation_reservation_lose(pg_turns):
    store, bot = pg_turns
    running = _open(store, bot)
    with pytest.raises(TargetBusy, match=running):
        _reserve(store, bot, f"turn-approval-{uuid.uuid4().hex}")


@pytest.mark.integration
def test_continuation_reservation_first_makes_ordinary_start_lose(pg_turns):
    store, bot = pg_turns
    reserved = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(store, bot, reserved)
    with pytest.raises(TargetBusy, match="reserved"):
        _save(store, bot)
    # The reservation's own IDLE_ONLY save upserts it into the running turn.
    _save(store, bot, turn_id=reserved, admission="idle_only", claim=_owner_claim())
    turn = store.get_turn(reserved)
    assert turn.status == "streaming" and turn.ended_at is None
    with store.engine.connect() as conn:
        assert conn.execute(sa_text(
            "SELECT count(*) FROM turn_logs WHERE bot_id=:bot"), {"bot": bot}).scalar_one() == 1


@pytest.mark.integration
def test_release_drops_only_an_unstarted_reservation(pg_turns):
    store, bot = pg_turns
    reserved = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(store, bot, reserved)
    assert store.release_reservation(reserved, owner="owner-a")
    _reserve(store, bot, reserved)
    _save(store, bot, turn_id=reserved, admission="idle_only", claim=_owner_claim())
    # running rows are never dropped
    assert not store.release_reservation(reserved, owner="owner-a")
    assert store.get_turn(reserved).status == "streaming"


@pytest.mark.integration
def test_idle_only_save_loses_to_any_open_turn_but_start_does_not(pg_turns):
    store, bot = pg_turns
    _open(store, bot)
    with pytest.raises(TargetBusy):
        _save(store, bot, admission="idle_only")
    # Transitional compatibility (slice 2 replaces this with backend queueing).
    _save(store, bot)


@pytest.mark.integration
def test_any_reservation_fences_start_even_when_not_newest(pg_turns):
    store, bot = pg_turns
    _open(store, bot, status="reserved")
    _open(store, bot, status="streaming")  # newer row is not the reservation
    with pytest.raises(TargetBusy, match="reserved"):
        _save(store, bot)


@pytest.mark.integration
def test_delivery_claim_waits_instead_of_steering_ambiguous_or_reserved_targets(pg_turns):
    from llm_bawt.delivery.store import STEERING, InterBotDeliveryStore

    store, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    try:
        record, _ = deliveries.enqueue(
            sender_bot_id=sender, target_bot_id=bot, message="callback",
            payload={"messages": [{"role": "user", "content": "callback"}],
                     "bot_id": bot, "user": "operator", "stream": True},
        )
        first = _open(store, bot)
        second = _open(store, bot)
        assert deliveries.claim_next(bot, claim_owner="o", steer_capable=True) is None

        with store.engine.begin() as conn:
            conn.execute(sa_text("UPDATE turn_logs SET ended_at=now(), status='ok' WHERE id IN (:a, :b)"),
                         {"a": first, "b": second})
        approval = f"turn-approval-{uuid.uuid4().hex}"
        _reserve(store, bot, approval)
        assert deliveries.claim_next(bot, claim_owner="o", steer_capable=True) is None

        _save(store, bot, turn_id=approval, admission="idle_only", claim=_owner_claim())
        claimed = deliveries.claim_next(bot, claim_owner="o", steer_capable=True)
        assert claimed.status == STEERING and claimed.target_turn_id == approval
        assert claimed.id == record.id
    finally:
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE sender_bot_id=:s"),
                         {"s": sender})


@pytest.mark.integration
def test_delivery_consumption_fence_rejects_reclaimed_claim_on_postgres(pg_turns):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.inter_bot_claims import turn_admission_claim

    turns, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    record, _ = deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=bot, message="callback",
        payload={"messages": [{"role": "user", "content": "callback"}],
                 "bot_id": bot, "user": "operator", "stream": True},
    )
    try:
        first = deliveries.claim_next(bot, claim_owner="worker-1", steer_capable=False)
        assert first and first.id == record.id
        payload = deliveries.payload(record.id)
        request = ChatCompletionRequest.model_validate({
            **payload, "inter_bot_claim_token": first.claim_token,
        })
        service = SimpleNamespace(dispatcher=SimpleNamespace(store=deliveries))
        old_claim = turn_admission_claim(service, request)
        assert deliveries.requeue(record.id, first.claim_token, "reclaim", delay_seconds=0)
        successor = deliveries.claim_next(bot, claim_owner="worker-2", steer_capable=False)
        assert successor and successor.claim_token != first.claim_token

        with pytest.raises(AdmissionFenceLost):
            _save(turns, bot, turn_id=record.turn_id, admission="idle_only", claim=old_claim)
        with pytest.raises(AdmissionFenceLost):
            _save(turns, bot, turn_id=record.turn_id, admission="idle_only")
        assert turns.get_turn(record.turn_id).status == "reserved"

        request.inter_bot_claim_token = successor.claim_token
        _save(turns, bot, turn_id=record.turn_id, admission="idle_only",
              claim=turn_admission_claim(service, request))
        assert turns.get_turn(record.turn_id).status == "streaming"
    finally:
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE sender_bot_id=:sender"),
                         {"sender": sender})


@pytest.mark.integration
def test_delivery_enqueue_can_share_the_admission_transaction(pg_turns):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.utils.bot_lock import lock_target

    turns, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    assistant_id = str(uuid.uuid4())
    delivery_id = None
    try:
        with pytest.raises(RuntimeError, match="roll back admission"):
            with turns.engine.begin() as conn:
                lock_target(conn, bot)
                record, duplicate = deliveries.enqueue(
                    sender_bot_id=sender, target_bot_id=bot, message="wait",
                    payload={"messages": [{"role": "user", "content": "wait"}],
                             "bot_id": bot, "user": "operator", "stream": True},
                    assistant_message_id=assistant_id, connection=conn,
                )
                assert not duplicate
                delivery_id = record.id
                assert conn.execute(sa_text(
                    "SELECT status, payload_json->>'assistant_message_id' "
                    "FROM inter_bot_deliveries WHERE id=:id"
                ), {"id": delivery_id}).one() == ("QUEUED", assistant_id)
                raise RuntimeError("roll back admission")
        assert deliveries.get(delivery_id) is None
    finally:
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE sender_bot_id=:sender"),
                         {"sender": sender})


@pytest.mark.integration
def test_delivery_claim_fence_locks_out_concurrent_requeue(pg_turns):
    from llm_bawt.delivery.store import InterBotDeliveryStore
    from llm_bawt.service.inter_bot_claims import turn_admission_claim
    from llm_bawt.utils.bot_lock import lock_target

    turns, bot = pg_turns
    deliveries = InterBotDeliveryStore(pg_turns[0].config)
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    record, _ = deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=bot, message="callback",
        payload={"messages": [{"role": "user", "content": "callback"}],
                 "bot_id": bot, "user": "operator", "stream": True},
    )
    worker = None
    try:
        claimed = deliveries.claim_next(bot, claim_owner="worker", steer_capable=False)
        request = ChatCompletionRequest.model_validate({
            **deliveries.payload(record.id), "inter_bot_claim_token": claimed.claim_token,
        })
        service = SimpleNamespace(dispatcher=SimpleNamespace(store=deliveries))
        claim = turn_admission_claim(service, request)
        outcomes = []
        with turns.engine.begin() as conn:
            lock_target(conn, bot)
            assert claim.fence(conn)
            worker = threading.Thread(target=lambda: outcomes.append(deliveries.requeue(
                record.id, claimed.claim_token, "reclaim", delay_seconds=0,
            )))
            worker.start()
            _assert_waiting_on_holder(turns.engine, conn, worker)
        worker.join(5)
        assert not worker.is_alive() and outcomes and outcomes[0].status == "QUEUED"
    finally:
        if worker and worker.is_alive():
            worker.join(5)
            assert not worker.is_alive()
        with deliveries.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE sender_bot_id=:sender"),
                         {"sender": sender})


@pytest.mark.integration
def test_release_is_fenced_by_reservation_owner(pg_turns):
    store, bot = pg_turns
    reserved = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(store, bot, reserved, owner="owner-a")
    # A reclaimer re-arms the same deterministic id under its own token.
    _reserve(store, bot, reserved, owner="owner-b")
    assert not store.release_reservation(reserved, owner="owner-a")
    assert store.get_turn(reserved).status == "reserved"
    assert store.release_reservation(reserved, owner="owner-b")


@pytest.mark.integration
@pytest.mark.parametrize("finished", [False, True])
def test_reserve_never_rearms_a_started_or_finished_same_id_turn(pg_turns, finished):
    store, bot = pg_turns
    turn_id = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(store, bot, turn_id)
    _save(store, bot, turn_id=turn_id, admission="idle_only", claim=_owner_claim())
    if finished:
        with store.engine.begin() as conn:
            conn.execute(sa_text(
                "UPDATE turn_logs SET status='ok', ended_at=now() WHERE id=:id"), {"id": turn_id})
    with pytest.raises(TargetBusy, match="already started"):
        _reserve(store, bot, turn_id, owner="owner-b")
    turn = store.get_turn(turn_id)
    assert turn.status == ("ok" if finished else "streaming")
    assert (turn.ended_at is not None) is finished


@pytest.fixture
def pg_approvals(pg_turns):
    from tests.approval_tables import approval_store

    store, bot = pg_turns
    approvals = approval_store(store.engine)
    request_id = f"req-admission-{uuid.uuid4().hex}"
    yield store, bot, approvals, request_id
    with store.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM tool_approval_requests WHERE id=:id"), {"id": request_id})


@pytest.mark.integration
def test_superseded_claim_can_neither_reserve_nor_release(pg_approvals):
    from llm_bawt.delivery.turn_admission import AdmissionFenceLost

    store, bot, approvals, request_id = pg_approvals
    old = _mcp_claim(approvals, request_id=request_id)
    old_fence = approvals.mcp.continuation_claim_fence(old.id, old.continuation_claim_token)
    turn_id = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(store, bot, turn_id, owner=old.continuation_claim_token, fence=old_fence)

    new = approvals.mcp.claim_continuation(old.id, lease_seconds=0)
    assert new.continuation_claim_token != old.continuation_claim_token
    with pytest.raises(AdmissionFenceLost):
        _reserve(store, bot, turn_id, owner=old.continuation_claim_token, fence=old_fence)
    assert not store.release_reservation(
        turn_id, owner=old.continuation_claim_token, fence=old_fence)
    assert store.get_turn(turn_id).status == "reserved"
    assert not approvals.requests.claim_client_grant(
        old.id, continuation_claim_token=old.continuation_claim_token)

    new_fence = approvals.mcp.continuation_claim_fence(new.id, new.continuation_claim_token)
    _reserve(store, bot, turn_id, owner=new.continuation_claim_token, fence=new_fence)
    assert store.release_reservation(
        turn_id, owner=new.continuation_claim_token, fence=new_fence)


@pytest.mark.integration
def test_superseded_stream_cannot_consume_successor_reservation(pg_approvals):
    """save_turn fences reserved->executing with the trusted claim (TASK-1082)."""
    store, bot, approvals, request_id = pg_approvals
    old = _mcp_claim(approvals, request_id=request_id)
    old_claim = _owner_claim(old.continuation_claim_token, approvals.mcp.continuation_claim_fence(
        old.id, old.continuation_claim_token))
    turn_id = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(store, bot, turn_id, owner=old_claim.owner, fence=old_claim.fence)

    new = approvals.mcp.claim_continuation(old.id, lease_seconds=0)
    new_claim = _owner_claim(new.continuation_claim_token, approvals.mcp.continuation_claim_fence(
        new.id, new.continuation_claim_token))
    # Old worker's own reservation, and then the successor's re-armed one.
    with pytest.raises(AdmissionFenceLost):
        _save(store, bot, turn_id=turn_id, admission="idle_only", claim=old_claim)
    assert store.release_reservation(turn_id, owner=old_claim.owner) is True
    _reserve(store, bot, turn_id, owner=new_claim.owner, fence=new_claim.fence)
    with pytest.raises(AdmissionFenceLost):
        _save(store, bot, turn_id=turn_id, admission="idle_only", claim=old_claim)
    with pytest.raises(AdmissionFenceLost):  # nor ordinary ingress without a claim
        _save(store, bot, turn_id=turn_id)
    turn = store.get_turn(turn_id)
    assert turn.status == "reserved"
    assert json.loads(turn.request_json)["reservation_owner"] == new_claim.owner

    _save(store, bot, turn_id=turn_id, admission="idle_only", claim=new_claim)
    assert store.get_turn(turn_id).status == "streaming"


@pytest.mark.integration
def test_claim_fence_serializes_a_concurrent_reclaim(pg_approvals):
    """FOR UPDATE: a reclaim cannot interleave between fence check and commit."""
    store, bot, approvals, request_id = pg_approvals
    row = _mcp_claim(approvals, request_id=request_id)
    fence = approvals.mcp.continuation_claim_fence(row.id, row.continuation_claim_token)
    reclaimed = []
    with store.engine.begin() as conn:
        assert fence(conn)
        worker = threading.Thread(
            target=lambda: reclaimed.append(approvals.mcp.claim_continuation(row.id, lease_seconds=0)))
        worker.start()
        _assert_waiting_on_holder(store.engine, conn, worker)
    worker.join(5)
    assert not worker.is_alive() and reclaimed
    assert reclaimed[0].continuation_claim_token != row.continuation_claim_token


def _claimed_delivery(store, bot, sender, *, metadata=None):
    from llm_bawt.delivery.store import InterBotDeliveryStore

    deliveries = InterBotDeliveryStore(store.config)
    record, _ = deliveries.enqueue(
        sender_bot_id=sender, target_bot_id=bot, message="callback",
        payload={"messages": [{"role": "user", "content": "callback"}],
                 "bot_id": bot, "user": "operator", "stream": True},
        metadata=metadata,
    )
    claimed = deliveries.claim_next(bot, claim_owner="worker", steer_capable=False)
    assert claimed and claimed.id == record.id and claimed.delivery_mode == "turn"
    return deliveries, claimed


def _delivery_metadata(deliveries, delivery_id):
    with deliveries.engine.connect() as conn:
        return conn.execute(sa_text(
            "SELECT status, metadata_json FROM inter_bot_deliveries WHERE id=:id"
        ), {"id": delivery_id}).one()


def _drop_sender(deliveries, sender):
    with deliveries.engine.begin() as conn:
        conn.execute(sa_text("DELETE FROM inter_bot_deliveries WHERE sender_bot_id=:s"), {"s": sender})


@pytest.mark.integration
def test_requeue_metadata_merge_lands_with_the_queued_transition(pg_turns):
    """TASK-1251: the merge is shallow, keeps other keys, and rides the requeue UPDATE."""
    store, bot = pg_turns
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    deliveries, claimed = _claimed_delivery(store, bot, sender, metadata={"kept": "yes"})
    try:
        assert deliveries.requeue(claimed.id, claimed.claim_token, "rejected", delay_seconds=0,
                                  metadata_merge={"steer_generation": 1})
        status, metadata = _delivery_metadata(deliveries, claimed.id)
        assert status == "QUEUED"
        assert metadata["steer_generation"] == 1 and metadata["kept"] == "yes"
    finally:
        _drop_sender(deliveries, sender)


@pytest.mark.integration
def test_requeue_without_metadata_merge_leaves_metadata_untouched(pg_turns):
    store, bot = pg_turns
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    deliveries, claimed = _claimed_delivery(store, bot, sender, metadata={"kept": "yes"})
    try:
        _, before = _delivery_metadata(deliveries, claimed.id)
        assert deliveries.requeue(claimed.id, claimed.claim_token, "busy", delay_seconds=0)
        status, after = _delivery_metadata(deliveries, claimed.id)
        assert status == "QUEUED" and after == before
    finally:
        _drop_sender(deliveries, sender)


@pytest.mark.integration
def test_requeue_metadata_merge_is_ignored_when_stop_cancels(pg_turns):
    store, bot = pg_turns
    sender = f"test-admission-sender-{uuid.uuid4().hex}"
    deliveries, claimed = _claimed_delivery(store, bot, sender, metadata={"kept": "yes"})
    try:
        _, before = _delivery_metadata(deliveries, claimed.id)
        with store.engine.begin() as conn:
            conn.execute(sa_text("UPDATE turn_logs SET request_json=:rj WHERE id=:id"), {
                "id": claimed.turn_id,
                "rj": json.dumps({"abort_request": {"source": "chat_stop"}}),
            })
        cancelled = deliveries.requeue(claimed.id, claimed.claim_token, "rejected",
                                       delay_seconds=0, metadata_merge={"steer_generation": 1})
        assert cancelled and cancelled.status == "CANCELLED"
        status, after = _delivery_metadata(deliveries, claimed.id)
        assert status == "CANCELLED" and after == before
    finally:
        _drop_sender(deliveries, sender)


@pytest.mark.integration
def test_tool_start_does_not_wait_on_a_locked_parent_turn(pg_turns):
    """A tool-start FK can coexist with an app writer's non-key row lock."""
    from llm_bawt.service.tool_event_coordinator import ToolEventCoordinator
    from llm_bawt.delivery.turn_admission import fence_consumption

    turns, bot = pg_turns
    turn_id = _open(turns, bot)
    user_id = turns.get_turn(turn_id).user_id
    outcome = []
    done = threading.Event()

    def start():
        try:
            outcome.append(ToolEventCoordinator(turns.engine).start({
                "turn_id": turn_id, "bot_id": bot, "user_id": user_id,
                "call_id": "review-tool", "tool_name": "tasks_reviews_add", "event": "tool_start",
            }))
        except Exception as exc:
            outcome.append(exc)
        finally:
            done.set()

    worker = threading.Thread(target=start)
    try:
        with turns.engine.begin() as holder:
            # Exercise the real admission writer's lock, not a hand-written lock
            # that would still pass if fence_consumption regressed to FOR UPDATE.
            assert fence_consumption(holder, turn_id=turn_id, claim=None) == "streaming"
            worker.start()
            # timing-ok: a hang guard while the holder deliberately keeps its lock
            assert done.wait(10), "tool start waited for the turn-row lock"
            assert outcome and isinstance(outcome[0], dict)
            assert outcome[0]["_tool_persisted"] is True
            assert turns.get_turn(turn_id).ended_at is None
        worker.join(10)
        assert not worker.is_alive()
    finally:
        with turns.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM tool_call_records WHERE turn_id=:id"), {"id": turn_id})


@pytest.mark.integration
def test_reservation_delete_lock_excludes_concurrent_tool_start(pg_turns):
    """A deleting reservation retains its stronger lock until commit."""
    from sqlmodel import Session

    from llm_bawt.sessions.tool_call_store import ToolCallStore
    from llm_bawt.delivery.turn_admission import _LockedReservation, _lock_open_reservation

    turns, bot = pg_turns
    turn_id = f"turn-approval-{uuid.uuid4().hex}"
    _reserve(turns, bot, turn_id)
    outcome = []

    def start():
        try:
            outcome.append(ToolCallStore(turns.engine).save_start(
                turn_id=turn_id, bot_id=bot, user_id="operator", call_id="reserved-tool",
                tool_name="tasks_reviews_add",
            ))
        except Exception as exc:
            outcome.append(exc)

    worker = threading.Thread(target=start)
    try:
        with turns.engine.begin() as holder, Session(bind=holder) as session:
            assert isinstance(_lock_open_reservation(holder, session, turn_id), _LockedReservation)
            worker.start()
            _assert_waiting_on_holder(turns.engine, holder, worker)
        worker.join(10)
        assert not worker.is_alive() and len(outcome) == 1
        assert not isinstance(outcome[0], Exception)
    finally:
        if worker.is_alive():
            worker.join(10)
        with turns.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM tool_call_records WHERE turn_id=:id"), {"id": turn_id})


def _tool_calls(turns, turn_id):
    with turns.engine.connect() as conn:
        return conn.execute(sa_text(
            "SELECT ended_at, result_complete FROM tool_call_records WHERE turn_id=:id"), {"id": turn_id}).all()


@pytest.mark.integration
def test_tool_start_first_is_interrupted_when_parent_commits_after_start(pg_turns, monkeypatch):
    """The terminal post-commit sweep catches a start paused before recheck."""
    from llm_bawt.sessions import tool_call_store
    from llm_bawt.sessions.tool_call_store import ToolCallStore

    turns, bot = pg_turns
    turn_id = _open(turns, bot)
    user_id = turns.get_turn(turn_id).user_id
    started = threading.Event()
    resume = threading.Event()
    original = tool_call_store.reconcile_finished_tool

    def paused_recheck(engine, *, turn_id, record_id=None):
        if record_id is not None:
            started.set()
            # timing-ok: a guarded handoff, not a wall-clock performance assertion
            assert resume.wait(10)
        return original(engine, turn_id=turn_id, record_id=record_id)

    monkeypatch.setattr(tool_call_store, "reconcile_finished_tool", paused_recheck)
    worker = threading.Thread(target=lambda: ToolCallStore(turns.engine).save_start(
        turn_id=turn_id, bot_id=bot, user_id=user_id, call_id="review-tool",
        tool_name="tasks_reviews_add",
    ))
    try:
        worker.start()
        # timing-ok: a guarded handoff, not a wall-clock performance assertion
        assert started.wait(10)
        end_turn(turns, turn_id, status="ok", end_reason="stop")
    finally:
        resume.set()
        worker.join(10)
        assert not worker.is_alive()
    try:
        calls = _tool_calls(turns, turn_id)
        assert len(calls) == 1 and calls[0].ended_at is not None
        assert calls[0].result_complete is False
        ended_at = calls[0].ended_at
        ToolCallStore(turns.engine).save_start(
            turn_id=turn_id, bot_id=bot, user_id=user_id, call_id="review-tool",
            tool_name="tasks_reviews_add",
        )
        assert _tool_calls(turns, turn_id)[0].ended_at == ended_at
    finally:
        with turns.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM tool_call_records WHERE turn_id=:id"), {"id": turn_id})


@pytest.mark.integration
def test_tool_start_after_parent_terminal_is_interrupted_by_recheck(pg_turns):
    """The start-side recheck catches a terminal before its insert."""
    from llm_bawt.sessions.tool_call_store import ToolCallStore

    turns, bot = pg_turns
    turn_id = _open(turns, bot)
    user_id = turns.get_turn(turn_id).user_id
    try:
        end_turn(turns, turn_id, status="ok", end_reason="stop")
        ToolCallStore(turns.engine).save_start(
            turn_id=turn_id, bot_id=bot, user_id=user_id, call_id="late-review",
            tool_name="tasks_reviews_add",
        )
        calls = _tool_calls(turns, turn_id)
        assert len(calls) == 1 and calls[0].ended_at is not None
        assert calls[0].result_complete is False
    finally:
        with turns.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM tool_call_records WHERE turn_id=:id"), {"id": turn_id})
