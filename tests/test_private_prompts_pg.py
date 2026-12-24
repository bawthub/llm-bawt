"""TASK-3968: a private conversation's words never reach a table, and never
come back as another message or as ordinary history."""
from __future__ import annotations

import asyncio
import json
import uuid

import pytest
from sqlalchemy import text as sa_text

from llm_bawt.request_identity import IdentityConflict, ReplayUnverifiable
from llm_bawt.sessions import private_prompts
from llm_bawt.service.turn_admission import reserve_turn
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.sessions.private_prompts import (
    PLACEHOLDER, PROMPT_KEY, PrivatePromptLost, PrivatePromptStore,
)
from tests.test_inter_bot_delivery import delivery_store  # noqa: F401  (fixture)
from tests.test_turn_terminal_protocol import end_turn, start_run

pytestmark = [pytest.mark.integration, pytest.mark.usefixtures("private_app_pg")]
SECRET = "the-private-words"


def _payload(content=SECRET, **extra):
    return {"messages": [{"role": "user", "content": content}], **extra}


def _session(store, bot, private):
    TurnLogStore(store.config)
    sid = str(uuid.uuid4())
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            INSERT INTO sessions (id, bot_id, user_id, status, started_at, is_private)
            VALUES (:id, :bot, 'operator', 'archived', now(), :private)
        """), {"id": sid, "bot": bot, "private": private})
    return sid


def _send(store, sender, target, sid, words=SECRET, message_id=None, context=SECRET, **options):
    message_id = message_id or str(uuid.uuid4())
    return store.enqueue(
        sender_bot_id=sender, target_bot_id=target, message=words,
        payload=_payload(words, bot_id=target, user="operator", session_id=sid, user_message_id=message_id,
                         client_system_context=context, **options.pop("extra", {})),
        user_message_id=message_id, **options,
    )


def _restart(monkeypatch):
    monkeypatch.setattr(private_prompts, "PRIVATE_PROMPTS", PrivatePromptStore())


def _stored(store, target):
    with store.engine.connect() as conn:
        return "\n".join(str(row[0]) for table, column in (
            ("inter_bot_deliveries", "target_bot_id"), ("turn_logs", "bot_id"))
            for row in conn.execute(sa_text(f"SELECT row_to_json(t)::text FROM {table} t WHERE {column}=:bot"),
                                    {"bot": target}))


@pytest.mark.parametrize("private", [True, False])
def test_queue_row_and_reservation_hold_no_private_words_but_dispatch_gets_them(delivery_store, private):  # noqa: F811
    PRIVATE_PROMPTS = private_prompts.PRIVATE_PROMPTS
    store, sender, target = delivery_store
    record, _ = _send(store, sender, target, _session(store, target, private))
    claimed = store.claim_next(target, claim_owner="test", steer_capable=False)
    assert claimed is not None and claimed.id == record.id
    assert (SECRET in _stored(store, target)) is not private
    payload = PRIVATE_PROMPTS.restore(store.payload(record.id))
    assert payload["messages"] == [{"role": "user", "content": SECRET}]
    assert payload["client_system_context"] == SECRET and PROMPT_KEY not in payload


def test_an_approval_reservation_of_a_private_session_holds_no_words(delivery_store):  # noqa: F811
    store, _, target = delivery_store
    for private in (True, False):
        turn_id = f"turn-{uuid.uuid4().hex}"
        reserve_turn(store.engine, turn_id=turn_id, bot_id=target, user_id="operator", user_prompt=SECRET,
                     request_json=_payload(session_id=_session(store, target, private),
                                           continuation_payload={"result": SECRET}, inter_bot_turn_id=turn_id),
                     trigger_message_id=None, owner="claim", assistant_message_id=str(uuid.uuid4()))
        assert (SECRET in _stored(store, target)) is not private
        with store.engine.begin() as conn:
            conn.execute(sa_text("DELETE FROM turn_logs WHERE id=:id"), {"id": turn_id})


@pytest.mark.parametrize("producer", ["bot", "ordinary", "maintenance"])
def test_a_resend_is_the_same_request_or_refused(delivery_store, monkeypatch, producer):  # noqa: F811
    store, sender, target = delivery_store
    sid, other = _session(store, target, True), _session(store, target, True)
    message_id = str(uuid.uuid4())
    same = {"message_id": message_id, "producer": producer, "idempotency_key": f"{producer}:{message_id}"}
    record, duplicate = _send(store, sender, target, sid, **same)
    assert not duplicate and record.private_text == SECRET
    again, duplicate = _send(store, sender, target, sid, **same)
    assert duplicate and again.id == record.id

    def refused(session, words, **changed):
        with pytest.raises(IdentityConflict):
            _send(store, sender, target, session, words, **{**same, **changed})

    refused(sid, "other words")
    refused(sid, SECRET, context="other context")
    refused(other, "other words")
    held = private_prompts.PRIVATE_PROMPTS.restore(store.payload(record.id))
    assert held["messages"][0]["content"] == SECRET and held["client_system_context"] == SECRET

    _restart(monkeypatch)
    for session, words in ((sid, SECRET), (sid, "other words"), (other, "other words")):
        with pytest.raises(ReplayUnverifiable):
            _send(store, sender, target, session, words, **same)
    with pytest.raises(PrivatePromptLost):
        private_prompts.PRIVATE_PROMPTS.restore(store.payload(record.id))


def test_a_padded_session_id_and_a_supplied_key_are_still_private(delivery_store):  # noqa: F811
    from llm_bawt.service.schemas import ChatCompletionRequest

    store, sender, target = delivery_store
    sid = _session(store, target, True)
    request = ChatCompletionRequest(messages=[{"role": "user", "content": "x"}], session_id=f" {sid}\t")
    assert request.session_id == sid
    record, _ = _send(store, sender, target, f" {sid} ", extra={PROMPT_KEY: "made-up"})
    assert SECRET not in _stored(store, target)
    assert private_prompts.PRIVATE_PROMPTS.restore(store.payload(record.id))["messages"][0]["content"] == SECRET


@pytest.mark.parametrize("steering", [False, True])
def test_a_lost_prompt_fails_its_delivery_and_starts_nothing(delivery_store, monkeypatch, steering):  # noqa: F811
    from types import SimpleNamespace

    from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher

    store, sender, target = delivery_store
    record, _ = _send(store, sender, target, _session(store, target, True))
    claimed = store.claim_next(target, claim_owner="test", steer_capable=False)
    _restart(monkeypatch)
    service = SimpleNamespace(config=store.config)  # running anything would need more
    dispatcher = InterBotDeliveryDispatcher(service)
    emitted = []

    async def emit(row, *_args, **_kwargs):
        emitted.append(row.status)

    monkeypatch.setattr(dispatcher, "_emit", emit)
    asyncio.run((dispatcher._steer if steering else dispatcher._dispatch)(claimed))
    failed = store.get(record.id)
    assert failed.status == "FAILED" and "Send it again" in failed.last_error
    assert emitted == ["FAILED"] and SECRET not in _stored(store, target)


def _running_turn(store, target, sid):
    """A live steerable turn in ``sid``."""
    from llm_bawt.memory.postgresql import _sanitize_table_name

    partition, turn_id, trigger = _sanitize_table_name(target), f"turn-{uuid.uuid4().hex}", str(uuid.uuid4())
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            f"CREATE TABLE IF NOT EXISTS messages_p_{partition} PARTITION OF messages FOR VALUES IN ('{partition}')"))
        conn.execute(sa_text("""
            INSERT INTO messages (id, bot_id, role, content, timestamp, session_id)
            VALUES (:id, :bot, 'user', 'hi', 1, :sid)
        """), {"id": trigger, "bot": partition, "sid": sid})
        conn.execute(sa_text("""
            INSERT INTO turn_logs (id, created_at, path, stream, bot_id, user_id, status, user_prompt,
                response_text, trigger_message_id, agent_backend, agent_steer_caps, agent_session_key,
                agent_request_id)
            VALUES (:id, now(), '/test', true, :bot, 'operator', 'streaming', '', '', :trigger,
                'claude-code', 'next,now', 'key', 'request')
        """), {"id": turn_id, "bot": target, "trigger": trigger})
    return turn_id


@pytest.mark.parametrize("origin", ["private", "same", "other"])
def test_send_anyway_interrupts_only_a_turn_in_its_own_conversation(delivery_store, monkeypatch, origin):  # noqa: F811
    store, sender, target = delivery_store
    running = _session(store, target, False)
    sid = running if origin == "same" else _session(store, target, origin == "private")
    _running_turn(store, target, running)
    monkeypatch.setattr("llm_bawt.service.gate_steer_escalation.send_now_exemption",
                        lambda conn, head: frozenset({1}))
    record, _ = _send(store, sender, target, sid, extra={"prefer_steer": False})
    claimed = store.claim_next(target, claim_owner="test", steer_capable=frozenset({"next", "now"}))
    if origin == "same":
        assert claimed.id == record.id and claimed.status == "STEERING"
    else:
        assert claimed is None and store.get(record.id).status == "QUEUED"


def test_a_private_message_never_steers_even_when_asked(delivery_store):  # noqa: F811
    store, sender, target = delivery_store
    sid = _session(store, target, True)
    _running_turn(store, target, sid)
    for extra in ({"prefer_steer": True, "user_text_steer": True}, {"voice_input": True}):
        record, _ = _send(store, sender, target, sid, extra=extra)
        assert store.claim_next(target, claim_owner="test", steer_capable=frozenset({"next", "now"})) is None
        assert store.get(record.id).status == "QUEUED"


def test_ordinary_history_reads_leave_out_private_sessions(delivery_store):  # noqa: F811
    from types import SimpleNamespace

    from llm_bawt.memory.ownership import MemoryAuthority, OPERATOR_MEMORY_AUTHORITY
    from llm_bawt.memory.read_scope import not_private_sql
    from llm_bawt.memory.postgresql import _sanitize_table_name
    from llm_bawt.service.routes.history_page_query import load_history_page
    from llm_bawt.service.routes.history_pages import _WindowAnchorNotFound, _load_window_via_sql

    store, _, target = delivery_store
    ids = {}
    partition = _sanitize_table_name(target)
    with store.engine.begin() as conn:
        conn.execute(sa_text(
            f"CREATE TABLE messages_p_{partition} PARTITION OF messages FOR VALUES IN ('{partition}')"))
    for private in (True, False):
        ids[private], sid = str(uuid.uuid4()), _session(store, target, private)
        with store.engine.begin() as conn:
            conn.execute(sa_text("""
                INSERT INTO messages (id, bot_id, role, content, timestamp, session_id)
                VALUES (:id, :bot, 'assistant', :text, 1, :sid)
            """), {"id": ids[private], "bot": partition, "text": SECRET, "sid": sid})
    service = SimpleNamespace(config=store.config)
    for user in ("operator", None):
        page, _, _ = load_history_page(service, target, 10, None, None, None, user)
        assert [row["id"] for row in page] == [ids[False]]
        window, _, _ = _load_window_via_sql(service, target, ids[False], 5, 5, user_id=user)
        assert [row["id"] for row in window] == [ids[False]]
        with pytest.raises(_WindowAnchorNotFound):
            _load_window_via_sql(service, target, ids[True], 5, 5, user_id=user)
    scopes = [MemoryAuthority(user_id="operator").scope(target), OPERATOR_MEMORY_AUTHORITY.scope(target)]
    with store.engine.connect() as conn:
        for clause, params in [(not_private_sql(), {}), *(
                (scope.message_read_predicate, scope.params) for scope in scopes)]:
            found = conn.execute(sa_text(f"SELECT id FROM messages WHERE bot_id=:part AND {clause}"),
                                 {"part": partition, **params}).scalars().all()
            assert found == [ids[False]]


def test_a_retry_note_survives_and_held_prompts_expire():
    now = [0.0]
    store = PrivatePromptStore(ttl=10, clock=lambda: now[0])
    payload = _payload(session_id="s")
    row = store.hide(payload, identity=("bot", "m1"))
    assert SECRET not in json.dumps(row) and store.text(row) is None  # nothing held before admission
    store.hold(row, payload)
    row["messages"][0]["content"] = f"Restart note.\n\n{PLACEHOLDER}"
    assert store.restore(row)["messages"][0]["content"] == f"Restart note.\n\n{SECRET}"
    with pytest.raises(PrivatePromptLost):
        store.restore({**row, "session_id": "other"})
    now[0] = 11
    with pytest.raises(PrivatePromptLost):
        store.restore(row)
    now[0] = 0
    store.hold(row, payload)
    store.end("s")
    assert store.text(row) is None


def _preseeded(store, sender, target, private):
    """A row as the previous version queued it: the words, and no marker."""
    sid = _session(store, target, False)
    record, _ = _send(store, sender, target, sid)
    if private:
        with store.engine.begin() as conn:
            conn.execute(sa_text("UPDATE sessions SET is_private=true WHERE id=:id"), {"id": sid})
        from llm_bawt.sessions import persistence

        persistence._private_cache.clear()
    payload = store.payload(record.id)
    assert PROMPT_KEY not in payload and payload["messages"][0]["content"] == SECRET
    return record


def _turns(store, target):
    with store.engine.connect() as conn:
        return conn.execute(sa_text("SELECT row_to_json(t)::text FROM turn_logs t WHERE bot_id=:bot"),
                            {"bot": target}).scalars().all()


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize("private", [True, False])
def test_a_row_queued_before_the_update_fails_unless_ordinary(delivery_store, private, busy):  # noqa: F811
    store, sender, target = delivery_store
    record = _preseeded(store, sender, target, private)
    if busy:
        _running_turn(store, target, _session(store, target, False))
    before = len(_turns(store, target))
    claimed = store.claim_next(target, claim_owner="test", steer_capable=frozenset({"next", "now"}))
    row = store.get(record.id)
    if private:
        assert claimed is None and row.status == "FAILED" and "Send it again" in row.last_error
        assert len(_turns(store, target)) == before and SECRET not in "".join(_turns(store, target))
    else:
        assert claimed.id == record.id and claimed.status == ("STEERING" if busy else "DISPATCHING")
        assert busy or SECRET in "".join(_turns(store, target))


@pytest.mark.parametrize("private", [True, False])
def test_an_accepted_row_from_before_the_update_reattaches_without_words(delivery_store, private):  # noqa: F811
    store, sender, target = delivery_store
    record = _preseeded(store, sender, target, private)
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE inter_bot_deliveries SET transport_accepted_at=now(), delivery_mode='turn'"
                             " WHERE id=:id"), {"id": record.id})
    claimed = store.claim_next(target, claim_owner="test", steer_capable=False)
    assert claimed.id == record.id and claimed.status == "DISPATCHING"
    turns = _turns(store, target)
    assert len(turns) == 1 and (SECRET in turns[0]) is not private


@pytest.mark.parametrize("busy", [False, True])
@pytest.mark.parametrize(("accepted", "metadata", "status", "error"), [
    (True, {}, "FAILED", "isn't known"),
    (False, {}, "FAILED", "isn't known"),  # claimed, answer never seen
    (True, {"steer_started": {"generation": 0}}, "DELIVERED", None),
    (False, {"steer_claimed_generation": 0, "steer_generation": 1}, "FAILED", "was not sent"),
])
def test_a_steer_from_before_the_update_never_becomes_a_new_turn(  # noqa: F811
    delivery_store, busy, accepted, metadata, status, error,
):
    store, sender, target = delivery_store
    record = _preseeded(store, sender, target, True)
    steered = f"turn-{uuid.uuid4().hex}"
    if busy:
        steered = _running_turn(store, target, _session(store, target, False))
    assert steered != record.turn_id
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE inter_bot_deliveries SET delivery_mode='steer', target_turn_id=:steered,
                transport_accepted_at=CASE WHEN :accepted THEN now() END,
                metadata_json=COALESCE(metadata_json, '{}'::jsonb) || CAST(:metadata AS jsonb)
            WHERE id=:id
        """), {"id": record.id, "steered": steered, "accepted": accepted, "metadata": json.dumps(metadata)})
    before = _turns(store, target)
    assert store.claim_next(target, claim_owner="test", steer_capable=frozenset({"next", "now"})) is None
    row = store.get(record.id)
    assert row.status == status and row.target_turn_id == steered
    assert error in row.last_error if error else row.last_error is None
    assert _turns(store, target) == before


@pytest.mark.parametrize("private", [True, False])
@pytest.mark.parametrize("manual", [False, True])
def test_a_retry_never_copies_an_unprotected_private_row(delivery_store, private, manual):  # noqa: F811
    from llm_bawt.inter_bot_delivery_retry import (
        DeliveryRetryConflict, fail_claim_with_restart_retry, retry_failed_delivery,
    )

    store, sender, target = delivery_store
    record = _preseeded(store, sender, target, False)
    claimed = store.claim_next(target, claim_owner="test", steer_capable=False)
    with store.engine.begin() as conn:
        conn.execute(sa_text("""
            UPDATE turn_logs SET status='aborted', ended_at=now(), request_json=CAST(:cause AS jsonb) WHERE id=:id
        """), {"id": record.turn_id, "cause": json.dumps({"abort_cause": {"cause": "host_shutdown"}})})
        conn.execute(sa_text("UPDATE sessions SET is_private=:private WHERE bot_id=:bot"),
                     {"private": private, "bot": target})
    from llm_bawt.sessions import persistence

    persistence._private_cache.clear()
    if manual:
        assert store.fail_claim(record.id, claimed.claim_token, "stopped").status == "FAILED"
        if private:
            with pytest.raises(DeliveryRetryConflict, match="Send it again"):
                retry_failed_delivery(store, record.id)
        else:
            assert retry_failed_delivery(store, record.id)[0].status == "QUEUED"
    else:
        failed, child = fail_claim_with_restart_retry(store, claimed, claimed.claim_token, "stopped")
        assert failed.status == "FAILED"
        assert (child is None) is private
        if private:
            assert failed.metadata["restart_retry_outcome"]["outcome"] == "refused"
    with store.engine.connect() as conn:
        rows = conn.execute(sa_text("SELECT count(*) FROM inter_bot_deliveries WHERE target_bot_id=:bot"),
                            {"bot": target}).scalar_one()
    assert rows == (1 if private else 2)


@pytest.mark.parametrize("bound", [True, False])
@pytest.mark.parametrize("private", [True, False])
def test_a_captured_proxy_request_is_kept_only_for_an_ordinary_turn(  # noqa: F811
    delivery_store, monkeypatch, private, bound,
):
    from llm_bawt.service.egress_capture_store import EgressCaptureStore
    from llm_bawt.service.routes import turn_logs as routes
    from llm_bawt.sessions import persistence

    store, sender, target = delivery_store
    sid = _session(store, target, private)
    record, _ = _send(store, sender, target, sid)
    assert store.claim_next(target, claim_owner="test", steer_capable=False).id == record.id
    logs, request_id = TurnLogStore(store.config), uuid.uuid4().hex
    with store.engine.begin() as conn:
        conn.execute(sa_text("UPDATE turn_logs SET agent_request_id=:rid WHERE id=:id"),
                     {"rid": request_id, "id": record.turn_id})
    if bound:  # otherwise the app restarted since the turn began
        persistence.bind_turn_for_session(record.turn_id, sid, target, "operator")
    monkeypatch.setattr(routes, "get_turn_log_store", lambda: logs)
    result = routes.record_turn_egress(routes.EgressCaptureIn(
        request_id=request_id, seq=1, body_json=json.dumps({"model": "m", "input": SECRET})))
    persistence.release_turn(record.turn_id)
    assert result == {"turn_id": record.turn_id, "created": not private}
    assert len(EgressCaptureStore(store.engine).for_turn(record.turn_id)) == (0 if private else 1)


@pytest.mark.parametrize("private", [True, False])
def test_a_direct_turn_is_still_known_as_private_after_a_restart(delivery_store, monkeypatch, private):  # noqa: F811
    """TASK-4010: a turn started without a queue row, asked for again later."""
    from llm_bawt.service.delivery_reply import PRIVATE_REPLY_GONE, resolve_direct_turn_reply
    from llm_bawt.sessions import persistence

    store, _, target = delivery_store
    sid, turn_id, message_id = _session(store, target, private), f"turn-{uuid.uuid4().hex}", str(uuid.uuid4())
    logs = TurnLogStore(store.config)
    # conftest answers "ordinary" for every session; the real lookup reads this row.
    monkeypatch.setattr(persistence, "_lookup_private", lambda _sid: private)
    sink = persistence.bind_turn_for_session(turn_id, sid, target, "operator")
    assert sink.private is private
    logs.save_turn(**sink.turn_log_fields(dict(
        turn_id=turn_id, request_id=None, path="/v1/chat/completions", stream=True, model="m",
        bot_id=target, user_id="operator", status="streaming", latency_ms=None, user_prompt=SECRET,
        request_payload=_payload(), response_text=None, tool_calls=None, trigger_message_id=message_id,
        assistant_message_id=str(uuid.uuid4()))))
    start_run(logs.engine, turn_id, history_session_id=sid)
    # An ordinary turn that ends without text is a real empty reply.
    assert end_turn(logs, turn_id, response_text=SECRET if private else "")
    persistence.release_turn(turn_id)  # the app restarted
    persistence._private_cache.clear()
    assert (SECRET in _stored(store, target)) is not private
    reply = resolve_direct_turn_reply(logs, turn_id, bot_id=target, user_id="operator", user_message_id=message_id)
    if private:
        assert (reply["status"], reply["error"]) == ("UNRESOLVED", PRIVATE_REPLY_GONE)
    else:
        assert (reply["status"], reply["response_text"]) == ("DELIVERED", "")
