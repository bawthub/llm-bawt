"""Bridge identity cannot be bound by a protocol worker whose lease was lost."""
import uuid
from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from llm_bawt.service.turn_execution import TurnExecution, TurnExecutionDetached
from llm_bawt.service.turn_logs import TurnLogStore
from llm_bawt.service.turn_terminal_follower import TerminalFollower
from llm_bawt.service.turn_terminal_protocol import FollowerFenceLost
from llm_bawt.service.turn_termination import BRIDGE_COMMAND_KEY, turn_payload
from tests.test_turn_terminal_protocol import protocol, insert_turn, read, expire  # noqa: F401


@pytest.fixture
def store(protocol, monkeypatch):  # noqa: F811
    value = TurnLogStore.__new__(TurnLogStore)
    value.engine = protocol.engine
    value.ttl_hours = None
    monkeypatch.setattr("llm_bawt.service.turn_logs.pin_member_request", Mock())
    return value


def bind(store, turn, **kwargs):
    store.bind_agent_bridge(turn_id=turn, backend="claude-code", session_key="test:user",
                            request_id="request", **kwargs)


def test_protocol_binding_requires_current_owner(protocol, store):  # noqa: F811
    turn = insert_turn(protocol.engine)
    lease = protocol.claim(turn)
    with pytest.raises(FollowerFenceLost):
        bind(store, turn)
    bind(store, turn, follower_lease=lease)
    assert read(protocol.engine, turn).agent_request_id == "request"
    expire(protocol.engine, turn)
    new_owner = protocol.claim(turn)
    with pytest.raises(FollowerFenceLost):
        bind(store, turn, follower_lease=lease)
    bind(store, turn, follower_lease=new_owner)


def test_binding_before_history_pin_is_refused(protocol, store):  # noqa: F811
    turn = insert_turn(protocol.engine, unbound=True)
    lease = protocol.claim(turn)
    with pytest.raises(FollowerFenceLost, match="pinned history"):
        bind(store, turn, follower_lease=lease)
    assert read(protocol.engine, turn).agent_request_id is None


def test_protocol_identity_cannot_change_under_same_request(protocol, store):  # noqa: F811
    turn = insert_turn(protocol.engine)
    lease = protocol.claim(turn)
    bind(store, turn, follower_lease=lease)
    with pytest.raises(FollowerFenceLost, match="immutable"):
        store.bind_agent_bridge(turn_id=turn, backend="other", session_key="test:user",
                                request_id="request", follower_lease=lease)


def test_legacy_binding_needs_no_protocol_lease(protocol, store):  # noqa: F811
    turn = insert_turn(protocol.engine, legacy=True)
    bind(store, turn)
    assert read(protocol.engine, turn).agent_request_id == "request"


def test_execution_passes_exact_follower_lease_and_detaches_before_rebinding():
    store = SimpleNamespace(bind_agent_bridge=Mock())
    execution = TurnExecution("turn", Event(), is_agent=True, store=store)
    from llm_bawt.service.turn_terminal_protocol import FollowerLease
    from datetime import datetime, timezone
    lease = FollowerLease("turn", "token", datetime.now(timezone.utc))
    TerminalFollower(Mock(), lease, execution)
    execution.bind_bridge(backend="bridge", session_key="session", request_id="request")
    assert store.bind_agent_bridge.call_args.kwargs["follower_lease"] is lease
    execution.detach()
    with pytest.raises(TurnExecutionDetached):
        execution.bind_bridge(backend="bridge", session_key="session", request_id="request")
    assert store.bind_agent_bridge.call_count == 1


def command_record(protocol, turn):  # noqa: F811
    return turn_payload(read(protocol.engine, turn).request_json).get(BRIDGE_COMMAND_KEY)


def test_a_bound_command_is_unsent_until_its_owner_starts_publishing(protocol, store):  # noqa: F811
    turn = insert_turn(protocol.engine)
    lease = protocol.claim(turn)
    bind(store, turn, follower_lease=lease)
    assert command_record(protocol, turn) == {"request_id": "request", "state": "unsent"}
    with pytest.raises(FollowerFenceLost):
        store.record_command_sending(turn_id=turn, request_id="another", follower_lease=lease)
    store.record_command_sending(turn_id=turn, request_id="request", follower_lease=lease)
    assert command_record(protocol, turn) == {"request_id": "request", "state": "sending"}
    bind(store, turn, follower_lease=lease)  # a rebind must not claim it was never sent
    assert command_record(protocol, turn)["state"] == "sending"


def test_in_process_start_is_recorded_under_the_lease_and_is_not_unsent(protocol, store):  # noqa: F811
    from llm_bawt.inter_bot_delivery_retry import bridge_command_never_sent

    started, unstarted = insert_turn(protocol.engine), insert_turn(protocol.engine)
    old = protocol.claim(started)
    store.record_in_process_start(turn_id=started, follower_lease=old)
    for turn, lease in ((started, old), (unstarted, protocol.claim(unstarted))):
        protocol.commit(lease, status="error", end_reason="setup_error", error_text="failed")
    assert not bridge_command_never_sent(read(protocol.engine, started))
    assert bridge_command_never_sent(read(protocol.engine, unstarted))
    # These rows were not admitted by save_turn, like turns from before the record.
    assert not bridge_command_never_sent(read(protocol.engine, unstarted), require_start_record=True)
    with pytest.raises(FollowerFenceLost):
        store.record_in_process_start(turn_id=started, follower_lease=old)


def test_a_worker_recovery_replaced_cannot_publish(protocol, store):  # noqa: F811
    turn = insert_turn(protocol.engine)
    old = protocol.claim(turn)
    execution = TurnExecution(turn, Event(), is_agent=True, store=store)
    TerminalFollower(protocol, old, execution)
    execution.bind_bridge(backend="claude-code", session_key="test:user", request_id="request")
    expire(protocol.engine, turn)
    protocol.claim(turn)
    with pytest.raises(TurnExecutionDetached):
        execution.begin_publication()
    assert command_record(protocol, turn)["state"] == "unsent"


@pytest.mark.parametrize("from_reservation", [True, False])
def test_admission_records_that_nothing_has_run_yet(protocol, store, from_reservation):  # noqa: F811
    """TASK-3826: only a turn admitted with the record can prove it did nothing."""
    from llm_bawt.inter_bot_delivery_retry import bridge_command_never_sent
    from llm_bawt.service.turn_terminal_protocol import protocol_reservation_fields

    turn = f"turn-{uuid.uuid4().hex}"
    if from_reservation:
        turn = insert_turn(protocol.engine, legacy=True, status="reserved",
                           **protocol_reservation_fields(assistant_message_id=str(uuid.uuid4())))
        reserved = read(protocol.engine, turn)
        owner = {"bot_id": reserved.bot_id, "user_id": reserved.user_id}
    else:
        owner = {"bot_id": "test-terminal", "user_id": "test-user"}
    lease = store.save_turn(
        turn_id=turn, request_id="request", path="/test", stream=False, model="test", **owner,
        status="pending", latency_ms=None, user_prompt="hi", request_payload={"messages": []},
        response_text="", tool_calls=[], assistant_message_id=str(uuid.uuid4()), terminal_protocol=True,
    )
    assert lease is not None
    payload = turn_payload(read(protocol.engine, turn).request_json)
    assert payload == {"messages": [], "in_process_run": {"state": "unstarted"}}
    protocol.commit(lease, status="error", end_reason="setup_error", error_text="failed")
    assert bridge_command_never_sent(read(protocol.engine, turn), require_start_record=True)
