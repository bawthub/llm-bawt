"""The real turn path with a stand-in model, and no delivery database."""
from __future__ import annotations

from datetime import datetime, timezone
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
import pytest
from llm_bawt.service.background_service import BackgroundService
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.service.turn_execution import turn_executions
from tests.service_stub import dispatcher_stub, new_session_record
from tests.turn_ending_fake import FakeTurnStore, install_fake_ending


def _service(stream_raw, *, model_type: str = "claude-code") -> BackgroundService:
    """A service whose model replies with ``stream_raw(messages, **kwargs)``.

    Everything between the request and the client is the real turn path.
    """
    service = BackgroundService.__new__(BackgroundService)
    service.dispatcher = dispatcher_stub(new_session_record())
    service.config = SimpleNamespace(DEFAULT_BOT="nova", DEFAULT_USER="operator")
    service._redis_subscriber = SimpleNamespace(publish_tool_event=AsyncMock())
    service._resolve_request_model = Mock(return_value=("test-model", []))
    service._turn_log_store = FakeTurnStore()
    backend = SimpleNamespace(
        get_session=lambda _sid: None, get_active_session=lambda **_kw: {"id": "sess-1"},
        get_or_create_active_session=lambda **_kw: "sess-1",
    )

    def admit(**row):
        # Every request here is its bot's own turn, so its history is too.
        backend.bot_id, backend.user_id = row["bot_id"], row["user_id"]
        return service._turn_log_store.admit(**row)

    service._persist_turn_log = Mock(side_effect=admit)
    service._after_turn_ended = Mock()
    service._end_generation = Mock()
    service._start_generation = AsyncMock(side_effect=lambda _bot, **events: (
        events.get("cancel_event") or threading.Event(), events.get("done_event") or threading.Event(),
    ))
    service._bind_agent_thread = Mock(return_value=None)
    service._resolve_active_thread_binding = Mock(
        return_value={"thread_session_id": "sess-1"}
    )
    service._maybe_summarize_on_new = Mock()
    service._maybe_rotate_agent_session = Mock()
    service._get_llm_bawt = Mock(return_value=SimpleNamespace(
        client=SimpleNamespace(
            model_definition={"type": model_type},
            get_token_usage=Mock(return_value=None),
            stream_raw=stream_raw,
        ),
        bot=SimpleNamespace(tts_mode=False, agent_backend="claude-code", uses_tools=False),
        bot_id="caid", user_id="operator", adapter=None, tool_format="none",
        history_manager=SimpleNamespace(_db_backend=backend),
        _get_generation_kwargs=dict,
        prepare_messages_for_query=Mock(return_value=[]),
        invalidate_history_cache=Mock(),
    ))
    return service


def _published(service) -> list[dict]:
    return [call.args[2] for call in service._redis_subscriber.publish_tool_event.await_args_list]


def _request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        model="test-model",
        messages=[ChatMessage(role="user", content="do the task")],
        bot_id="caid",
        user="operator",
        stream=False,
        user_message_id="00000000-0000-4000-8000-000000000001",
    )


def _claimed(request: ChatCompletionRequest) -> ChatCompletionRequest:
    """Run execution tests as dispatcher-owned turns, not HTTP direct starts."""
    return request.model_copy(update={
        "inter_bot_delivery_id": "delivery-test",
        "inter_bot_turn_id": "turn-delivery-test",
        "inter_bot_claim_token": "claim-test",
        "inter_bot_bridge_request_id": "req_delivery_test",
    })


@pytest.fixture(autouse=True)
def _isolate(monkeypatch):
    from llm_bawt.service import chat_streaming
    from llm_bawt.delivery.turn_admission import AdmissionClaim

    install_fake_ending(monkeypatch)
    # These service fakes have no delivery database. The provenance regression
    # below restores the real boundary and supplies actual durable delivery rows.
    monkeypatch.setattr("llm_bawt.service.content_lineage.inherit_admitted_request",
                        lambda *_args: None)
    validate, claim = chat_streaming.validate_inter_bot_claim, chat_streaming.turn_admission_claim
    monkeypatch.setattr(chat_streaming, "validate_inter_bot_claim", lambda svc, req: (
        None if getattr(req, "inter_bot_delivery_id", None) == "delivery-test" else validate(svc, req)
    ))
    monkeypatch.setattr(chat_streaming, "turn_admission_claim", lambda svc, req: (
        AdmissionClaim(owner="claim-test", fence=lambda _conn: True)
        if getattr(req, "inter_bot_delivery_id", None) == "delivery-test" else claim(svc, req)
    ))
    monkeypatch.setattr(
        "llm_bawt.service.history_seed.maybe_build_session_seed",
        lambda *_a, **_k: None,
    )
    minted: list[dict] = []

    def mint(**kwargs):
        minted.append(kwargs)
        return "cap-token"

    monkeypatch.setattr("llm_bawt.task_turn_context.mint_for_agent_turn", mint)
    before = set(turn_executions.active_ids())
    yield minted
    for turn_id in set(turn_executions.active_ids()) - before:
        turn_executions.remove(turn_id)


def _protocol_admission(service, monkeypatch):
    """A mocked protocol, for tests that inspect or fail its individual calls."""
    from llm_bawt.service.turn_terminal_follower import TerminalFollower
    from llm_bawt.service.turn_terminal_protocol import FollowerLease

    protocol = Mock()
    protocol.renew.side_effect = lambda lease: lease
    protocol.commit.return_value = SimpleNamespace(snapshot={
        "response_text": "answer", "history_session_id": "canonical-native",
        "completion": {"status": "completed", "end_reason": "stop", "token_usage": None},
    }, won=True)
    service._turn_log_store.get_turn = Mock(return_value=SimpleNamespace(
        id="turn-delivery-test", terminal_protocol_state="open", terminal_snapshot_json=None,
        status="streaming", response_text="",
    ))
    service._turn_log_store.record_in_process_start = Mock()
    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_finalize.project_execution_terminal_from_worker", Mock(),
    )
    service._persist_turn_log.side_effect = None
    service._persist_turn_log.return_value = FollowerLease(
        "turn-delivery-test", "insert-token", datetime.now(timezone.utc),
    )
    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_follower.TurnTerminalProtocol", lambda store: protocol,
    )
    original_start = TerminalFollower.start

    def start(follower):
        follower._stop.wait = Mock(return_value=True)
        return original_start(follower)

    monkeypatch.setattr(TerminalFollower, "start", start)
    llm = service._get_llm_bawt.return_value
    llm.history_manager = SimpleNamespace(_db_backend=SimpleNamespace(
        bot_id="caid", user_id="operator",
        get_or_create_active_session=Mock(return_value="canonical-native"),
    ))
    return protocol, llm
