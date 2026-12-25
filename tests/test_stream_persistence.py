"""Lifecycle events of a waited turn, and what its ending saves."""

from __future__ import annotations

import asyncio
import threading
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from agent_bridge.continuity import continuity_digest

from llm_bawt.message_authorship import AuthorReference
from llm_bawt.service.background_service import BackgroundService
from llm_bawt.service.chat_stream_worker import consume_stream_chunks
from llm_bawt.service.schemas import ChatCompletionRequest, ChatMessage
from llm_bawt.service.turn_terminal_finalize import prepare_terminal_content
from tests.support.turn_service import _isolate, _service
from llm_bawt.service.turn_stream_context import TurnProgress

__all__ = ["_isolate"]


class _ClosedLoop:
    """Event-loop stub that simulates a disconnected client loop."""

    def call_soon_threadsafe(self, *args, **kwargs):
        raise RuntimeError("Event loop is closed")


class _CapturingLoop:
    """Event-loop stub that captures thread-safe queue puts."""

    def call_soon_threadsafe(self, callback, *args):
        callback(*args)


def _saved(client, *, token_usage=None) -> dict:
    """What a finished turn freezes for its reply, given the client that ran it."""
    return prepare_terminal_content(
        BackgroundService.__new__(BackgroundService), SimpleNamespace(client=client, adapter=None),
        response_text="done", tool_context="", tool_call_details=[], token_usage=token_usage,
    )["terminal"]


@pytest.mark.parametrize("sender_mode", ["durable", "synchronous"])
def test_inter_bot_nonstream_turn_publishes_visible_lifecycle(
    monkeypatch, sender_mode: str,
) -> None:
    # Lifecycle probe: admission and delivery persistence are fakes. The real
    # provenance boundary has its own database-backed route regression.
    monkeypatch.setattr(
        "llm_bawt.service.content_lineage.inherit_admitted_request", lambda *_: None,
    )
    def stream_raw(*_args, **_kwargs):
        yield {
            "event": "tool_call",
            "name": "Read",
            "arguments": {"file_path": "x.py"},
            "provider": "claude-code",
            "tool_use_id": "tool-1",
        }
        yield {
            "event": "tool_result",
            "name": "Read",
            "arguments": {"file_path": "x.py"},
            "result": "contents",
            "provider": "claude-code",
            "tool_use_id": "tool-1",
        }
        yield "visible reply"

    service = _service(stream_raw)
    service._resolve_active_thread_binding.return_value = {"thread_session_id": "sess-visible-abc"}
    service.dispatcher = SimpleNamespace(
        store=SimpleNamespace(
            engine=object(),  # admission claim is constructed; persistence is mocked below
            validate_claim=Mock(return_value=True),
            get=Mock(return_value=SimpleNamespace(
                sender_bot_id="snark",
                author=AuthorReference.bot("snark"),
                metadata={},
            )),
        )
    )
    coordinated: list[dict] = []

    class FakeCoordinator:
        def __init__(self, _engine):
            pass

        def start(self, event):
            coordinated.append(event)
            return {**event, "_tool_persisted": True}

        def end(self, event):
            coordinated.append(event)
            return {**event, "_tool_persisted": True}

    monkeypatch.setattr(
        "llm_bawt.service.chat_streaming.ToolEventCoordinator",
        FakeCoordinator,
    )

    monkeypatch.setattr(
        "llm_bawt.service.history_seed.maybe_build_session_seed",
        lambda *_args, **_kwargs: None,
    )

    request_kwargs = {
        "model": "test-model",
        "messages": [ChatMessage(role="user", content="background prompt")],
        "bot_id": "loopy",
        "user": "operator",
        "stream": False,
        "user_message_id": "user-visible",
    }
    if sender_mode == "durable":
        request_kwargs.update({
            "inter_bot_delivery_id": "delivery-visible",
            "inter_bot_turn_id": "turn-visible",
            "inter_bot_bridge_request_id": "req-visible",
            "inter_bot_claim_token": "claim-visible",
        })
    request = ChatCompletionRequest(**request_kwargs)
    if sender_mode == "synchronous":
        monkeypatch.setattr("llm_bawt.service.chat_streaming.admit_ordinary_agent_turn", lambda *_a, **_k: None)
        request._internal_inter_bot_sender_id = "snark"

    response = asyncio.run(service.chat_completion(request))

    assert response.choices[0].message.content == "visible reply"
    events = [call.args[2] for call in service._redis_subscriber.publish_tool_event.await_args_list]
    assert [event.get("event") or event["_type"] for event in events] == [
        "turn_start",
        "tool_start",
        "tool_end",
        "text_delta",
        "tts_delta",
        "turn_complete",
    ]
    assert events[0]["trigger_message_id"] == "user-visible"
    assert events[1]["tool_name"] == "Read"
    assert events[1]["call_id"] == events[2]["call_id"]
    assert events[2]["result"] == "contents"
    assert coordinated == [
        {key: value for key, value in events[1].items() if key != "_tool_persisted"},
        {key: value for key, value in events[2].items() if key != "_tool_persisted"},
    ]
    assert events[3]["delta"] == "visible reply"
    assert events[-1]["status"] == "completed"
    assert events[-1]["assistant_message_id"] == events[0]["assistant_message_id"]

    # TASK-709: turn_start and turn_complete carry the durable session_id so
    # a receiving BawtHub window can route lifecycle events to the correct
    # thread without a follow-up DB fetch. Value comes from the pre-emit
    # session resolve (see ChatStreamingMixin._start_turn) — either
    # ``request.session_id`` (dispatcher-written target for reset deliveries;
    # explicit thread selection for chat clients) or the target bot's
    # active-thread fallback.
    assert "session_id" in events[0], "turn_start must carry session_id"
    assert "session_id" in events[-1], "turn_complete must carry session_id"
    assert events[0]["session_id"] == "sess-visible-abc"
    assert events[-1]["session_id"] == "sess-visible-abc"


@pytest.mark.parametrize("reset_policy", ["reset_retain_history", "reset_without_history"])
def test_inter_bot_nonstream_turn_start_prefers_request_session_over_archived_seed(
    monkeypatch, reset_policy: str,
) -> None:
    """TASK-709 F1: for durable inter-bot deliveries with a reset session
    policy, the dispatcher writes the NEW (target) session id to
    ``request.session_id`` and the OLD/ARCHIVED session id to
    ``inter_bot_seed_session_id`` (the history SOURCE for
    ``build_context_seed``). The lifecycle payload's ``session_id`` must
    route to the TARGET, not the archived source — otherwise turn_start
    events go to the dead thread and the pane on the fresh session gates
    them out as "wrong thread"."""
    # This fixture deliberately has no delivery database (see lifecycle probe).
    monkeypatch.setattr(
        "llm_bawt.service.content_lineage.inherit_admitted_request", lambda *_: None,
    )
    service = _service(Mock(return_value=["reply"]))
    service.dispatcher = SimpleNamespace(
        store=SimpleNamespace(
            engine=object(),  # admission claim is constructed; persistence is mocked below
            validate_claim=Mock(return_value=True),
            bind_new_session_seed=Mock(return_value=True),
            get=Mock(return_value=SimpleNamespace(
                sender_bot_id="snark",
                author=AuthorReference.bot("snark"),
                metadata={},
            )),
        )
    )
    # Active-thread resolver would return a fallback if request.session_id were
    # missing, but with request.session_id present it MUST NOT be consulted
    # for the pre-emit lifecycle session id.
    active_resolver = Mock(return_value={"thread_session_id": "sess-fresh-target"})
    service._resolve_active_thread_binding = active_resolver

    class FakeCoordinator:
        def __init__(self, _engine):
            pass

        def start(self, event):
            return {**event, "_tool_persisted": True}

        def end(self, event):
            return {**event, "_tool_persisted": True}

    monkeypatch.setattr(
        "llm_bawt.service.chat_streaming.ToolEventCoordinator",
        FakeCoordinator,
    )

    monkeypatch.setattr(
        "llm_bawt.service.history_seed.maybe_build_session_seed",
        lambda *_args, **_kwargs: None,
    )
    seed_source = Mock(return_value={"messages": [{"role": "user", "content": "prior context"}]})
    monkeypatch.setattr("llm_bawt.service.history_seed.build_context_seed", seed_source)

    request = ChatCompletionRequest(
        model="test-model",
        messages=[ChatMessage(role="user", content="reset delivery")],
        bot_id="loopy",
        user="operator",
        stream=False,
        user_message_id="user-reset",
        # request.session_id = the NEW (target) session id the dispatcher
        # rotated into. This is where the turn_start/turn_complete lifecycle
        # events must be routed so the fresh pane picks them up.
        session_id="sess-fresh-target",
        inter_bot_delivery_id="delivery-reset",
        inter_bot_turn_id="turn-reset",
        inter_bot_bridge_request_id="req-reset",
        inter_bot_claim_token="claim-reset",
        # inter_bot_seed_session_id = the OLD/ARCHIVED session id from which
        # ``build_context_seed`` reads history. MUST NOT be emitted as the
        # lifecycle session id — that would route events to the dead thread.
        inter_bot_seed_session_id="sess-archived-source",
        inter_bot_session_policy=reset_policy,
    )

    asyncio.run(service.chat_completion(request))
    service._maybe_rotate_agent_session.assert_not_called()
    # TASK-1579: the reset binds the exact seed its provider ack must match.
    applied = [{"role": "user", "content": "prior context"}] if reset_policy == "reset_retain_history" else []
    service.dispatcher.store.bind_new_session_seed.assert_called_once_with(
        "delivery-reset", {"payload_digest": continuity_digest(applied), "count": len(applied)},
    )
    if reset_policy == "reset_retain_history":
        service._maybe_summarize_on_new.assert_called_once()
        assert service._maybe_summarize_on_new.call_args.kwargs["thread_binding"] == {
            "thread_session_id": "sess-archived-source",
        }
        assert seed_source.call_args.kwargs["session_id"] == "sess-archived-source"
        assert service._get_llm_bawt.return_value.client.stream_raw.call_args.kwargs["inject_messages"] == [
            {"role": "user", "content": "prior context"},
        ]
    else:
        service._maybe_summarize_on_new.assert_not_called()
        seed_source.assert_not_called()
        assert service._get_llm_bawt.return_value.client.stream_raw.call_args.kwargs["inject_messages"] == []

    events = [call.args[2] for call in service._redis_subscriber.publish_tool_event.await_args_list]
    turn_start = next(e for e in events if e["_type"] == "turn_start")
    turn_complete = next(e for e in events if e["_type"] == "turn_complete")
    # F1: request.session_id (dispatcher-written target) wins.
    assert turn_start["session_id"] == "sess-fresh-target"
    assert turn_complete["session_id"] == "sess-fresh-target"
    # F1: the archived seed id must NEVER surface in a lifecycle payload.
    for evt in events:
        assert evt.get("session_id") != "sess-archived-source", (
            f"archived seed session id must not be emitted; got in {evt.get('_type')}"
        )


def test_post_done_usage_survives_nonstream_backend_and_turn_finalization(monkeypatch) -> None:
    from agent_bridge.events import AgentEvent, AgentEventKind
    from llm_bawt.agent_backends import agent_bridge as bridge_module
    from llm_bawt.clients.agent_backend_client import AgentBackendClient

    done_usage = {"input_tokens": 11, "output_tokens": 3, "usage_status": "final"}
    enriched = {**done_usage, "resident_tokens": 55, "resident_source": "claude_sdk_context",
                "context_breakdown": {"read_ms": 23.1}}

    class FakeRedisSubscriber:
        def __init__(self, _url):
            self._redis = SimpleNamespace(connection_pool=SimpleNamespace(
                connection_kwargs={"url": "redis://localhost:6379/0"}))

        async def connect(self):
            pass

        async def send_command(self, **_kwargs):
            pass

        async def subscribe_run(self, *_args, **_kwargs):
            yield AgentEvent(event_id="done", session_key="s", run_id="r",
                             kind=AgentEventKind.ASSISTANT_DONE, origin="assistant",
                             text="done", token_usage=done_usage)
            yield AgentEvent(event_id="enriched", session_key="s", run_id="r",
                             kind=AgentEventKind.USAGE_UPDATE, origin="system",
                             token_usage=enriched)

        async def close(self):
            pass

    monkeypatch.setattr(bridge_module, "get_agent_subscriber", lambda: SimpleNamespace(
        _redis_url="redis://fixture.invalid/0", _redis=SimpleNamespace(connection_pool=SimpleNamespace(
            connection_kwargs={"url": "redis://localhost:6379/0"}))))
    monkeypatch.setattr("agent_bridge.subscriber.RedisSubscriber", FakeRedisSubscriber)
    backend = bridge_module.AgentBridgeBackend()
    result = asyncio.run(backend.chat_full("hello", {"bot_id": "test"}))
    assert result.text == "done"

    client = AgentBackendClient.__new__(AgentBackendClient)
    client._with_turn_settings = lambda config, **_kw: config
    client.last_result = result
    assert _saved(client)["token_usage"] == enriched


def test_explicit_stream_usage_wins_and_backend_tools_are_saved(monkeypatch) -> None:
    class FakeAgentBackendClient:
        def get_token_usage(self):
            return {"resident_tokens": 1}

        def get_tool_calls(self):
            return [{"name": "search_web", "display_name": "search_web",
                     "arguments": {"query": "ai"}, "result": "ok"}]

    monkeypatch.setattr("llm_bawt.service.turn_lifecycle.AgentBackendClient", FakeAgentBackendClient)
    explicit = {"resident_tokens": 99, "resident_source": "stream"}
    saved = _saved(FakeAgentBackendClient(), token_usage=explicit)
    assert saved["token_usage"] == explicit
    assert "search_web" in saved["tool_context"] and saved["tool_context"].endswith("ok")


def test_resolve_turn_usage_recovers_partial_backend_result(monkeypatch) -> None:
    service = BackgroundService.__new__(BackgroundService)

    class FakeAgentBackendClient:
        def get_token_usage(self):
            return {
                "resident_tokens": 139613,
                "resident_source": "interrupted_iteration_total_input",
                "usage_status": "partial",
            }

    from llm_bawt.service import turn_lifecycle as tl_module

    monkeypatch.setattr(tl_module, "AgentBackendClient", FakeAgentBackendClient)
    llm_bawt = SimpleNamespace(client=FakeAgentBackendClient())

    assert service._resolve_turn_token_usage(llm_bawt, None) == {
        "resident_tokens": 139613,
        "resident_source": "interrupted_iteration_total_input",
        "usage_status": "partial",
    }


def test_stream_persists_on_client_disconnect() -> None:
    cancel_event = threading.Event()
    progress = TurnProgress()

    cancelled = consume_stream_chunks(
        iter(["hello", " ", "world"]),
        cancel_event=cancel_event,
        loop=_ClosedLoop(),
        chunk_queue=asyncio.Queue(),
        progress=progress,
    )

    assert cancelled is False
    assert progress.text == "hello world"


def test_stream_persists_on_cancellation() -> None:
    cancel_event = threading.Event()
    progress = TurnProgress()

    def _iter_chunks():
        yield "a"
        cancel_event.set()
        yield "b"
        yield "c"

    cancelled = consume_stream_chunks(
        _iter_chunks(),
        cancel_event=cancel_event,
        loop=_CapturingLoop(),
        chunk_queue=asyncio.Queue(),
        progress=progress,
    )

    assert cancelled is True
    assert progress.text == "abc"


def test_agent_client_keeps_partial_result_when_stream_raises() -> None:
    from llm_bawt.clients.agent_backend_client import AgentBackendClient
    from llm_bawt.models.message import Message

    usage = {"resident_tokens": 50, "usage_status": "partial"}

    class Backend:
        def stream_raw(self, *_args, **_kwargs):
            yield {"event": "token_usage", "token_usage": usage}
            raise RuntimeError("interrupted")

        def get_last_stream_result(self):
            return SimpleNamespace(usage=usage)

    client = AgentBackendClient.__new__(AgentBackendClient)
    client._with_turn_settings = lambda config, **_kw: config
    client._backend = Backend()
    client._bot_config = {}
    client.last_result = None

    iterator = client.stream_raw([Message(role="user", content="hello")])
    assert next(iterator)["token_usage"] == usage
    try:
        next(iterator)
    except RuntimeError as exc:
        assert str(exc) == "interrupted"
    else:
        raise AssertionError("stream should raise")

    assert client.get_token_usage() == usage


def test_stream_accumulates_only_str_chunks() -> None:
    cancel_event = threading.Event()
    progress = TurnProgress()

    cancelled = consume_stream_chunks(
        iter(["hello", {"event": "tool_call", "name": "search"}, " world"]),
        cancel_event=cancel_event,
        loop=_CapturingLoop(),
        chunk_queue=asyncio.Queue(),
        progress=progress,
    )

    assert cancelled is False
    assert progress.text == "hello world"
