"""A direct bare /new must carry an explicit empty seed to Codex."""
from __future__ import annotations

from threading import Event
from types import SimpleNamespace
from unittest.mock import Mock

from llm_bawt.service.turn_stream_worker import TurnStreamWorker
from llm_bawt.memory.history import Message
from tests.support.turn_context import stream_request, turn_context


def test_direct_reset_forwards_empty_seed_to_agent_client(monkeypatch):
    captured = {}

    def stream_raw(_messages, **kwargs):
        captured.update(kwargs)
        raise RuntimeError("stop after outbound config")

    client = SimpleNamespace(model_definition={"type": "agent_backend"}, stream_raw=stream_raw)
    llm_bawt = SimpleNamespace(
        client=client,
        bot=SimpleNamespace(tts_mode=False, uses_tools=False),
        prepare_messages_for_query=lambda *_args, **_kwargs: [Message(role="user", content="/new")],
        _get_generation_kwargs=lambda: {},
        adapter=None,
    )
    service = SimpleNamespace(
        _turn_log_store=SimpleNamespace(engine=None, get_turn=lambda *_args: None),
        _resolve_turn_token_usage=Mock(return_value=None),
        config=SimpleNamespace(),
    )
    monkeypatch.setattr("llm_bawt.service.tool_changed_files.ToolChangedFilesCoordinator", Mock())
    monkeypatch.setattr("llm_bawt.service.turn_stream_worker.TurnUsageCoordinator", Mock())
    monkeypatch.setattr("llm_bawt.service.turn_stream_worker.put_queue_item_threadsafe", Mock())
    monkeypatch.setattr("llm_bawt.service.turn_stream_worker.TurnStreamFinalizer.finalize", Mock())
    ctx = turn_context(
        svc=service, llm_bawt=llm_bawt, request=stream_request(include_summaries=True, animations=None),
        inject_seed_messages=[], user_prompt="/new", bridge_reset_action="reset_only",
        thread_binding={"thread_session_id": "new-thread"}, terminal_history_session_id="new-thread",
        terminal_follower=Mock(),
    )
    TurnStreamWorker(ctx)._stream_to_queue()
    assert captured["inject_messages"] == []
    assert captured["bridge_reset_action"] == "reset_only"
