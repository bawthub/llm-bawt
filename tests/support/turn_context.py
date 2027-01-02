"""The one builder for a streamed turn's context, on the class the app uses."""
from __future__ import annotations

import json
import threading
from dataclasses import fields
from types import SimpleNamespace

from sqlmodel import SQLModel

from llm_bawt.sessions.tool_call_store import ToolCallRecord
from llm_bawt.service.turn_execution import TurnCancel, TurnExecution, turn_executions
from llm_bawt.service.turn_logs import TurnLog, TurnLogStore
from llm_bawt.service.turn_stream_context import TurnProgress, TurnStreamContext
from llm_bawt.service.turn_terminal_follower import TerminalFollower
from llm_bawt.service.turn_terminal_protocol import FollowerLease, TurnTerminalProtocol
from tests.sqlite_support import fast_sqlite_engine

_PROGRESS = {f.name for f in fields(TurnProgress)}


class EditableTurnContext(TurnStreamContext):
    """The real context, except that a test may finish setting it up in steps."""

    __setattr__ = object.__setattr__


def turn_context(**values) -> EditableTurnContext:
    """A turn with plain defaults. Takes any field of the context or its progress."""
    progress = TurnProgress(**{key: values.pop(key) for key in _PROGRESS & values.keys()})
    defaults = dict(
        svc=None, request=None, loop=None, turn_log_id="turn", bot_id="bot", user_id="user",
        model_alias="fixture-model", trigger_message_id=None, assistant_message_id=None,
        is_agent_backend=True, cancel_event=threading.Event(), execution=None,
        terminal_follower=None, redis_sub=None, tool_event_coordinator=None, tts_scrubber=None,
    )
    return EditableTurnContext(progress=progress, **{**defaults, **values})


def replaced_by_newer_message() -> dict:
    """The values of a turn that a newer message to the same chat bot stopped."""
    cancel = TurnCancel()
    cancel.replace()
    return {"cancelled": True, "cancel_event": cancel}


def stream_request(**values):
    """The request fields the stream worker reads, all switched off."""
    return SimpleNamespace(**{**dict(
        client_system_context=None, ha_mode=False, include_summaries=False, tts_mode=False, voice_input=False,
        narrated=False, own_narrator=False, inject_user_prefix=False, session_id=None, animations=[], avatar_visible=False,
        inter_bot_bridge_request_id=None, inter_bot_timeout_seconds=None, head_start_id=None,
    ), **values})


def finalizer_context(store, monkeypatch, *, partial="partial", **values):
    """A turn that has written *partial* and is about to end."""
    svc = SimpleNamespace(config=None, _turn_log_store=store, _resolve_turn_token_usage=lambda *args: {},
                          _extract_agent_backend_tool_calls=lambda **kwargs: [],
                          _after_turn_ended=lambda **kwargs: None)
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize.put_queue_item_threadsafe",
                        lambda loop, queue, value: queue.append(value))
    return turn_context(**{**dict(
        svc=svc, text=partial, started_at=1., finished_at=2., token_usage={}, user_prompt="test",
        bot_id="al", user_id="operator", assistant_message_id="assistant",
        thread_binding={"thread_session_id": "thread"}, chunk_queue=[], done_event=threading.Event(),
    ), **values})


def turn_log_store(path):
    """An empty turn log in a file, so worker threads can use it too."""
    engine = fast_sqlite_engine(path, check_same_thread=False)
    SQLModel.metadata.create_all(engine, tables=[TurnLog.__table__, ToolCallRecord.__table__])
    store = TurnLogStore.on_engine(engine)
    return store


def running_turn(store, turn="A", *, agent=True):
    """Admit *turn* and return the execution that owns it."""
    from tests.support.terminal_turns import insert_turn

    insert_turn(store.engine, id=turn, bot_id="test", user_id="operator", expired_owner=False)
    owner = TurnExecution(turn, threading.Event(), is_agent=agent, store=store)
    turn_executions.register(owner)
    return owner


def lease_worker(ctx, store, owner, monkeypatch, publish):
    """Give *ctx* the lease its admission would hold, and publish each ending it wins to *publish*."""
    row = store.get_turn(owner.turn_id)
    ctx.terminal_follower = TerminalFollower(
        TurnTerminalProtocol(store),
        FollowerLease(row.id, row.follower_owner, row.follower_lease_until, row.assistant_message_id), owner)
    ctx.terminal_history_session_id = row.history_session_id

    def project(protocol, turn_id, subscriber, loop, *, publish_lock=None):
        snapshot = json.loads(store.get_turn(turn_id).terminal_snapshot_json)
        if snapshot["tts_tail"]:
            publish(snapshot["tts_tail"])
        publish(snapshot["completion"])

    monkeypatch.setattr(
        "llm_bawt.service.turn_terminal_finalize.project_execution_terminal_from_worker", project)


def stream_worker(store, monkeypatch, stream, owner):
    """The real worker for *owner*'s admitted turn, reading the backend *stream*.

    Returns the worker, its context, the items a reader would get, and the
    events every open window would get.
    """
    from llm_bawt.service.turn_stream_worker import TurnStreamWorker

    chunks, events = [], []
    ctx = finalizer_context(
        store, monkeypatch, partial="", started_at=0., finished_at=0., token_usage=None,
        turn_log_id=owner.turn_id, bot_id="test", is_agent_backend=owner.is_agent,
        cancel_event=owner.cancel_event, execution=owner, request=stream_request(),
        loop=SimpleNamespace(call_soon_threadsafe=lambda fn, value: fn(value)),
        chunk_queue=SimpleNamespace(put_nowait=chunks.append),
        llm_bawt=SimpleNamespace(
            bot=SimpleNamespace(tts_mode=False, uses_tools=False),
            client=SimpleNamespace(model_definition={"type": "test"}, stream_raw=stream),
            prepare_messages_for_query=lambda *a, **kw: [],
            _get_generation_kwargs=lambda: {},
        ),
    )
    ctx.svc._end_generation = lambda cancel, done, bot: done.set()
    lease_worker(ctx, store, owner, monkeypatch, events.append)
    # To the queue it is given: a late worker of another test ends into its own.
    monkeypatch.setattr("llm_bawt.service.turn_stream_finalize.put_queue_item_threadsafe",
                        lambda loop, queue, value: queue.put_nowait(value))
    monkeypatch.setattr(TurnStreamWorker, "_publish_event_direct", lambda self, event: events.append(event))
    return TurnStreamWorker(ctx), ctx, chunks, events
