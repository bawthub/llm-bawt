"""The serving loop stays runnable while each observed offender is held."""

import asyncio
import threading
from types import SimpleNamespace

import pytest
from fastapi import FastAPI

from llm_bawt.service import (
    api,
    chat_nonstream,
    chat_streaming,
    stream_execution_selection,
)
from llm_bawt.service.inter_bot_dispatcher import InterBotDeliveryDispatcher
from llm_bawt.service.schemas import ChatCompletionRequest


class _Done(Exception):
    pass


async def _while_blocked(start, *, complete=lambda: None):
    loop = asyncio.get_running_loop()
    entered = asyncio.Event()
    release = threading.Event()
    ran = []

    def blocking(*args, **kwargs):
        ran.append(threading.get_ident())
        loop.call_soon_threadsafe(entered.set)
        assert release.wait(5), "blocking work kept the serving loop from running"
        return complete()

    work = asyncio.create_task(start(blocking))
    try:
        await asyncio.wait_for(entered.wait(), 5)
        assert len(ran) == 1
        assert ran[0] != threading.get_ident()
        assert not work.done(), "the loop did not run while the worker was held"
    finally:
        release.set()
        await work


@pytest.mark.parametrize("stream", [True, False])
def test_chat_lazy_history_initialization_keeps_loop_runnable(monkeypatch, stream):
    class Chat(chat_streaming.ChatStreamingMixin, chat_nonstream.ChatNonStreamMixin):
        config = SimpleNamespace(DEFAULT_USER="fixture-user")
        _default_bot = "fixture-bot"
        _turn_log_store = None

        def _resolve_request_model(self, *_):
            return "fixture-model", []

    monkeypatch.setattr(chat_nonstream, "validate_inter_bot_claim", lambda *_: None)
    monkeypatch.setattr(chat_streaming, "validate_inter_bot_claim", lambda *_: None)
    monkeypatch.setattr(stream_execution_selection, "select_stream_execution",
                        lambda *_: ("fixture-model", [], None, None))

    async def start(blocking):
        svc = Chat()
        svc._get_llm_bawt = blocking
        req = ChatCompletionRequest(model="fixture-model", messages=[{"role": "user", "content": "hello"}])
        if stream:
            events = [item async for item in svc.chat_completion_stream(req)]
            assert events
        else:
            with pytest.raises(_Done):
                await svc.chat_completion(req)

    def stop_after_lookup():
        raise _Done

    asyncio.run(_while_blocked(start, complete=stop_after_lookup))


@pytest.mark.parametrize("stream", [True, False])
def test_inter_bot_claim_validation_keeps_loop_runnable(monkeypatch, stream):
    """TASK-2802: claim validation (sync MCP get_session, DB reads) runs off the loop."""
    class Chat(chat_streaming.ChatStreamingMixin, chat_nonstream.ChatNonStreamMixin):
        config = SimpleNamespace(DEFAULT_USER="fixture-user")
        _default_bot = "fixture-bot"
        _turn_log_store = None

    async def start(blocking):
        monkeypatch.setattr(chat_nonstream, "validate_inter_bot_claim", lambda *_: blocking())
        monkeypatch.setattr(chat_streaming, "validate_inter_bot_claim", lambda *_: blocking())
        req = ChatCompletionRequest(model="fixture-model", messages=[{"role": "user", "content": "hello"}])
        with pytest.raises(_Done):
            if stream:
                async for _ in Chat()._chat_completion_stream(req, terminal_scope=None):
                    pass
            else:
                await Chat()._chat_completion(req, terminal_scope=None)

    def stop_after_claim():
        raise _Done

    asyncio.run(_while_blocked(start, complete=stop_after_claim))


def test_delivery_renewal_commit_keeps_loop_runnable():
    async def start(blocking):
        def renew(delivery_id, claim_token):
            assert (delivery_id, claim_token) == ("delivery", "current-token")
            return blocking()

        dispatcher = SimpleNamespace(LEASE_RENEW_INTERVAL_SECONDS=0, store=SimpleNamespace(renew_lease=renew))
        await InterBotDeliveryDispatcher._heartbeat(dispatcher, "delivery", "current-token")

    # False means the token no longer owns the row; stop instead of retrying.
    asyncio.run(_while_blocked(start, complete=lambda: False))


def test_startup_warms_openapi_in_worker_before_other_initialization(monkeypatch):
    app = FastAPI(lifespan=api.lifespan)

    @app.get("/fixture")
    def route():
        return {"ok": True}

    original = app.openapi

    def stop_after_cache():
        assert app.openapi_schema and "/fixture" in app.openapi_schema["paths"]
        raise _Done

    monkeypatch.setattr(api, "Config", stop_after_cache)

    async def start(blocking):
        def schema():
            blocking()
            return original()

        monkeypatch.setattr(app, "openapi", schema)
        with pytest.raises(_Done):
            async with app.router.lifespan_context(app):
                pytest.fail("startup should stop before any service mutation")
        assert original() is app.openapi_schema

    asyncio.run(_while_blocked(start))


def test_new_session_outbox_drain_keeps_loop_runnable():
    from llm_bawt.service.session_lifecycle.outbox import NewSessionOutbox

    async def start(blocking):
        outbox = NewSessionOutbox.__new__(NewSessionOutbox)
        outbox.engine = object()
        outbox._pending = blocking
        assert await outbox.drain(object()) == 0

    asyncio.run(_while_blocked(start, complete=lambda: []))


def test_cancel_before_follower_assigned_still_closes_it(monkeypatch):
    """TASK-2672: a cancel during the offloaded admission waits for the follower."""
    import time
    from datetime import datetime, timezone

    import llm_bawt.service.turn_terminal_follower as tf
    from llm_bawt.service.owned_thread import finish_in_thread
    from llm_bawt.service.turn_execution import turn_executions
    from llm_bawt.service.turn_terminal_protocol import FollowerLease

    class Proto:
        def __init__(self, store):
            pass

        def renew(self, lease):
            return lease

        def commit(self, lease, **kw):
            pass

    real_execution = tf.TurnExecution

    def slow_execution(*args, **kwargs):
        time.sleep(0.2)  # busy executor before the scope assigns its follower
        return real_execution(*args, **kwargs)

    monkeypatch.setattr(tf, "TurnTerminalProtocol", Proto)
    monkeypatch.setattr(tf, "RENEW_SECONDS", 0.05)
    monkeypatch.setattr(tf, "TurnExecution", slow_execution)

    class Store:
        def abandon_open_legacy_turn(self, turn_id):
            pass

    async def main():
        scope = tf.TerminalFollowerScope(Store())
        closed = []
        lease = FollowerLease("turn-race", "tok", datetime.now(timezone.utc))

        async def outer():  # mirrors chat_completion_stream setup + cleanup
            try:
                _, cancelled = await finish_in_thread(
                    scope.admitted, lease, turn_id="turn-race",
                    cancel_event=threading.Event(), is_agent=True,
                    on_close=lambda: closed.append(1),
                )
                if cancelled:
                    raise asyncio.CancelledError()
            except asyncio.CancelledError:
                await finish_in_thread(scope.abandon_unlaunched)
                raise
            finally:
                scope.close_if_unlaunched()

        task = asyncio.create_task(outer())
        await asyncio.sleep(0.02)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        follower = scope.follower
        assert follower is not None
        follower._thread.join(2)
        assert closed == [1]
        assert not follower._thread.is_alive()
        assert turn_executions.get("turn-race") is None

    asyncio.run(main())
