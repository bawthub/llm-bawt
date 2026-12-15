"""TASK-3313: @off_loop runs a sync body in a worker thread with the caller's context."""

import asyncio
import contextvars
import threading

from llm_bawt.utils.off_loop import off_loop

_who = contextvars.ContextVar("who", default=None)


def test_off_loop_runs_off_the_loop_thread_and_keeps_context():
    seen = {}

    @off_loop
    def body(x, *, y):
        seen["thread"] = threading.current_thread()
        seen["who"] = _who.get()
        return x + y

    async def main():
        _who.set("caller")
        return await body(1, y=2), threading.current_thread()

    result, loop_thread = asyncio.run(main())
    assert result == 3
    assert seen["thread"] is not loop_thread
    assert seen["who"] == "caller"
    assert asyncio.iscoroutinefunction(body)


def test_storage_session_and_message_methods_run_off_the_loop():
    from llm_bawt.mcp_server.storage import MemoryStorage

    for name in ("add_message", "get_session", "get_active_session", "get_or_create_active_session",
                 "rotate_session", "update_session_metadata", "get_message_by_id",
                 "truncate_message_to_heard", "get_messages_for_summary"):
        fn = getattr(MemoryStorage, name)
        assert asyncio.iscoroutinefunction(fn), name
        assert getattr(fn, "__wrapped__", None) is not None, f"{name} is not @off_loop"
