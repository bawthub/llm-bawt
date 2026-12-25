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
    from llm_bawt.memory.storage_admin import HistoryAdmin
    from llm_bawt.memory.storage_sessions import SessionStorage

    for name, fn in (("get_session", SessionStorage.get_session),
                     ("get_active_session", SessionStorage.get_active_session),
                     ("rotate_session", SessionStorage.rotate_session),
                     ("update_session_metadata", SessionStorage.update_session_metadata),
                     ("get_message_by_id", HistoryAdmin.get_message_by_id)):
        assert asyncio.iscoroutinefunction(fn), name
        assert getattr(fn, "__wrapped__", None) is not None, f"{name} is not @off_loop"
