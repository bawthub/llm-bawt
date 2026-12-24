"""The ``run.status`` probe, without a database.

Only a v1 reply from the bridge the turn was published to is an answer. No
recorded backend, no transport, a timeout or a reply from another backend all
prove nothing.
"""
from __future__ import annotations

import asyncio

import pytest

from agent_bridge.run_status import RunState
from llm_bawt.service.recovery.run_probe import BridgeRunProbe


class _Subscriber:
    def __init__(self, reply=None, *, raises: Exception | None = None):
        self.reply, self.raises, self.calls = reply, raises, []

    async def send_rpc(self, method, params, request_id, *, timeout_s, backend):
        self.calls.append({"method": method, "params": params, "timeout_s": timeout_s, "backend": backend})
        if self.raises is not None:
            raise self.raises
        return self.reply


def _v1(state: str, *, backend: str = "claude-code") -> dict:
    return {"backend": backend, "boot_id": "boot-9", "request_id": "req-1", "state": state, "detail": ""}


def _status(subscriber, backend="claude-code"):
    return asyncio.run(BridgeRunProbe(lambda: subscriber, timeout_seconds=7.0).status(
        backend=backend, session_key="snark:operator", request_id="req-1"))


@pytest.mark.parametrize("state", ["not_found", "preflight", "queued", "running", "stopping", "tombstoned", "error"])
def test_the_recorded_backends_reply_is_returned_as_is(state):
    subscriber = _Subscriber(_v1(state))
    reply = _status(subscriber)
    assert (str(getattr(reply.state, "value", reply.state)), reply.backend, reply.boot_id) == (
        state, "claude-code", "boot-9")
    assert subscriber.calls == [{"method": "run.status", "timeout_s": 7.0, "backend": "claude-code",
                                 "params": {"sessionKey": "snark:operator", "requestId": "req-1"}}]


@pytest.mark.parametrize("subscriber", [
    _Subscriber(raises=TimeoutError("RPC run.status timed out")),
    _Subscriber(raises=ConnectionError("redis down")),
    _Subscriber(_v1("not_found", backend="codex")),
    _Subscriber({"backend": "claude-code", "state": "not_found"}),
    None,
], ids=["timeout", "transport_error", "other_backend", "partial_reply", "no_subscriber"])
def test_no_answer_or_a_bad_answer_never_reads_as_absent(subscriber):
    assert _status(subscriber) is None


def test_a_bridge_that_predates_the_rpc_never_reads_as_absent():
    reply = _status(_Subscriber({"ok": False, "error": "unknown method: run.status"}))
    assert reply.state is RunState.UNSUPPORTED


def test_a_turn_without_a_recorded_backend_is_never_asked():
    subscriber = _Subscriber(_v1("not_found"))
    assert _status(subscriber, backend=None) is None and subscriber.calls == []
