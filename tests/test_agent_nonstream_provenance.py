"""An agent turn reads and writes its history under the bound session's proof only."""
from __future__ import annotations

import asyncio
from contextlib import contextmanager
from unittest.mock import Mock

import pytest

from llm_bawt.bot_access import service as service_codec
from llm_bawt.models.message import Message
from llm_bawt.service.session_lifecycle.execution import NewSessionExecution, PreparedNewSession
from llm_bawt.utils.provider_errors import FailedModelReply
from tests.test_nonstream_turn_execution import _claimed, _isolate, _request, _service

__all__ = ["_isolate"]


@pytest.mark.parametrize("before_verified", [True, False])
@pytest.mark.parametrize("after_verified", [True, False])
def test_owner_provenance_does_not_cross_rotation(monkeypatch, before_verified, after_verified):
    service = _service(Mock(return_value=["answer"]))
    llm = service._get_llm_bawt.return_value
    initial = {"thread_session_id": "before"}
    final = {"thread_session_id": "after"}
    if before_verified:
        initial["_service_owner"] = ("before", "caid", "operator")
    if after_verified:
        final["_service_owner"] = ("after", "caid", "operator")
    service._bind_agent_thread.return_value = initial
    monkeypatch.setattr(NewSessionExecution, "prepare_agent",
                        lambda *a, **kw: PreparedNewSession(None, final, "after"))
    monkeypatch.setattr("llm_bawt.task_turn_context.mint_for_agent_turn",
                        lambda **kw: "proof:" + kw["session_id"])
    observed = []

    def prepare(*a, **kw):
        observed.append(("initial", service_codec._runtime_turn.get()))
        return [Message(role="user", content="do the task")]

    def execute(*a, **kw):
        observed.append(("execute", service_codec._runtime_turn.get()))
        assert kw["task_turn_capability"] == "proof:after"
        return ["answer"]

    llm.prepare_messages_for_query.side_effect = prepare
    llm.client.stream_raw = execute
    service._after_turn_ended.side_effect = lambda **kw: observed.append(("final", service_codec._runtime_turn.get()))
    asyncio.run(service.chat_completion(_claimed(_request())))
    # The rotation is done before the worker starts: only the new session's
    # owner check counts, for the whole turn.
    proof = "proof:after" if after_verified else None
    assert observed == [("initial", proof), ("execute", proof), ("final", proof)]
    assert service_codec._runtime_turn.get() is None


@pytest.mark.parametrize("phase", ["initial", "execute", "final"])
def test_agent_nonstream_failure_clears_all_executor_scopes(monkeypatch, phase):
    service = _service(Mock(return_value=["answer"]))
    llm = service._get_llm_bawt.return_value
    binding = {"thread_session_id": "bound", "_service_owner": ("bound", "caid", "operator")}
    service._bind_agent_thread.return_value = binding
    llm.prepare_messages_for_query.return_value = [Message(role="user", content="do the task")]
    monkeypatch.setattr("llm_bawt.task_turn_context.mint_for_agent_turn", lambda **kw: "proof")
    target = {"initial": llm.prepare_messages_for_query, "execute": llm.client.stream_raw,
              "final": service._after_turn_ended}[phase]
    target.side_effect = RuntimeError("fixture failure")
    exits = []
    original = service_codec.bind_service_turn

    @contextmanager
    def track(capability):
        try:
            with original(capability):
                yield
        finally:
            exits.append((capability, service_codec._runtime_turn.get()))

    monkeypatch.setattr(service_codec, "bind_service_turn", track)
    if phase == "final":  # the model did reply; only the work after it failed
        asyncio.run(service.chat_completion(_claimed(_request())))
    else:
        with pytest.raises(FailedModelReply if phase == "execute" else RuntimeError):
            asyncio.run(service.chat_completion(_claimed(_request())))
    assert exits == [("proof", None)]


def test_mismatched_initial_owner_cannot_mint_early_history_proof(monkeypatch, _isolate):
    service = _service(Mock(return_value=["answer"]))
    llm = service._get_llm_bawt.return_value
    service._bind_agent_thread.return_value = {
        "thread_session_id": "bound", "_service_owner": ("bound", "caid", "other-user")}
    observed = []
    llm.prepare_messages_for_query.side_effect = lambda *a, **kw: observed.append(service_codec._runtime_turn.get()) or []
    service._after_turn_ended.side_effect = lambda **kw: observed.append(service_codec._runtime_turn.get())
    asyncio.run(service.chat_completion(_claimed(_request())))
    assert observed == [None, None]
    assert len(_isolate) == 1  # unchanged backend/task mint only, no early proof
