"""Real boundary contracts missed by the original outbox service doubles."""
from types import SimpleNamespace
from uuid import UUID



from llm_bawt.service.approval_continuations import _continuation_identity


def test_continuation_message_ids_fit_database_and_preserve_grant_identity():
    row = SimpleNamespace(continuation_id="approval-cont-" + "a" * 32)
    identity = _continuation_identity(row)
    assert identity == _continuation_identity(row)
    assert identity["user_message_id"] != identity["assistant_message_id"]
    for key in ("user_message_id", "assistant_message_id"):
        assert len(identity[key]) == 36
        assert str(UUID(identity[key])) == identity[key]
    assert identity["inter_bot_turn_id"] == "turn-" + row.continuation_id
    assert identity["inter_bot_bridge_request_id"] == "req_delivery_approval_" + row.continuation_id
    other = _continuation_identity(SimpleNamespace(continuation_id="approval-cont-" + "b" * 32))
    assert other["user_message_id"] != identity["user_message_id"]


def test_streaming_client_preserves_grant_bound_request_without_leaking():
    from llm_bawt.clients.agent_backend_client import AgentBackendClient
    from llm_bawt.models.message import Message

    captured = []

    class Backend:
        def stream_raw(self, prompt, config, **kwargs):
            captured.append(dict(config))
            yield "ok"

    agent = AgentBackendClient.__new__(AgentBackendClient)
    agent._with_turn_settings = lambda config, **_kw: config
    agent._bot_config = {"bot_id": "loopy"}
    agent._backend = Backend()
    agent.last_result = None
    identity = _continuation_identity(SimpleNamespace(continuation_id="approval-cont-test"))
    messages = [Message(role="user", content="test")]
    assert list(agent.stream_raw(messages, bridge_request_id=identity["inter_bot_bridge_request_id"])) == ["ok"]
    assert captured[0]["request_id"] == identity["inter_bot_bridge_request_id"]
    list(agent.stream_raw(messages, inactivity_timeout_s=1800.0))
    assert captured[1]["timeout_seconds"] == 1800.0
    list(agent.stream_raw(messages))
    assert not {"request_id", "timeout_seconds"} & captured[2].keys()
    assert not {"request_id", "timeout_seconds"} & agent._bot_config.keys()
