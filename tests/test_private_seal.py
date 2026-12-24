"""TASK-3002: private agent commands never reach Redis in plaintext."""

import pytest

from agent_bridge import private_seal as ps


@pytest.fixture
def keyfile(tmp_path, monkeypatch):
    path = tmp_path / "api-key"
    path.write_text("bridge-key\n")
    monkeypatch.setenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", str(path))
    return path


def test_seal_keeps_only_routing_fields_clear_and_round_trips(keyfile):
    fields = {"action": "chat.send", "request_id": "r1", "session_key": "dash:u",
              "private_session": "p1", "message": "my secret", "system_prompt": "sp"}
    sealed = ps.seal(fields, ps.app_key())
    assert "my secret" not in str(sealed) and "sp" not in sealed.values()
    assert set(sealed) == {"action", "request_id", "session_key", "private_session", ps.FIELD}
    ps.unseal_in_place(sealed, ps.bridge_key())
    assert sealed == fields


def test_a_tampered_or_rebound_command_does_not_open(keyfile):
    sealed = ps.seal({"request_id": "r1", "message": "x"}, ps.app_key())
    sealed["request_id"] = "r2"
    with pytest.raises(Exception):
        ps.unseal_in_place(sealed, ps.bridge_key())


def test_no_key_refuses_instead_of_sending_plaintext(tmp_path, monkeypatch):
    monkeypatch.setenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", str(tmp_path / "missing"))
    with pytest.raises(ps.SealUnavailable):
        ps.app_key()


def test_ordinary_commands_are_untouched():
    fields = {"action": "chat.send", "message": "hi"}
    ps.unseal_in_place(fields)
    assert fields == {"action": "chat.send", "message": "hi"}


def test_each_bridge_gets_a_key_it_can_open(tmp_path, monkeypatch):
    monkeypatch.delenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE", raising=False)
    monkeypatch.delenv("LLM_BAWT_API_KEY_FILE", raising=False)
    agent, local = tmp_path / "agent", tmp_path / "local"
    agent.write_text("agent-key")
    local.write_text("local-key")
    monkeypatch.setattr(ps, "APP_KEY_FILE", str(agent))
    monkeypatch.setattr(ps, "APP_KEY_FILES", {"local": str(local)})
    for backend, mounted in (("claude-code", agent), ("codex", agent), ("local", local)):
        sealed = ps.seal({"request_id": "r1", "message": "x"}, ps.app_key(backend))
        monkeypatch.setattr(ps, "BRIDGE_KEY_FILE", str(mounted))
        ps.unseal_in_place(sealed)
        assert sealed["message"] == "x"


def test_a_private_answer_reaches_the_bridge_and_never_the_stream(keyfile, monkeypatch):
    """TASK-4030: sealed on the shared stream, deleted once read, opened for the handler."""
    import asyncio
    from types import SimpleNamespace

    import fakeredis

    from agent_bridge.bridge_shell import BridgeShell
    from agent_bridge.publisher import COMMANDS_STREAM
    from agent_bridge.subscriber import RedisSubscriber

    async def answer(*, private, key_ok=True):
        redis = fakeredis.FakeAsyncRedis(decode_responses=True)
        sub = RedisSubscriber.__new__(RedisSubscriber)
        sub._pub_redis = redis
        await sub.send_tool_result("bot:user", "tu_1", "my secret", backend="claude-code",
                                   answers={"which": "my secret"}, private=private)
        (msg_id, fields), = await redis.xrange(COMMANDS_STREAM)
        assert ("my secret" in str(fields)) is not private
        if not key_ok:
            keyfile.write_text("another-key")
        got, acked = [], []

        async def handle(fields, msg_id, redis):
            got.append(fields)

        async def ack(redis, msg_id):
            acked.append(msg_id)

        bridge = SimpleNamespace(PRIVATE_HOME=None, _house_slot=None, _backend_name="claude-code", _ack=ack,
                                 _command_handlers=lambda: {"chat.tool_result": handle})
        await BridgeShell._dispatch_command(bridge, dict(fields), msg_id, redis)
        await asyncio.sleep(0)
        return got, acked, await redis.xlen(COMMANDS_STREAM)

    for private in (True, False):
        (fields,), acked, left = asyncio.run(answer(private=private))
        assert fields["result"] == "my secret" and fields["tool_use_id"] == "tu_1"
        assert "my secret" in fields["answers_json"] and acked == []
        assert left == (0 if private else 1)
    got, acked, left = asyncio.run(answer(private=True, key_ok=False))
    assert got == [] and len(acked) == 1 and left == 0
