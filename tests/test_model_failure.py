"""TASK-3843: a turn whose model didn't answer says so in plain words."""
from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import Mock

import httpx
import pytest

from llm_bawt.delivery.failure import failure_code
from llm_bawt.service import model_failure as mf
from llm_bawt.service.turn_stream_finalize import turn_failure_suffix

GATEWAY = ("claude-code error: HTTP 500: API Error: 500 Proxy retry budget exhausted. This is a server-side issue. "
           "If it persists, check your inference gateway (127.0.0.1:40355).")
SILENT = "bridge run req_delivery_1 produced no event for 600s"
OLLAMA = {"access_vendor": "local", "access_path": "ollama-anthropic", "engine_kind": None,
          "base_url": "http://models.example:11434", "upstream_model_id": "sample-8b"}
CLOUD = {"access_vendor": "sample", "access_path": "sample-chat", "engine_kind": None,
         "base_url": "https://api.example/v1", "upstream_model_id": "sample-large"}


@pytest.fixture
def server(monkeypatch):
    """The Ollama server's address, and whether it answers."""
    state = {"root": "http://models.example:11434", "up": True}
    monkeypatch.setattr("llm_bawt.providers.ollama.access_server",
                        lambda _config, _key: (state["root"], {}))

    def get(url, **_kwargs):
        if not state["up"]:
            raise httpx.ConnectError("refused")
        return httpx.Response(200)

    monkeypatch.setattr(mf.httpx, "get", get)
    return state


@pytest.mark.parametrize("error", [GATEWAY, SILENT, "Connection error."])
def test_a_stopped_server_is_named_with_what_to_do(server, error):
    server["up"] = False
    failure = mf.classify(None, OLLAMA, "Rook", error)
    assert failure.title == mf.OFFLINE and failure.needs_user
    assert failure.message == ("Rook's model (Ollama at http://models.example:11434) isn't answering. Start Ollama, "
                               "or pick another model, then send your message again.")
    assert failure_code(failure.message) == "model_offline"
    # A blocked task has no message to resend.
    assert failure.task_message.endswith(
        "or pick another model, then change this task's status to In Progress so its bot starts again.")


def test_ollama_on_the_same_machine_reads_as_this_computer(server):
    server.update(up=False, root="http://host.docker.internal:11434")
    assert "(Ollama on this computer)" in mf.classify(None, OLLAMA, "Rook", GATEWAY).message


def test_other_self_hosted_servers_are_covered(server):
    server["up"] = False
    route = {**OLLAMA, "access_vendor": "custom", "access_path": "openai-compatible"}
    failure = mf.classify(None, route, "Rook", "Connection error.")
    assert failure.title == mf.OFFLINE and "Start the model server" in failure.message


def test_a_server_that_is_up_but_silent_is_too_slow(server):
    failure = mf.classify(None, OLLAMA, "Rook", SILENT)
    assert failure.title == mf.TOO_SLOW and failure.needs_user
    assert "(sample-8b) didn't answer for 10 minutes" in failure.message
    assert "send your message" not in failure.task_message
    assert mf.classify(None, OLLAMA, "Rook", "some tool broke") is None


def test_a_model_that_stopped_on_a_running_server_blames_memory(server):
    """TASK-4876: the system ended the model to free memory; the server itself stayed up."""
    failure = mf.classify(None, OLLAMA, "Rook", GATEWAY)
    assert failure.title == mf.OFFLINE and failure.needs_user
    assert failure.message == (
        "Rook's model (sample-8b) didn't answer. The computer running it may have run out of memory. "
        "Close other programs on that computer or pick a smaller model, then send your message again.")
    assert failure_code(failure.message) == "model_no_answer"
    assert mf.failure_in(turn_failure_suffix("", GATEWAY, failure)) == failure
    # Ollama's cloud models don't use this computer's memory.
    cloud = {**OLLAMA, "upstream_model_id": "sample-large:cloud"}
    assert mf.classify(None, cloud, "Rook", GATEWAY).title == mf.UNAVAILABLE


def test_a_chat_too_long_to_shorten_does_not_blame_speed(server):
    """TASK-4641: the model was still summarizing the old chat, not answering."""
    failure = mf.classify(None, OLLAMA, "Rook", SILENT, compacting=True)
    assert failure.title == mf.NO_ROOM and "too long for it. Start a new chat" in failure.message
    assert "slow" not in failure.message and "faster" not in failure.message
    server["up"] = False
    assert mf.classify(None, OLLAMA, "Rook", SILENT, compacting=True).title == mf.OFFLINE


def test_a_turn_stopped_while_its_tool_ran_does_not_blame_the_model(server):
    """TASK-4458: the bot's time limit ended a long command; the model had answered."""
    silent = "bridge run req_1 produced no event for 20s [bridge abort: tombstoned]"
    assert mf.classify(None, CLOUD, "Rook", silent, tool_running=True) is None
    assert mf.classify(None, OLLAMA, "Rook", silent, tool_running=True) is None
    saved = turn_failure_suffix("", silent)
    assert "Turn failed** — Nothing new happened for 20 seconds, so this reply was stopped.\n" in saved
    # Still the model's fault when no tool was running, and a real provider error always is.
    assert "didn't answer for 20 seconds" in mf.classify(None, CLOUD, "Rook", silent).message
    assert mf.classify(None, CLOUD, "Rook", GATEWAY, tool_running=True).title == mf.UNAVAILABLE


def test_a_provider_fault_is_temporary_and_not_the_users_to_fix(server):
    failure = mf.classify(None, CLOUD, "Rook", GATEWAY)
    assert failure.title == mf.UNAVAILABLE and not failure.needs_user
    assert "gateway" not in failure.message
    assert mf.classify(None, CLOUD, "Rook", "some tool broke") is None


@pytest.mark.parametrize("error", [
    "[credential_expired:codex] sign in again", "claude-code error: HTTP 429: You've hit your weekly limit"])
def test_errors_that_already_explain_themselves_are_left_alone(server, error):
    server["up"] = False
    assert mf.classify(None, OLLAMA, "Rook", error) is None


@pytest.mark.parametrize("partial", ["", "Half a reply."])
def test_the_saved_reply_carries_the_message_and_reads_back(server, partial):
    server["up"] = False
    failure = mf.classify(None, OLLAMA, "Rook", GATEWAY)
    saved = partial + turn_failure_suffix(partial, f"{GATEWAY} [bridge abort: tombstoned]", failure)
    assert mf.failure_in(saved) == failure
    assert "bridge" not in saved and "Turn failed" not in saved
    assert mf.failure_in("I fixed the Model not answering message.") is None
    assert mf.failure_in(None) is None


def test_bridge_detail_never_reaches_chat():
    suffix = turn_failure_suffix("", "some tool broke [bridge abort: cancelled]")
    assert "some tool broke\n" in suffix and "bridge abort" not in suffix


def test_explaining_never_raises(monkeypatch):
    assert mf.explain(SimpleNamespace(), GATEWAY) is None
    monkeypatch.setattr("llm_bawt.bots.BotManager", Mock(side_effect=RuntimeError("no database")))
    assert mf.explain_recovered(None, "sample", None, GATEWAY) is None


def test_a_recovered_turn_is_explained_from_its_bot_and_model(server, monkeypatch):
    """TASK-4877: no worker is left, only the turn's row."""
    server["up"] = False
    bot = SimpleNamespace(name="Rook", harness="claude-code", endpoint_id=None)
    monkeypatch.setattr("llm_bawt.bots.BotManager", lambda _config: SimpleNamespace(get_bot=lambda _slug: bot))
    config = SimpleNamespace(resolve_model=lambda ref, **_kw: OLLAMA if ref == "sample@ollama" else {})
    assert mf.explain_recovered(config, "rook", "sample@ollama", GATEWAY) == mf.classify(None, OLLAMA, "Rook", GATEWAY)


@pytest.mark.parametrize("error", [
    "claude-code error: Prompt is too long",
    "claude-code error: upstream API: API Error: 400 context_length_exceeded",
])
def test_a_prompt_the_model_cannot_hold_is_explained(error):
    from llm_bawt.service.model_failure import NO_ROOM, classify, failure_in

    failure = classify(None, {"upstream_model_id": "granite4.1:3b"}, "Rook", error)
    assert failure.title == NO_ROOM
    assert "claude-code" not in failure.message and "granite4.1:3b" in failure.message


def test_a_shown_error_leaves_out_what_only_the_log_needs():
    from llm_bawt.service.model_failure import shown_error

    assert shown_error("claude-code error: Something broke [bridge abort: tombstoned session]") == "Something broke"
    assert shown_error("Turn failed: codex error: no") == "Turn failed: no"
