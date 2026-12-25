"""TASK-3974: a bot's main chat and side chat can reply at once without mixing."""
from __future__ import annotations

from types import SimpleNamespace

from llm_bawt.clients.agent_backend_client import AgentBackendClient
from llm_bawt.service.core import ServiceLLMBawt
from llm_bawt.memory.history import Message
from tests.test_bounded_agent_history import _bawt
from tests.test_instance_cache_local_mode import _make_service

KEY = ("test-model", "fixture", "sample-user", False)


def _service_with(cached):
    cached.memory, cached._db_available = object(), True
    service = _make_service()
    service._llm_bawt_cache[KEY] = cached
    return service


def test_two_turns_never_see_each_others_settings_or_history():
    cached, _ = _bawt()
    service = _service_with(cached)
    main, side = service._get_llm_bawt(*KEY), service._get_llm_bawt(*KEY)

    main._session_id_override, main._tts_mode = "main-session", True
    side._session_id_override, side._tts_mode = "side-session", False
    main.history_manager.messages.append(Message(role="user", content="main only"))
    side.history_manager.messages = [Message(role="user", content="side only")]

    assert (main._session_id_override, main._tts_mode) == ("main-session", True)
    assert [m.content for m in main.history_manager.messages] == ["main only"]
    assert cached.history_manager.messages == []
    assert getattr(cached, "_session_id_override", None) is None
    assert main.client is side.client is cached.client  # direct clients stay warm and shared


def test_an_agents_usage_and_tools_belong_to_the_turn_that_ran_them():
    cached, _ = _bawt()
    client = AgentBackendClient.__new__(AgentBackendClient)
    client.model_alias, client._backend = "m", object()
    client.last_result = SimpleNamespace(text="an earlier turn")
    cached.client = client
    service = _service_with(cached)
    main, side = service._get_llm_bawt(*KEY), service._get_llm_bawt(*KEY)

    assert main.client.last_result is None  # a turn that dies early reports nothing old
    main.client.last_result, side.client.last_result = "main", "side"
    assert (main.client.last_result, side.client.last_result) == ("main", "side")
    assert main.client._backend is client._backend


def test_the_next_turn_rereads_history_a_turn_changed():
    cached, backend = _bawt()
    service = _service_with(cached)
    cached._last_history_load_at = float("inf")  # as warm as it gets
    first = service._get_llm_bawt(*KEY)
    first.invalidate_history_cache()
    backend.calls.clear()
    service._get_llm_bawt(*KEY)._refresh_history_if_stale()
    assert backend.calls


def test_a_new_commands_seed_read_reaches_the_turn_that_follows_once():
    cached, backend = _bawt()
    service = _service_with(cached)
    seeding = service._get_llm_bawt(*KEY)
    window = seeding.history_window()
    seeding.history_manager.messages = [Message(role="user", content="seeded")]
    seeding.keep_seed_history(window)
    seeding.invalidate_history_cache(keep_seed_history=True)

    turn = service._get_llm_bawt(*KEY)
    backend.calls.clear()
    turn._refresh_history_if_stale()
    assert [m.content for m in turn.history_manager.messages] == ["seeded"] and not backend.calls
    assert service._get_llm_bawt(*KEY)._take_seed_history() is False


def test_a_copy_of_a_copy_still_points_at_the_cached_bot():
    cached, _ = _bawt()
    assert isinstance(cached, ServiceLLMBawt)
    assert cached.for_turn().for_turn()._cached is cached
