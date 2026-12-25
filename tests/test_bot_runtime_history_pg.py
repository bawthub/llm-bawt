"""A bot's last choice per runtime, read back from the change audit (TASK-4152)."""
from __future__ import annotations

import pytest

from llm_bawt.bot_runtime_history import last_choice_by_runtime, runtime_snapshot
from tests.test_bot_tags_pg import rig  # noqa: F401
from tests.test_bot_tag_api_pg import api  # noqa: F401

pytestmark = pytest.mark.integration

BOT = "fixture-runtime"
CHAT = {"agent_backend": None, "harness": "chat", "agent_backend_config": None}
CLAUDE = {"agent_backend": "claude-code", "harness": "claude-code"}


@pytest.fixture
def save(api):  # noqa: F811
    def _save(**fields):
        return api.store.upsert({"slug": BOT, **fields})
    _save.engine = api.store.engine
    return _save


def _endpoints(save, profile):
    return {runtime: choice["endpoint_id"]
            for runtime, choice in last_choice_by_runtime(save.engine, profile).items()}


def test_switching_away_and_back_remembers_each_runtimes_own_choice(save):
    save(**CHAT, endpoint_id=1, uses_tools=False)
    save(**CHAT, endpoint_id=2)
    # Same endpoint on both runtimes, then a model change within the agent.
    save(**CLAUDE, endpoint_id=2, agent_backend_config={})
    agent = save(endpoint_id=3, agent_backend_config={
        "effort": "low", "session_key": "live", "session_model": "m"})
    assert _endpoints(save, agent) == {"claude-code": 3, "chat": 2}

    chat = save(**CHAT, endpoint_id=4, uses_tools=True)
    choices = last_choice_by_runtime(save.engine, chat)
    assert choices["chat"]["endpoint_id"] == 4
    assert choices["claude-code"]["endpoint_id"] == 3
    assert choices["claude-code"]["agent_backend_config"] == {"effort": "low"}, "a switch starts a new session"
    assert choices["claude-code"]["uses_tools"] is False
    assert runtime_snapshot(save.engine, chat)["agent_backend"] is None


def test_a_fallback_the_profile_would_refuse_is_not_offered_again(save):
    """A choice is sent back whole on a switch, so an old bad fallback blocked it (TASK-4168)."""
    save(**CHAT, endpoint_id=1, secondary_endpoint_id=3)
    save(**CLAUDE, endpoint_id=3, secondary_endpoint_id=3)
    choices = last_choice_by_runtime(save.engine, save(**CLAUDE, description="changed"))
    assert {runtime: c["secondary_endpoint_id"] for runtime, c in choices.items()} == {
        "chat": None, "claude-code": None}
    kept = save(**CLAUDE, endpoint_id=3, secondary_endpoint_id=4)
    assert last_choice_by_runtime(save.engine, kept)["claude-code"]["secondary_endpoint_id"] == 4


def test_a_bot_that_never_switched_has_only_its_current_runtime(save):
    assert _endpoints(save, save(**CHAT, endpoint_id=1)) == {"chat": 1}


def test_the_editor_gets_it_on_the_read_and_in_the_change_event(api):  # noqa: F811
    api.store.upsert({"slug": BOT, "name": "Sample", "system_prompt": "Hi", **CHAT, "endpoint_id": 1})
    api.store.upsert({"slug": BOT, **CLAUDE, "endpoint_id": 3})
    read = api.client.get(f"/v1/bots/{BOT}/profile").json()["last_choice_by_runtime"]
    assert {runtime: choice["endpoint_id"] for runtime, choice in read.items()} == {"chat": 1, "claude-code": 3}
    api.patch(BOT, description="changed")
    assert api.runtimes[-1]["endpoint_id"] == 3
    assert api.runtimes[-1]["last_choice_by_runtime"] == read
