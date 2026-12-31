"""TASK-4766: the iPhone app asks before anything reaches these companies, so none may be missing."""
from types import SimpleNamespace

import pytest

from llm_bawt.service.jobs import outside_ai as oa
from tests.test_job_model import CLAUDE_BOT, CLOUD_BOT, LOCAL_BOT, World, world  # noqa: F401


@pytest.fixture
def install(world, monkeypatch):  # noqa: F811
    world.connected, world.azure = {}, False
    world.config.resolve_summarization_job = lambda: {"model": None}
    monkeypatch.setattr(oa, "access_path_connections", lambda _c, paths: {
        path: {"provider_id": {"xai-chat": "xai"}.get(path, path), "state": world.connected.get(path, "unconfigured")} for path in paths})
    monkeypatch.setattr("llm_bawt.integrations.credential_integrations.CredentialIntegrations",
                        lambda _c: SimpleNamespace(descriptor=lambda _i: {"configured": world.azure}))
    # Nothing is filled in by itself: each test says what does the jobs.
    monkeypatch.setattr("llm_bawt.service.maintenance_default.ensure_default_maintenance_model", lambda _c: None)
    return world


def listed(install):
    return {row["id"]: (row["bots"], row["uses"]) for row in oa.outside_ai(install.config)}


def test_an_install_with_only_its_own_models_lists_nobody(install):
    install.bots = [LOCAL_BOT]
    install.chosen("tiny@ollama")
    assert listed(install) == {}


def test_each_company_has_its_bots_and_jobs(install):
    install.bots = [CLOUD_BOT, CLAUDE_BOT, LOCAL_BOT]
    install.chosen("haiku@anthropic-api")
    assert listed(install) == {
        "openrouter": (["Pat"], []),
        "anthropic": (["Kit"], ["background jobs such as chat summaries"]),
    }


def test_a_connected_company_is_listed_before_a_bot_uses_it(install):
    install.bots = [LOCAL_BOT]
    install.connected = {"openai-api": "broken", "xai-chat": "ok"}
    install.azure = True
    assert listed(install) == {
        "openai": ([], ["making pictures", "cloud voices"]),
        "xai": ([], ["making pictures and videos", "cloud voices"]),
        "microsoft": ([], ["cloud voices"])}


def test_a_private_bot_is_not_named(install):
    install.private.add("pat")
    assert listed(install)["openrouter"] == ([oa.PRIVATE_BOT], [])


def test_ollamas_cloud_and_a_server_on_the_internet_count(install):
    install.bots = [SimpleNamespace(slug=ref, name=ref, default_model=ref, harness="chat") for ref in ("big@ollama", "own@my-server")]
    assert [(row["id"], row["name"]) for row in oa.outside_ai(install.config)] == [
        ("custom:8.8.8.8", "8.8.8.8"), ("ollama", "Ollama")]


def test_the_speech_services_a_bot_or_everyone_picked_count(install):
    install.bots = [LOCAL_BOT]
    install.store.set_value("bot", "sam", "live_voice_model", "gpt-live")
    install.store.set_value("global", "*", "stt_cleanup_model", "flash@router")
    install.store.set_value("bot", "sam", "narrator_model", "haiku@anthropic-api")
    assert {who: uses for who, (_, uses) in listed(install).items()} == {
        "openai": ["OpenAI Narrator on calls"], "openrouter": ["tidying up what you say"],
        "anthropic": ["Narrator on calls"]}
