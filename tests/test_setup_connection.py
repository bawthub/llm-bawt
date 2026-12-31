"""Setup picks one model per connection and proves it answers (TASK-4077)."""
from __future__ import annotations

import uuid
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llm_bawt.agent_backends.bridge_command import route_config
from llm_bawt.agent_backends.bridge_run_events import AgentTurnError
from llm_bawt.memory.model_catalog_migration import STANDARD_ACCESS_PATHS
from llm_bawt.model_catalog import AccessPath
from llm_bawt.service import setup_connection as sc
from llm_bawt.service.model_discovery import ModelDiscoveryError
from llm_bawt.service.backend_harness import harness_for_agent_backend
from llm_bawt.service.setup_models import CONNECTIONS, GB, display_name, recommend


def rows(*ids, **facts):
    return {i: {"id": i, **facts.get(i, {})} for i in ids}


def picked(provider, listed, facts=None):
    return [p.model_id for p in recommend(CONNECTIONS[provider], listed, facts)]


@pytest.mark.parametrize("provider", sorted(CONNECTIONS))
def test_every_connection_uses_a_route_a_bot_can_run_on(provider):
    connection = CONNECTIONS[provider]
    seed = next(s for s in STANDARD_ACCESS_PATHS if s.key == connection.access_key)
    path = AccessPath(id=1, key=seed.key, vendor=seed.vendor, protocol=seed.protocol,
                      base_url=seed.base_url, auth_mechanism=seed.auth_mechanism)
    assert harness_for_agent_backend("claude-code", path)
    assert connection.vendor == seed.vendor


@pytest.mark.parametrize("provider, listed, expected", [
    ("claude", ["claude-opus-5", "claude-opus-5-6", "claude-opus-5-6[1m]", "claude-fable-5-2", "claude-sonnet-5-6"],
     ["claude-opus-5-6", "claude-sonnet-5-6"]),
    ("anthropic-api", ["claude-opus-5-6", "claude-sonnet-5-6", "claude-sonnet-5"],
     ["claude-sonnet-5-6", "claude-opus-5-6"]),
    ("codex", ["gpt-6.3-astra", "gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-sol", "gpt-6-luna"],
     ["gpt-6.3-astra", "gpt-6.2-sol"]),
    ("openai-api", ["gpt-live-1.2", "gpt-6.3-astra-healthcare", "gpt-6.3-astra", "gpt-image-2.6-flare", "gpt-6.2-sol"],
     ["gpt-6.3-astra", "gpt-6.2-sol"]),
    ("openrouter", ["deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v4.1-flash", "deepseek/deepseek-v4.1-flash:free",
                    "deepseek/deepseek-v4-flash", "anthropic/claude-sonnet-5.6", "anthropic/claude-sonnet-5.6:batch"],
     ["deepseek/deepseek-v4.1-flash", "anthropic/claude-sonnet-5.6"]),
    ("moonshot", ["kimi-k3", "kimi-k3.1-pro", "moonshot-v1-8k-vision-preview"], ["kimi-k3.1-pro"]),
    ("zai", ["glm-5.4", "glm-5.3", "glm-5.3-flash", "glm-5.3-flashx-legal"], ["glm-5.4", "glm-5.3-flash"]),
    # A renamed family still gets the newest chat model, never an image or voice one.
    ("codex", ["gpt-9-nova", "gpt-image-9.5"], ["gpt-9-nova"]),
    ("openai-api", ["gpt-image-9", "gpt-realtime-2"], []),
])
def test_the_newest_of_the_right_family_is_picked(provider, listed, expected):
    assert picked(provider, rows(*listed)) == expected


@pytest.mark.parametrize("provider", sorted(CONNECTIONS))
@pytest.mark.parametrize("twin", [None, (20, "ollama")])
def test_a_companion_chats_over_the_connection_setup_chose_unless_only_agents_can(monkeypatch, provider, twin):
    seed = next(s for s in STANDARD_ACCESS_PATHS if s.key == CONNECTIONS[provider].access_key)
    path = AccessPath(id=1, key=seed.key, vendor=seed.vendor, protocol=seed.protocol,
                      base_url=seed.base_url, auth_mechanism=seed.auth_mechanism)
    model = SimpleNamespace(key="m", display_name="M", default_context_window=1000)
    config = SimpleNamespace(ensure_model_catalog=lambda: SimpleNamespace(
        endpoints=lambda: [SimpleNamespace(id=7, access_path=path, model=model)]))
    register = MagicMock(return_value={"endpoint_id": 30})
    monkeypatch.setattr("llm_bawt.seeding.engine.TenantSeeder", lambda _c: SimpleNamespace(register_model=register))
    monkeypatch.setattr("llm_bawt.utils.db.get_shared_engine", MagicMock())
    monkeypatch.setattr("llm_bawt.service.ollama.routes.twin_of", lambda _conn, _id: twin if provider == "ollama" else None)
    monkeypatch.setattr(sc, "_reload_catalog", lambda _c: None)
    agents_only = {"claude", "claude-setup-token", "codex", "chatgpt-app", "openai-api"}
    expected = (None if provider in agents_only else 30 if provider == "xai"
                else 20 if provider == "ollama" and twin else 7)
    assert sc.chat_endpoint(config, 7) == expected
    if provider == "xai":
        assert register.call_args.kwargs["access_path_key"] == "xai-chat"
    with pytest.raises(sc.UnknownChoice):
        sc.chat_endpoint(config, 8)


def test_a_list_with_prices_offers_its_cheapest_as_the_alternative():
    listed = rows("grok-4.7", "grok-4.6", "grok-4.20-0309-non-reasoning", "grok-4.3", **{
        "grok-4.7": {"text_price": 80000}, "grok-4.6": {"text_price": 80000},
        "grok-4.20-0309-non-reasoning": {"text_price": 37500}, "grok-4.3": {"text_price": 37500}})
    assert picked("xai", listed) == ["grok-4.7", "grok-4.20-0309-non-reasoning"]


def test_a_local_pick_fits_the_graphics_card_and_can_use_tools():
    listed = {name: {"id": name, "size_bytes": size * GB, "tools": tools} for name, size, tools in (
        ("small", 4, True), ("middle", 9, True), ("large", 40, True), ("no-tools", 12, False))}
    listed["cloud"] = {"id": "cloud", "tools": True, "remote": True}
    card = {"graphics_usable": True, "graphics_memory_gb": 16, "memory_gb": 128}
    assert picked("ollama", listed, card) == ["middle", "small"]
    # A card the containers can't use doesn't count; half the memory does.
    assert picked("ollama", listed, {**card, "graphics_usable": False}) == ["large", "middle"]
    assert picked("ollama", listed, {}) == ["small", "middle"]
    assert picked("ollama", {}, card) == []


@pytest.mark.parametrize("model_id, description, expected", [
    ("claude-opus-5-6", "Claude Opus 5.6 · 1M context", "Claude Opus 5.6"),
    ("claude-opus-5-6", "", "Claude Opus 5.6"),
    ("gpt-6.3-astra", "Our most capable and intuitive model.", "GPT 6.3 Astra"),
    ("openai/gpt-6.3-astra", "OpenAI: GPT-6.3 Astra", "GPT 6.3 Astra"),
    ("deepseek/deepseek-v4.1-flash", "DeepSeek: DeepSeek V4.1 Flash", "DeepSeek V4.1 Flash"),
    ("grok-4.20-0309-non-reasoning", "", "Grok 4.20 Non Reasoning"),
    ("glm-5.4", "", "GLM 5.4"),
])
def test_models_have_readable_names(model_id, description, expected):
    assert display_name(model_id, {"description": description}) == expected


def test_route_config_carries_only_what_the_catalog_set():
    assert route_config({"endpoint_id": 3, "access_path_provider": "openrouter"}) == {"endpoint_id": 3}
    assert route_config({
        "endpoint_id": 3, "harness": "claude-proxy", "access_path": "ollama-anthropic",
        "access_path_provider": "local", "base_url": "http://host:11434", "responses_transport": " HTTP ",
        "responses_strict_tools": "yes", "responses_apply_patch": True,
    }) == {"endpoint_id": 3, "harness": "claude-proxy", "access_path": "ollama-anthropic",
           "access_path_provider": "local", "base_url": "http://host:11434", "responses_transport": "http",
           "responses_apply_patch": "freeform"}


@pytest.fixture
def env(monkeypatch):
    listed = rows("deepseek/deepseek-v4.1-flash", "anthropic/claude-sonnet-5.6", "x/other")
    stored: dict = {}
    reply = MagicMock()
    store = SimpleNamespace(set_value=lambda *a: stored.__setitem__(a[2], a[3]), get_value=lambda *a, **_: stored.get(a[2]))
    monkeypatch.setattr(sc, "_listed", lambda *_a: listed)
    monkeypatch.setattr(sc, "_register", lambda _c, _conn, row: list(listed).index(row["id"]) + 10)
    monkeypatch.setattr(sc, "test_reply", reply)
    monkeypatch.setattr(sc, "_small_jobs", lambda _c: True)
    monkeypatch.setattr(sc.first_run, "install_facts", lambda _c: {})
    monkeypatch.setattr(sc, "get_runtime_settings_store", lambda _c: store)
    return SimpleNamespace(listed=listed, stored=stored, reply=reply)


def check(provider, check_id=None, **pick):
    return sc.check(None, provider, check_id=check_id or uuid.uuid4().hex, **pick)


def test_a_connection_is_ready_only_after_a_reply_and_the_choice_is_kept(env):
    result = check("openrouter")
    assert (result["status"], result["endpoint_id"], result["model_count"]) == ("ready", 10, 3)
    assert [o["name"] for o in result["options"]] == ["DeepSeek V4.1 Flash", "Claude Sonnet 5.6"]
    env.reply.assert_called_once_with(None, 10, local=False)
    assert sc.chosen_endpoint_id(None) == 10
    assert check("openrouter", model_id="anthropic/claude-sonnet-5.6")["endpoint_id"] == 11
    assert sc.chosen_endpoint_id(None) == 11


@pytest.mark.parametrize("error, status", [
    (AgentTurnError("HTTP 402: Insufficient credits", error_code="usage_exhausted"), "no_credit"),
    (AgentTurnError("HTTP 400: Your credit balance is too low to access the Anthropic API."), "no_credit"),
    (AgentTurnError("login expired", error_code="credential_expired"), "refused"),
    (AgentTurnError("claude-code error: HTTP 401: Invalid API key"), "refused"),
    (AgentTurnError("Timed out"), "no_answer"),
    (RuntimeError("subscriber not initialized"), "no_answer"),
])
def test_a_failed_reply_says_why_and_keeps_the_earlier_choice(env, caplog, error, status):
    env.stored[sc.SETTING_KEY] = {"endpoint_id": 4}
    env.reply.side_effect = error
    result = check("openrouter")
    # The provider's own words can quote the request: neither shown nor logged.
    assert result == {"status": status, "provider_id": "openrouter", "detail": None}
    assert status in caplog.text and str(error) not in caplog.text
    assert env.stored[sc.SETTING_KEY] == {"endpoint_id": 4}


def test_a_model_list_that_fails_shows_and_logs_none_of_the_providers_words(env, caplog, monkeypatch):
    def refuse(*_a):
        raise ModelDiscoveryError("discovery failed: request req-123 was rejected")
    monkeypatch.setattr(sc, "_listed", refuse)
    assert check("openrouter") == {"status": "no_answer", "provider_id": "openrouter", "detail": None}
    assert "no_answer" in caplog.text and "req-123" not in caplog.text


@pytest.mark.parametrize("newer_error, kept", [(None, 11), (AgentTurnError("Timed out"), 4)])
def test_a_slow_check_never_replaces_what_a_newer_one_decided(env, newer_error, kept):
    env.stored[sc.SETTING_KEY] = {"endpoint_id": 4}

    def slow(*_a, **_k):
        env.reply.side_effect = newer_error
        check("openrouter", model_id="anthropic/claude-sonnet-5.6")

    env.reply.side_effect = slow
    assert check("openrouter")["status"] == "no_answer"
    assert env.reply.call_count == 2
    assert sc.chosen_endpoint_id(None) == kept


def test_a_check_the_person_gave_up_saves_nothing(env, monkeypatch):
    monkeypatch.setattr(sc, "_agent_route", lambda *_a: None)
    env.stored[sc.SETTING_KEY] = {"endpoint_id": 4}
    env.reply.side_effect = lambda *_a, **_k: sc.give_up(None, "running")
    assert check("openrouter", check_id="running")["status"] == "no_answer"
    assert sc.chosen_endpoint_id(None) == 4
    assert sc.give_up(None, "another")["endpoint_id"] == 4


def test_a_given_up_check_that_arrives_late_neither_runs_nor_outranks_the_next_one(env, monkeypatch):
    monkeypatch.setattr(sc, "_agent_route", lambda *_a: None)
    env.stored[sc.SETTING_KEY] = {"endpoint_id": 4}
    sc.give_up(None, "late")
    check("openrouter", check_id="late")
    env.reply.assert_not_called()
    assert sc.chosen_endpoint_id(None) == 4
    env.reply.side_effect = lambda *_a, **_k: check("openrouter", check_id="late")
    check("openrouter", model_id="anthropic/claude-sonnet-5.6")
    assert env.reply.call_count == 1 and sc.chosen_endpoint_id(None) == 11


def test_a_model_from_the_full_list_joins_the_options_and_must_be_on_this_connection(env, monkeypatch):
    def route(_config, endpoint_id):
        return SimpleNamespace(id=endpoint_id, upstream_model_id="x/other", model=SimpleNamespace(key="other"),
                               access_path=SimpleNamespace(key="openrouter-chat")), "claude-proxy"
    monkeypatch.setattr(sc, "_agent_route", route)
    result = check("openrouter", endpoint_id=77)
    assert result["endpoint_id"] == 77 and [o["model_id"] for o in result["options"]][-1] == "x/other"
    with pytest.raises(sc.UnknownChoice):
        check("openai-api", endpoint_id=77)


def test_an_empty_connection_and_unknown_choices(env):
    with pytest.raises(sc.UnknownChoice):
        check("github")
    with pytest.raises(sc.UnknownChoice):
        check("openrouter", model_id="not/listed")
    env.listed.clear()
    # The page says what to do; the add-model dialog's hint names a box setup doesn't have.
    assert check("llama-server") == {"status": "no_models", "provider_id": "llama-server", "detail": None}
    env.reply.assert_not_called()


@pytest.mark.parametrize("facts, root, starter", [
    ({"memory_gb": 12}, "http://host.docker.internal:11434", None),
    ({"memory_gb": 16}, "http://host.docker.internal:11434", "granite4:tiny-h"),
    ({"memory_gb": 64}, "http://host.docker.internal:11434", "granite4:tiny-h"),  # room, but qwen3:4b is too slow
    ({"memory_gb": 16, "graphics_usable": True, "graphics_memory_gb": 8}, "http://host.docker.internal:11434", "qwen3:4b"),
    ({"memory_gb": 12}, "http://models.example:11434", "qwen3:4b"),  # another computer's memory is unknown
])
def test_an_empty_ollama_is_told_to_download_only_a_model_the_computer_can_hold(env, monkeypatch, facts, root, starter):
    env.listed.clear()
    monkeypatch.setattr("llm_bawt.providers.ollama.access_server", lambda *_a: (root, {}))
    monkeypatch.setattr(sc.first_run, "install_facts", lambda _c: facts)
    result = check("ollama")
    assert result["status"] == "no_models"
    assert (result["starter"] or {}).get("model_id") == starter


@pytest.fixture
def local(env, monkeypatch):
    env.listed.clear()
    env.listed.update({n: {"id": n, "size_bytes": s * GB, "tools": True} for n, s in (("big", 9), ("small", 2))})
    monkeypatch.setattr(sc.first_run, "install_facts", lambda _c: {"memory_gb": 64})
    monkeypatch.setattr(sc, "_register", lambda _c, _conn, row: {"big": 10, "small": 11}.get(row["id"], 20))
    env.fits = lambda row: {**row, "id": f"{row['id']}:64k"}
    monkeypatch.setattr(sc, "fit", lambda _c, _conn, row, _f, accepted: env.fits(row))
    return env


def test_a_local_model_is_used_at_the_size_that_fits(local):
    result = check("ollama")
    assert (result["status"], result["model_id"], result["endpoint_id"]) == ("ready", "big:64k", 20)
    assert [o["model_id"] for o in result["options"]] == ["big:64k", "small"]
    assert "largest" in result["options"][0]["reason"]


def test_the_choice_says_which_models_run_on_ollamas_servers_and_keeps_saying_it(local, monkeypatch):
    """A copy of a cloud model can have any name (TASK-4640)."""
    for row in local.listed.values():
        row["remote"] = False
    local.listed["my-copy"] = {"id": "my-copy", "tools": True, "remote": True}
    local.fits = lambda row: row if row["remote"] else {**row, "id": f"{row['id']}:64k"}
    result = check("ollama", model_id="my-copy")
    assert {o["model_id"]: o["remote"] for o in result["options"]} == {"big": False, "small": False, "my-copy": True}
    monkeypatch.setattr(sc, "_agent_route", lambda *_a: None)
    assert sc.saved(None)["options"] == result["options"]
    assert check("ollama")["options"][0].items() >= {"model_id": "big:64k", "remote": False}.items()
    del local.listed["my-copy"]["remote"]
    local.fits = lambda row: row
    assert "remote" not in check("ollama", model_id="my-copy")["options"][-1]


def test_a_very_small_model_is_not_suggested_beside_a_larger_one(local):
    local.listed["small"]["parameters"] = 1_200_000_000
    assert [o["model_id"] for o in check("ollama")["options"]] == ["big:64k"]


def test_a_smaller_model_is_tried_when_the_first_is_too_slow(local):
    def fits(row):
        if row["id"] == "big":
            raise sc.Unfit("too_slow", "big", minutes=9)
        return row

    local.fits = fits
    result = check("ollama")
    assert (result["model_id"], [o["model_id"] for o in result["options"]]) == ("small", ["small", "big"])


@pytest.mark.parametrize("can_continue, offered", [(True, "big"), (False, "small")])
def test_a_slow_model_is_offered_before_a_very_small_one(local, can_continue, offered):
    def fits(row):
        if row["id"] == "big":
            raise sc.Unfit("too_slow", "big", minutes=6, small=False, can_continue=can_continue)
        raise sc.Unfit("very_small", "small", small=True, can_continue=True)

    local.fits = fits
    assert check("ollama")["model_id"] == offered
    assert local.stored == {}


def test_a_model_this_computer_cannot_run_is_never_connected(local):
    def fits(row):
        raise sc.Unfit("too_slow", row["id"], minutes=6)

    local.fits = fits
    result = check("ollama")
    assert (result["status"], result["model_id"], result["minutes"]) == ("too_slow", "small", 6)
    local.reply.assert_not_called()
    assert local.stored == {}
    # A model the person picked is never swapped for another.
    assert check("ollama", model_id="big")["model_id"] == "big"
