"""TASK-3161: an unset maintenance_model is filled from a background-capable bot model."""
from __future__ import annotations

from types import SimpleNamespace

import pytest

from llm_bawt.service import maintenance_default as md
from tests.setting_doubles import settings_reader


@pytest.fixture(autouse=True)
def _fresh_cache():
    md.reset_cache()
    yield
    md.reset_cache()


class _Store:
    writes: list = []

    def __init__(self, _config):
        pass

    explicit = None

    def set_value_if_unset(self, *args):
        if _Store.explicit:
            return _Store.explicit
        _Store.writes.append(args)
        return args[-1]

    def set_value(self, *args):
        _Store.marks.append(args)

    marks: list = []

    def get_value(self, *key):
        return next((m[3] for m in reversed(_Store.marks) if m[:3] == key), None)


def _setup(monkeypatch, bots, defs, keys=None):
    _Store.writes = []
    _Store.explicit = None
    monkeypatch.setattr(md, "_candidate_bots", lambda _c: bots)
    monkeypatch.setattr("llm_bawt.model_catalog.bot_model_ref", lambda _c, bot: bot.default_model)

    def resolve(_c, ref):
        if isinstance(defs.get(ref), Exception):
            raise defs[ref]
        return defs.get(ref)

    def api_key(_c, model_def):
        if model_def["auth_mechanism"] == "api-key" and not (keys or {}).get(model_def["access_path"]):
            raise ValueError("no key")
        return "k"

    bc = "llm_bawt.service.background_clients"
    monkeypatch.setattr(f"{bc}.resolve_background_model", resolve)
    monkeypatch.setattr(f"{bc}.factory_for", lambda _d: object())
    monkeypatch.setattr(f"{bc}.endpoint_api_key", api_key)
    monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsStore", _Store)


def _bot(slug, model):
    return SimpleNamespace(slug=slug, default_model=model)


def test_subscription_bot_is_skipped_and_api_key_bot_is_stored(monkeypatch):
    _setup(monkeypatch,
           [_bot("a", "opus@claude-subscription"), _bot("b", "m@openrouter")],
           {"opus@claude-subscription": ValueError("oauth access path"),
            "m@openrouter": {"auth_mechanism": "api-key", "access_path": "openrouter"}},
           keys={"openrouter": "k"})
    assert md.ensure_default_maintenance_model(None) == "m@openrouter"
    assert _Store.writes == [("global", "*", "maintenance_model", "m@openrouter")]


def test_api_key_path_without_a_connected_key_does_not_qualify(monkeypatch):
    _setup(monkeypatch, [_bot("a", "m@openrouter")],
           {"m@openrouter": {"auth_mechanism": "api-key", "access_path": "openrouter"}})
    assert md.ensure_default_maintenance_model(None) is None
    assert _Store.writes == []


def test_local_no_auth_model_qualifies(monkeypatch):
    _setup(monkeypatch, [_bot("a", "llama@ollama")],
           {"llama@ollama": {"auth_mechanism": "none", "access_path": "ollama"}})
    assert md.ensure_default_maintenance_model(None) == "llama@ollama"


def test_miss_is_cached(monkeypatch):
    calls = []
    monkeypatch.setattr(md, "find_background_model", lambda _c: calls.append(1))
    assert md.ensure_default_maintenance_model(None) is None
    assert md.ensure_default_maintenance_model(None) is None
    assert len(calls) == 1


def test_resolve_job_model_fills_only_maintenance_model(monkeypatch):
    from llm_bawt import runtime_settings as rs

    class Resolver:
        def __init__(self, **_k):
            pass

        def resolve(self, key):
            return settings_reader()(key)

    monkeypatch.setattr(rs, "RuntimeSettingsResolver", Resolver)
    monkeypatch.setattr(md, "ensure_default_maintenance_model", lambda _c: "m@openrouter")
    assert rs.resolve_job_model(None, "maintenance_model") == "m@openrouter"
    assert rs.resolve_job_model(None, "extraction_model") is None


def _catalog_config(endpoints, vendor="v", upstream=None):
    from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity

    paths, rows = {}, []
    for i, ref in enumerate(endpoints, 1):
        model_key, path_key = ref.split("@")
        path = paths.setdefault(path_key, AccessPath(
            id=len(paths) + 1, key=path_key, vendor=vendor, protocol="chat-completions",
            base_url=None, auth_mechanism="api-key"))
        rows.append(ModelEndpoint(id=i, model=ModelIdentity(id=i, key=model_key, vendor="v", display_name=model_key,
                                                             description=None, default_context_window=None,
                                                             default_tool_support=None, compact_threshold=None),
                                  access_path=path, upstream_model_id=(upstream or {}).get(model_key)))
    catalog = ModelCatalog(rows)
    return SimpleNamespace(ensure_model_catalog=lambda: catalog)


def test_prefers_newest_small_model_on_the_same_connection(monkeypatch):
    refs = ["claude-opus-4-1@anthropic-api", "claude-3-5-haiku@anthropic-api",
            "claude-haiku-4-5@anthropic-api", "gpt-5-mini@openai-api"]
    usable = {r: {"auth_mechanism": "api-key", "access_path": r.split("@")[1]} for r in refs}
    _setup(monkeypatch, [_bot("a", "claude-opus-4-1@anthropic-api")], usable, keys={"anthropic-api": "k"})
    assert md.ensure_default_maintenance_model(_catalog_config(refs)) == "claude-haiku-4-5@anthropic-api"


def test_mini_sibling_and_gemini_is_not_mini(monkeypatch):
    refs = ["gpt-5@openai-api", "gpt-4o-mini@openai-api", "gpt-5-mini@openai-api", "gemini-pro@openai-api"]
    config = _catalog_config(refs)
    assert md.small_siblings(config, "gpt-5@openai-api") == ["gpt-5-mini@openai-api", "gpt-4o-mini@openai-api"]


def test_falls_back_to_bot_model_without_a_usable_small_sibling(monkeypatch):
    refs = ["big-model@local", "tiny-mini@local"]
    _setup(monkeypatch, [_bot("a", "big-model@local")],
           {"big-model@local": {"auth_mechanism": "none", "access_path": "local"},
            "tiny-mini@local": ValueError("not servable")})
    assert md.ensure_default_maintenance_model(_catalog_config(refs)) == "big-model@local"


def test_subscription_bot_falls_back_to_small_model_on_another_keyed_connection(monkeypatch):
    refs = ["big-model@sub-login", "big-model@keyed-api", "tiny-mini@keyed-api", "tiny-mini@unkeyed-api"]
    defs = {"big-model@sub-login": ValueError("oauth access path"),
            "big-model@keyed-api": {"auth_mechanism": "api-key", "access_path": "keyed-api"},
            "tiny-mini@keyed-api": {"auth_mechanism": "api-key", "access_path": "keyed-api"},
            "tiny-mini@unkeyed-api": {"auth_mechanism": "api-key", "access_path": "unkeyed-api"}}
    _setup(monkeypatch, [_bot("a", "big-model@sub-login")], defs, keys={"keyed-api": "k"})
    assert md.ensure_default_maintenance_model(_catalog_config(refs)) == "tiny-mini@keyed-api"


def test_nothing_usable_anywhere_stays_unset(monkeypatch):
    refs = ["big-model@sub-login", "tiny-mini@unkeyed-api"]
    defs = {"big-model@sub-login": ValueError("oauth access path"),
            "tiny-mini@unkeyed-api": {"auth_mechanism": "api-key", "access_path": "unkeyed-api"}}
    _setup(monkeypatch, [_bot("a", "big-model@sub-login")], defs)
    assert md.ensure_default_maintenance_model(_catalog_config(refs)) is None


def test_same_major_newer_minor_wins():
    refs = ["model-5-mini@api", "model-5.4-mini@api", "model-4-mini@api", "model-5@api"]
    assert md.small_siblings(_catalog_config(refs), "model-5@api") == [
        "model-5.4-mini@api", "model-5-mini@api", "model-4-mini@api"]


def test_bracketed_context_alias_is_not_the_small_model():
    refs = ["claude-haiku-5-5[1m]@api", "claude-haiku-5-5@api", "claude-opus-5-5@api"]
    assert md.small_siblings(_catalog_config(refs), "claude-opus-5-5@api") == ["claude-haiku-5-5@api"]


def test_fresh_install_keyed_connection_without_models_registers_its_small_model(monkeypatch):
    """Codex probe: subscription bot + connected key route with no model rows."""
    refs = ["big-model@sub-login"]
    defs = {"big-model@sub-login": ValueError("oauth access path")}
    _setup(monkeypatch, [_bot("a", "big-model@sub-login")], defs, keys={"keyed-chat": "k"})
    config = _catalog_config(refs)
    registered = []

    def usable_after_register(_c, ref):
        if ref in registered:
            return {"auth_mechanism": "api-key", "access_path": "keyed-chat"}
        return defs.get(ref)

    _Store.marks = []
    monkeypatch.setattr("llm_bawt.service.background_clients.resolve_background_model",
                        lambda _c, ref: (lambda d: (_ for _ in ()).throw(d) if isinstance(d, Exception) else d)(
                            usable_after_register(_c, ref)))
    monkeypatch.setattr(md, "_keyed_paths", lambda _c: [("unkeyed-chat", "openrouter"),
                                                             ("keyed-chat", "openrouter")])
    monkeypatch.setattr(md, "_connected", lambda _c, key: key == "keyed-chat")
    monkeypatch.setattr(md, "_reload_catalog", lambda _c: None)
    listed = [{"id": "acme/big-model", "context_length": 200000},
              {"id": "acme/tiny-2-mini", "context_length": 64000},
              {"id": "acme/tiny-2-mini:free"},
              {"id": "acme/tiny-1-mini", "context_length": 32000}]
    monkeypatch.setattr("llm_bawt.service.model_discovery.discover_models", lambda alias, _c: listed)

    class Seeder:
        def __init__(self, _config):
            pass

        def register_model(self, **kw):
            registered.append(f"{kw['model_id']}@{kw['access_path_key']}")
            assert kw["context_window"] == 64000
            return {"endpoints": {"created": [kw["model_id"]], "existing": []}}

    monkeypatch.setattr("llm_bawt.seeding.engine.TenantSeeder", Seeder)
    assert md.ensure_default_maintenance_model(config) == "acme/tiny-2-mini@keyed-chat"
    assert registered == ["acme/tiny-2-mini@keyed-chat"]
    assert _Store.writes == [("global", "*", "maintenance_model", "acme/tiny-2-mini@keyed-chat")]
    # Setup must not offer it as every bot's chat model (TASK-3524).
    assert ("global", "*", md.AUTO_REGISTERED_KEY, ["acme/tiny-2-mini@keyed-chat"]) in _Store.marks


GROK_LIST = [
    {"id": "grok-4.7", "text_price": 80000},
    {"id": "grok-4.3", "text_price": 37500},
    {"id": "grok-4.20-multi-agent-0309", "text_price": 37500},
    {"id": "grok-4.20-0309-reasoning", "text_price": 37500},
    {"id": "grok-4.20-0309-non-reasoning", "text_price": 37500},
    {"id": "grok-imagine-video-1.5-lite"},
]


def _live(monkeypatch, lists, paths, existing=()):
    """A subscription-only bot plus connected keys whose live lists are ``lists`` (by discovery alias)."""
    _setup(monkeypatch, [_bot("a", "opus@sub")], {}, keys={})
    _Store.marks = []
    registered = []
    monkeypatch.setattr("llm_bawt.service.background_clients.resolve_background_model",
                        lambda _c, ref: {"auth_mechanism": "api-key"} if ref in registered else None)
    monkeypatch.setattr("llm_bawt.service.background_clients.endpoint_api_key", lambda _c, _d: "k")
    monkeypatch.setattr(md, "_keyed_paths", lambda _c: paths)
    monkeypatch.setattr(md, "_connected", lambda _c, _key: True)
    monkeypatch.setattr(md, "_reload_catalog", lambda _c: None)
    monkeypatch.setattr("llm_bawt.service.model_discovery.discover_models", lambda alias, _c: lists[alias])

    class Seeder:
        def __init__(self, _config):
            pass

        def register_model(self, **kw):
            ref = f"{kw['model_id']}@{kw['access_path_key']}"
            registered.append(ref)
            side = "existing" if ref in existing else "created"
            return {"endpoints": {"created": [], "existing": [], side: [ref]}}

    monkeypatch.setattr("llm_bawt.seeding.engine.TenantSeeder", Seeder)
    return registered


def test_grok_only_list_uses_its_cheapest_chat_model(monkeypatch):
    """TASK-3814: a Claude login plus an xAI key got no background model at all."""
    registered = _live(monkeypatch, {"grok": GROK_LIST}, [("xai-chat", "xai"), ("xai-responses", "xai")])
    ref = "grok-4.20-0309-non-reasoning@xai-chat"
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub"])) == ref
    assert registered == [ref]
    assert ("global", "*", md.AUTO_REGISTERED_KEY, [ref]) in _Store.marks


def test_a_small_model_on_a_later_connection_beats_the_cheapest_on_an_earlier_one(monkeypatch):
    _live(monkeypatch, {"grok": GROK_LIST, "openai": [{"id": "gpt-9"}, {"id": "gpt-9-mini"}]},
          [("xai-chat", "xai"), ("openai-api", "openai")])
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub"])) == "gpt-9-mini@openai-api"


def test_a_model_the_owner_already_added_is_not_marked_jobs_only(monkeypatch):
    ref = "grok-4.20-0309-non-reasoning@xai-chat"
    _live(monkeypatch, {"grok": GROK_LIST}, [("xai-chat", "xai")], existing={ref})
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub", ref])) == ref
    assert _Store.marks == []


def test_unpriced_list_avoids_premium_models_and_prefers_the_newest():
    rows = {i: {"id": i} for i in ("acme-4-pro", "acme-2", "acme-3", "acme-3-image")}
    assert md._cheapest_ids(rows) == ["acme-3", "acme-2", "acme-4-pro"]


FLASH, HAIKU = "deepseek/deepseek-v4.1-flash", "anthropic/claude-haiku-5.5"
ROUTER_LIST = [{"id": i} for i in (
    HAIKU, "deepseek/deepseek-v4-flash", FLASH, "deepseek/deepseek-v4.1-flash-1214", "deepseek/deepseek-v9-flash:batch",
    "deepseek/deepseek-v9-flash:tee", "deepseek/deepseek-v9-flash-vision-exp", "deepseek/deepseek-v9-flash-exp",
    "~deepseek/deepseek-flash-latest", "openai/gpt-9-mini")]


def test_openrouter_uses_deepseek_flash_and_keeps_a_haiku_for_narrator(monkeypatch):
    registered = _live(monkeypatch, {"openrouter": ROUTER_LIST}, [("openrouter-chat", "openrouter")])
    flash, haiku = f"{FLASH}@openrouter-chat", f"{HAIKU}@openrouter-chat"
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub"])) == flash
    assert registered == [flash, haiku]
    assert _Store.writes == [("global", "*", "maintenance_model", flash)]
    assert _Store.marks[-1][3] == sorted([flash, haiku])  # Setup offers neither as a chat model


def test_a_haiku_that_cannot_be_added_does_not_cost_the_jobs_their_model(monkeypatch):
    _live(monkeypatch, {"openrouter": ROUTER_LIST}, [("openrouter-chat", "openrouter")])
    register = md._register

    def fail_haiku(config, path_key, vendor, row):
        if "haiku" in row["id"]:
            raise RuntimeError("database is away")
        return register(config, path_key, vendor, row)

    monkeypatch.setattr(md, "_register", fail_haiku)
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub"])) == f"{FLASH}@openrouter-chat"


def test_openrouter_without_deepseek_flash_keeps_the_old_order(monkeypatch):
    rows = [row for row in ROUTER_LIST if row["id"] not in (FLASH, "deepseek/deepseek-v4-flash")]
    registered = _live(monkeypatch, {"openrouter": rows}, [("openrouter-chat", "openrouter")])
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub"])) == f"{HAIKU}@openrouter-chat"
    assert registered == [f"{HAIKU}@openrouter-chat"]


def test_registered_openrouter_models_are_judged_by_their_id_there():
    upstream = {"ds": FLASH, "haiku": HAIKU, "ds-flash-batch": f"{FLASH}:batch", "ds-flash-exp": f"{FLASH}-exp"}
    refs = [f"{key}@openrouter-chat" for key in upstream]
    ranked = md.small_siblings(_catalog_config(refs, "openrouter", upstream), "haiku@openrouter-chat")
    assert ranked == ["ds@openrouter-chat", "haiku@openrouter-chat"]


def test_another_connection_keeps_its_order():
    upstream = {"deepseek-flash": FLASH, "haiku": HAIKU}
    refs = [f"{key}@other-api" for key in upstream]
    assert md.small_siblings(_catalog_config(refs, "v", upstream), "haiku@other-api") == [
        "haiku@other-api", "deepseek-flash@other-api"]


def test_an_install_with_a_job_model_keeps_it(monkeypatch):
    _live(monkeypatch, {"openrouter": ROUTER_LIST}, [("openrouter-chat", "openrouter")])
    _Store.explicit = f"{HAIKU}@openrouter-chat"
    assert md.ensure_default_maintenance_model(_catalog_config(["opus@sub"])) == _Store.explicit
    assert _Store.writes == []


@pytest.mark.parametrize("stored, refs", [("a@x", {"a@x"}), (["a@x", "b@x"], {"a@x", "b@x"}), (None, set())])
def test_setup_reads_the_models_jobs_added_old_and_new(monkeypatch, stored, refs):
    from llm_bawt.service import setup_preset_state as state

    monkeypatch.setattr(state, "_settings", lambda _c: SimpleNamespace(get_value=lambda *_: stored))
    assert state.jobs_only_refs(None) == refs


def _probe(monkeypatch, reachable):
    import httpx

    def get(url, timeout):
        assert timeout <= 2.0
        if url not in reachable:
            raise httpx.ConnectError("refused")
        return SimpleNamespace(status_code=200)

    monkeypatch.setattr(httpx, "get", get)


def _down_ollama_and_keyed_mini():
    refs = ["llama@ollama", "gpt-mini@openai-api"]
    defs = {"llama@ollama": {"auth_mechanism": "none", "access_path": "ollama", "base_url": "http://ollama:11434/v1"},
            "gpt-mini@openai-api": {"auth_mechanism": "api-key", "access_path": "openai-api"}}
    return refs, defs


def test_unreachable_no_auth_bot_model_falls_through_to_connected_key(monkeypatch):
    refs, defs = _down_ollama_and_keyed_mini()
    _setup(monkeypatch, [_bot("a", "llama@ollama")], defs, keys={"openai-api": "k"})
    _probe(monkeypatch, reachable=set())
    assert md.ensure_default_maintenance_model(_catalog_config(refs)) == "gpt-mini@openai-api"


def test_reachable_no_auth_bot_model_is_still_chosen(monkeypatch):
    refs, defs = _down_ollama_and_keyed_mini()
    _setup(monkeypatch, [_bot("a", "llama@ollama")], defs, keys={"openai-api": "k"})
    _probe(monkeypatch, reachable={"http://ollama:11434/v1/models"})
    assert md.ensure_default_maintenance_model(_catalog_config(refs)) == "llama@ollama"


def test_explicit_value_saved_during_lookup_wins(monkeypatch):
    _setup(monkeypatch, [_bot("a", "llama@ollama")],
           {"llama@ollama": {"auth_mechanism": "none", "access_path": "ollama"}})
    _Store.explicit = "chosen@openai-api"
    assert md.ensure_default_maintenance_model(None) == "chosen@openai-api"
    assert _Store.writes == []
