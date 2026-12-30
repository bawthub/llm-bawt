"""TASK-4773: a job model BawtHub picked never sends a local or private bot's chats anywhere new."""
from __future__ import annotations

import threading
from types import SimpleNamespace

import pytest
from sqlalchemy import create_engine

from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity
from llm_bawt.runtime_settings import RuntimeSetting, RuntimeSettingsStore, resolve_job_model
from llm_bawt.service.jobs import job_model as jm
from llm_bawt.service import maintenance_default as md
from llm_bawt.service.background_service import BackgroundService
from llm_bawt.service.health import maintenance as health

ROUTES = {  # key: vendor, protocol, base_url, auth, engine
    "ollama": ("local", "chat-completions", "http://192.168.1.9:11434/v1", "none", "ollama"),
    "ollama-messages": ("local", "anthropic-messages", "http://192.168.1.9:11434", "configured", None),
    "router": ("openrouter", "chat-completions", "https://openrouter.example/v1", "api-key", None),
    "anthropic-oauth": ("anthropic", "anthropic-messages", "https://api.anthropic.example", "oauth", None),
    "anthropic-api": ("anthropic", "anthropic-messages", "https://api.anthropic.example", "api-key", None),
    "my-server": ("custom", "chat-completions", "https://8.8.8.8/v1", "none", None),
}
MODELS = {"flash@router": "deepseek/deepseek-v4.1-flash", "qwen@ollama": "qwen:27b", "qwen@ollama-messages": "qwen:27b",
          "tiny@ollama": "tiny:4b", "big@ollama": "big:cloud", "opus@anthropic-oauth": "opus",
          "haiku@anthropic-api": "haiku", "own@my-server": "own"}
LOCAL_BOT = SimpleNamespace(slug="sam", name="Sam", default_model="qwen@ollama-messages", harness="claude-proxy")
CLOUD_BOT = SimpleNamespace(slug="pat", name="Pat", default_model="flash@router", harness="chat")
CLAUDE_BOT = SimpleNamespace(slug="kit", name="Kit", default_model="opus@anthropic-oauth", harness="claude-code")


class World:
    """An install with a cloud key connected and its settings in a real store."""

    def __init__(self, monkeypatch):
        self.bots, self.private, self.down = [CLOUD_BOT, LOCAL_BOT], set(), set()
        self.refs = list(MODELS)
        engine = create_engine("sqlite://")
        RuntimeSetting.__table__.create(engine)
        self.store = RuntimeSettingsStore.on_engine(engine)
        self.config = SimpleNamespace(ensure_model_catalog=self.catalog, resolve_model=self.resolve,
                                      OLLAMA_URL="http://localhost:11434")
        self.health = health.MaintenanceHealth()
        monkeypatch.setattr(health, "_registry", self.health)
        monkeypatch.setattr("llm_bawt.runtime_settings.RuntimeSettingsStore", lambda _c: self.store)
        monkeypatch.setattr(md, "_candidate_bots", lambda _c: self.bots)
        monkeypatch.setattr(md, "_answers", lambda _c, d: d["access_path"] not in self.down)
        monkeypatch.setattr(jm, "_is_private", lambda _c, slug: slug in self.private)
        monkeypatch.setattr("llm_bawt.service.background_clients.endpoint_api_key", lambda _c, _d: "k")

    def catalog(self) -> ModelCatalog:
        rows = []
        for i, ref in enumerate(self.refs, 1):
            key, route = ref.split("@")
            vendor, protocol, base, auth, engine = ROUTES[route]
            rows.append(ModelEndpoint(i, ModelIdentity(i, key, "v", key),
                                      AccessPath(i, route, vendor, protocol, base, auth, engine), MODELS[ref]))
        return ModelCatalog(rows)

    def resolve(self, ref, harness=None, default=None):
        catalog = self.catalog()
        return catalog._dispatch_config(catalog.resolve_endpoint(ref, harness=harness), harness)

    def picked(self, ref="flash@router"):
        self.store.set_value_if_unset("global", "*", "maintenance_model", ref)
        return self.setting()

    def chosen(self, ref="flash@router"):
        self.store.set_value("global", "*", "maintenance_model", ref)
        return self.setting() if ref else ""

    def setting(self):
        return resolve_job_model(self.config, "maintenance_model")

    def serve(self, ref, bot_id):
        return jm.job_model(self.config, ref, bot_id)

    def rows(self):
        return {c["name"]: c["reason"] for c in self.health.checks_payload()["checks"]}


@pytest.fixture
def world(monkeypatch):
    jm.reset_cache()
    md.reset_cache()
    yield World(monkeypatch)
    jm.reset_cache()
    md.reset_cache()


def test_a_local_bots_jobs_use_its_own_model(world):
    assert world.serve(world.picked(), "sam") == jm.JobModel("qwen@ollama-messages", guarded=True)


def test_an_online_bot_keeps_the_picked_model(world):
    assert world.serve(world.picked(), "pat") == jm.JobModel("flash@router")


def test_jobs_about_no_bot_stay_local_once_one_bot_is_local(world):
    assert world.serve(world.picked(), None).ref == "qwen@ollama-messages"
    world.bots = [CLOUD_BOT]
    assert world.serve(world.setting(), None) == jm.JobModel("flash@router")


def test_another_local_model_steps_in_and_never_ollamas_cloud(world):
    world.refs = ["flash@router", "big@ollama", "qwen@ollama-messages", "tiny@ollama"]
    world.down = {"ollama-messages"}
    assert world.serve(world.picked(), "sam").ref == "tiny@ollama"


def test_without_a_working_local_model_the_job_is_skipped_with_its_reason(world):
    world.down = {"ollama", "ollama-messages"}
    assert world.serve(world.picked(), "sam") == jm.JobModel(None, guarded=True)
    assert "Sam runs on a local model" in world.rows()["job_model:sam"]
    world.down = set()
    jm.reset_cache()
    assert world.serve(world.setting(), "sam").ref == "qwen@ollama-messages"
    assert world.rows() == {}


def test_a_chosen_model_serves_every_bot(world):
    world.private = {"kit"}
    world.bots.append(CLAUDE_BOT)
    ref = world.chosen()
    for bot in ("sam", "kit", None):
        assert world.serve(ref, bot) == jm.JobModel(ref)


def test_confirming_the_picked_model_makes_it_chosen_and_clearing_forgets(world):
    world.picked()
    assert world.serve(world.chosen(), "sam").ref == "flash@router"
    world.chosen("")
    assert world.serve(world.picked(), "sam").guarded
    world.chosen()
    world.store.delete_value("global", "*", "maintenance_model")
    assert world.serve(world.picked(), "sam").guarded


def test_a_model_set_for_one_job_is_respected(world):
    world.picked()
    assert world.serve("haiku@anthropic-api", "sam") == jm.JobModel("haiku@anthropic-api")


def test_a_job_keeps_what_was_known_about_its_model_when_the_setting_changes(world):
    before = world.picked()
    after = world.chosen("haiku@anthropic-api")
    assert world.serve(before, "sam") == jm.JobModel("qwen@ollama-messages", guarded=True)
    assert world.serve(after, "sam") == jm.JobModel("haiku@anthropic-api")


def test_a_pick_that_could_not_be_saved_is_still_only_a_pick(world, monkeypatch):
    def fail(*_args):
        raise RuntimeError("read-only")

    monkeypatch.setattr(world.store, "set_value_if_unset", fail)
    ref = world.setting()
    assert ref == "flash@router" and world.store.get_scope_settings("global", "*") == {}
    assert world.serve(ref, "sam").guarded


def test_a_model_chosen_while_bawthub_was_picking_wins(world, monkeypatch):
    def choose_first(*_args):
        world.store.set_value("global", "*", "maintenance_model", "haiku@anthropic-api")
        return "haiku@anthropic-api"

    monkeypatch.setattr(world.store, "set_value_if_unset", choose_first)
    assert world.serve(world.setting(), "sam") == jm.JobModel("haiku@anthropic-api")


def test_a_private_bot_stays_with_the_company_that_has_its_chats(world):
    world.bots, world.private = [CLOUD_BOT, CLAUDE_BOT], {"kit"}
    assert world.serve(world.picked(), "kit") == jm.JobModel("haiku@anthropic-api", guarded=True)


def test_a_claude_plan_with_an_openrouter_key_picks_deepseek_but_not_for_a_private_bot(world):
    world.bots, world.private = [CLAUDE_BOT], set()
    world.refs = ["opus@anthropic-oauth", "flash@router"]
    ref = md.find_background_model(world.config)
    assert ref == "flash@router"
    assert world.serve(world.picked(ref), "kit") == jm.JobModel("flash@router")
    world.private = {"kit"}
    assert world.serve(world.setting(), "kit") == jm.JobModel(None, guarded=True)
    assert "nothing was sent to another company" in world.rows()["job_model:kit"]


def test_a_private_bot_may_use_a_local_model_or_nothing(world):
    world.bots, world.private = [CLOUD_BOT, CLAUDE_BOT], {"kit"}
    world.refs = ["flash@router", "opus@anthropic-oauth", "tiny@ollama"]
    assert world.serve(world.picked(), "kit").ref == "tiny@ollama"
    world.refs.pop()
    jm.reset_cache()
    assert world.serve(world.setting(), "kit").ref is None
    assert "Kit is private" in world.rows()["job_model:kit"]


def test_a_private_bot_with_the_same_company_keeps_the_pick(world):
    world.private = {"pat"}
    assert world.serve(world.picked(), "pat") == jm.JobModel("flash@router", guarded=True)


def test_a_bot_whose_model_is_gone_counts_as_local(world):
    world.bots = [SimpleNamespace(slug="sam", name="Sam", default_model="gone@ollama", harness="chat")]
    assert world.serve(world.picked(), "sam").ref == "qwen@ollama"
    world.refs = ["flash@router"]
    jm.reset_cache()
    assert world.serve(world.setting(), "sam") == jm.JobModel("flash@router")


def test_nothing_online_is_picked_when_every_bot_is_local(world):
    world.bots = [LOCAL_BOT]
    world.refs = ["flash@router", "qwen@ollama-messages"]
    world.down = {"ollama-messages"}
    assert md.find_background_model(world.config) is None


@pytest.mark.parametrize("base,vendor,name,expected", [
    ("http://10.1.2.3/v1", "custom", "m", jm.LOCAL),
    ("http://100.100.1.2/v1", "custom", "m", jm.LOCAL),
    ("http://[::1]:1/v1", "custom", "m", jm.LOCAL),
    ("http://ollama:11434", "local", "m", jm.LOCAL),
    ("http://host.docker.internal:1/v1", "custom", "m", jm.LOCAL),
    ("https://8.8.8.8/v1", "custom", "m", jm.ONLINE),
    ("https://8.8.8.8/v1", "local", "m", jm.UNKNOWN),
    ("https://ollama.com/v1", "local", "m", jm.ONLINE),
    ("http://10.1.2.3/v1", "local", "gpt-oss:120b-cloud", jm.ONLINE),
    (None, "local", "m", jm.LOCAL),
    (None, "custom", "m", jm.UNKNOWN),
    ("https://api.example/v1", "openai", "m", jm.ONLINE),
])
def test_where_a_model_runs(base, vendor, name, expected):
    jm.reset_cache()
    definition = {"access_vendor": vendor, "base_url": base, "upstream_model_id": name}
    assert jm.model_location(SimpleNamespace(), definition) == expected


@pytest.mark.parametrize("answers,expected", [
    (["192.168.1.4"], jm.LOCAL), (["192.168.1.4", "8.8.8.8"], jm.ONLINE), (None, jm.UNKNOWN)])
def test_a_named_server_is_placed_by_its_addresses(monkeypatch, answers, expected):
    def look_up(_host, _port):
        if answers is None:
            raise OSError
        return [(0, 0, 0, "", (a, 0)) for a in answers]

    jm.reset_cache()
    monkeypatch.setattr(jm.socket, "getaddrinfo", look_up)
    definition = {"access_vendor": "custom", "base_url": "https://models.example/v1"}
    assert jm.model_location(SimpleNamespace(), definition) == expected
    jm.reset_cache()


def _service(world, monkeypatch, built):
    svc = BackgroundService.__new__(BackgroundService)
    svc._bg_client_cache, svc._bg_client_lock = {}, threading.Lock()
    svc.config = world.config

    def build(_config, _definition, alias):
        built.append(alias)
        return SimpleNamespace(query=lambda **_k: "ok"), "stub"

    monkeypatch.setattr("llm_bawt.service.background_clients.build_background_client", build)
    monkeypatch.setattr(BackgroundService, "_background_credential_labels", lambda *_a: ("someone", None))
    return svc


def test_the_job_client_and_its_backup_follow_the_rule(world, monkeypatch):
    built = []
    svc = _service(world, monkeypatch, built)
    world.store.set_value("global", "*", "maintenance_model_fallback", "haiku@anthropic-api")
    ref = world.picked()
    client, alias = svc._get_background_client(ref, job="title", allow_fallback=True, bot_id="sam")
    assert (alias, type(client).__name__) == ("qwen@ollama-messages", "MonitoredClient")  # no backup around it
    world.down = {"ollama", "ollama-messages"}
    jm.reset_cache()
    assert svc._get_background_client(ref, job="title", allow_fallback=True, bot_id="sam") == (None, None)
    assert svc._get_background_client(job="captions") == (None, None)
    assert built == ["qwen"]


def test_a_model_the_caller_names_is_not_second_guessed(world, monkeypatch):
    svc = _service(world, monkeypatch, [])
    ref = world.picked()
    assert svc._get_background_client(ref, job="dream", bot_id="sam")[1] == ref


# TASK-4776: a bot's jobs can run on its own model instead of the shared one.

def _own(world, *slugs):
    for slug in slugs:
        world.store.set_value("bot", slug, "job_model_source", "own")


def test_a_bot_set_to_its_own_model_uses_it_whatever_is_shared(world):
    _own(world, "sam", "pat")
    for ref in (world.picked(), world.chosen("haiku@anthropic-api"), "haiku@anthropic-api"):
        assert world.serve(ref, "sam") == jm.JobModel("qwen@ollama-messages", guarded=True)
        assert world.serve(ref, "pat") == jm.JobModel("flash@router", guarded=True)
    world.store.set_value("bot", "sam", "job_model_source", "shared")
    assert world.serve(world.setting(), "sam") == jm.JobModel("haiku@anthropic-api")


def test_an_own_model_that_cannot_do_jobs_skips_them_and_says_why(world):
    world.bots.append(CLAUDE_BOT)
    _own(world, "kit")
    ref = world.chosen()
    assert world.serve(ref, "kit") == jm.JobModel(None, guarded=True)
    assert "Kit's model uses a subscription sign-in" in world.rows()["job_model:kit"]
    world.store.set_value("bot", "kit", "job_model_source", "shared")
    assert world.serve(ref, "kit") == jm.JobModel(ref)
    assert world.rows() == {}


def test_a_bot_without_a_model_does_not_fall_back_to_the_shared_one(world):
    world.bots.append(SimpleNamespace(slug="new", name="New", default_model=None, harness="chat"))
    _own(world, "new", "gone")
    assert jm.own_choice(world.config, "new")
    assert world.serve(world.chosen(), "new") == jm.JobModel(None, guarded=True)
    assert world.serve(world.setting(), "gone") == jm.JobModel(None, guarded=True)


def test_an_own_model_has_no_backup(world, monkeypatch):
    built = []
    svc = _service(world, monkeypatch, built)
    world.store.set_value("global", "*", "maintenance_model_fallback", "haiku@anthropic-api")
    _own(world, "sam")
    client, alias = svc._get_background_client(
        world.chosen(), job="title", allow_fallback=True, bot_id="sam")
    assert (alias, type(client).__name__) == ("qwen@ollama-messages", "MonitoredClient")
    assert built == ["qwen"]


def test_the_choice_is_refused_for_a_model_that_cannot_do_jobs(world, monkeypatch):
    from fastapi import HTTPException

    from llm_bawt.service.routes import settings as routes

    world.bots.append(CLAUDE_BOT)
    monkeypatch.setattr(routes, "get_service", lambda: SimpleNamespace(config=world.config))

    def write(slug, value, scope="bot"):
        routes._validate_setting_writes(world.store.engine, [(scope, slug, "job_model_source", value)])

    for slug, value in (("sam", "own"), ("kit", "shared"), ("kit", None), ("not-made-yet", "own")):
        write(slug, value)
    for bad in (("kit", "own"), ("sam", "mine"), ("*", "own", "global")):
        with pytest.raises(HTTPException) as refused:
            write(*bad)
        assert refused.value.status_code == 400


def test_the_bot_page_reads_both_options(world, monkeypatch):
    from fastapi import HTTPException

    from llm_bawt.service.routes import bot_job_model as route

    world.bots.append(CLAUDE_BOT)
    monkeypatch.setattr(route, "get_service", lambda: SimpleNamespace(config=world.config))
    world.picked()
    _own(world, "sam")
    sam, kit = route.bot_job_model("sam"), route.bot_job_model("kit")
    assert sam["choice"] == "own" and sam["own"] == {"ref": "qwen@ollama-messages", "name": "qwen", "problem": None}
    assert sam["shared"]["ref"] == "qwen@ollama-messages"  # BawtHub's pick keeps a local bot local
    assert kit["choice"] == "shared" and "subscription" in kit["own"]["problem"]
    assert kit["shared"] == {"ref": "flash@router", "name": "flash", "problem": None}
    with pytest.raises(HTTPException):
        route.bot_job_model("nobody")


def test_a_model_saved_for_summaries_gives_way_to_the_bots_own(world, monkeypatch):
    from llm_bawt.service.history_summarizer import build_history_summarizer

    asked = []

    class Service:
        config = SimpleNamespace(**vars(world.config), resolve_summarization_job=lambda: {"model": "tiny@ollama"},
                                 resolve_context_budget=lambda _ref: (0, 0, 1000))

        def _get_background_client(self, model_override=None, **options):
            asked.append((model_override, options["allow_fallback"]))
            return None, None

    def build(**options):
        build_history_summarizer(Service(), "sam", selects_sessions=False, **options)
        return asked.pop()

    monkeypatch.setattr("llm_bawt.service.history_summarizer.resolve_summarization_limits", lambda *_a: (1, 1),
                        raising=False)
    monkeypatch.setattr("llm_bawt.memory.summarization.HistorySummarizer", lambda *_a, **_k: SimpleNamespace())
    saved = {"model": "haiku@anthropic-api"}
    assert build(overrides=saved) == ("haiku@anthropic-api", False)
    assert build() == ("tiny@ollama", True)
    _own(world, "sam")
    assert build(overrides=saved) == ("qwen@ollama-messages", True)
    assert build(overrides=saved, model="flash@router") == ("flash@router", False)  # named for this run


def test_pictures_for_a_bot_on_its_own_model_are_not_captioned():
    from llm_bawt.media.assets import MediaAssetStore
    from tests.support.stores import settings_store

    store = settings_store()
    store.set_value("bot", "sam", "job_model_source", "own")
    assets = MediaAssetStore.__new__(MediaAssetStore)
    assets.engine = store.engine
    assert [assets._own_job_model(bot) for bot in ("sam", "Sam", "pat", None)] == [True, True, False, False]
