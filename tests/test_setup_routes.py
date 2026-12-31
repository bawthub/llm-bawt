"""HTTP contract tests for the first-run setup routes (TASK-355, TASK-1297)."""

from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient

from llm_bawt.prompts.synced_defaults import shipped_body

from agent_bridge.ping import BridgeReadiness
from llm_bawt.model_catalog import AccessPath, ModelCatalog, ModelEndpoint, ModelIdentity
from llm_bawt.service.routes import bot_profile_validation
from llm_bawt.service.routes import setup as setup_routes
from llm_bawt.service.setup_coordinator import SetupCoordinators

#: TASK-1293 routes, stated independently of the code under test:
#: access path -> (vendor, protocol, harness the admin writer must settle on).
ROUTES = {
    "anthropic-oauth": ("anthropic", "anthropic-messages", "claude-code"),
    "anthropic-api": ("anthropic", "anthropic-messages", "claude-code"),
    "openai-oauth": ("openai", "responses", "claude-proxy"),
    "openai-responses": ("openai", "responses", "claude-proxy"),
    "xai-responses": ("xai", "responses", "claude-proxy"),
    "openrouter-anthropic": ("openrouter", "anthropic-messages", "claude-proxy"),
}

_READY = BridgeReadiness(ready=True, backend="claude-code", instance="boot-1", detail="claude-code bridge answered ping v1")

_FIRST_BOT = {
    "endpoint_id": 7,
    "slug": "helper",
    "name": "Helper",
    "system_prompt": "You are helpful.",
}


def _client() -> TestClient:
    app = FastAPI()
    app.include_router(setup_routes.router)
    return TestClient(app)


def _service() -> MagicMock:
    service = MagicMock()
    service.config = MagicMock(name="config")
    return service


def _resolver(body: str = "Registry prompt body"):
    resolver = MagicMock()
    resolver.resolve.return_value = SimpleNamespace(body=body)
    return resolver


def _catalog(access_path_key: str, *, vendor: str, protocol: str, endpoint_id: int = 7) -> ModelCatalog:
    return ModelCatalog([
        ModelEndpoint(
            id=endpoint_id,
            model=ModelIdentity(id=3, key="m", vendor=vendor, display_name="M"),
            access_path=AccessPath(id=5, key=access_path_key, vendor=vendor, protocol=protocol,
                                   base_url=None, auth_mechanism="api-key"),
            upstream_model_id="m",
        ),
    ])


# ---------------------------------------------------------------------------
# GET /v1/setup/first-bot (defaults)
# ---------------------------------------------------------------------------


def test_first_bot_defaults_prompt_comes_from_the_registry():
    resolver = _resolver("Operator-edited agent prompt")
    service = _service()
    with (
        patch.object(setup_routes, "get_service", return_value=service),
        patch("llm_bawt.prompts.registry.get_prompt_resolver", return_value=resolver) as get_resolver,
    ):
        response = _client().get("/v1/setup/first-bot")

    assert response.status_code == 200
    assert response.json() == {
        "default_system_prompt": "Operator-edited agent prompt",
        "bot_type": "agent",
        "agent_backend": "claude-code",
    }
    get_resolver.assert_called_once_with(service.config)
    resolver.resolve.assert_called_once_with(
        "setup.first_agent_prompt", scope_type="global", scope_id=None)


def test_first_bot_defaults_use_the_shipped_prompt_without_a_saved_one():
    resolver = MagicMock()
    resolver.resolve.return_value = None
    with (
        patch.object(setup_routes, "get_service", return_value=_service()),
        patch("llm_bawt.prompts.registry.get_prompt_resolver", return_value=resolver),
    ):
        response = _client().get("/v1/setup/first-bot")
    assert response.status_code == 200
    assert response.json()["default_system_prompt"] == shipped_body("setup.first_agent_prompt")


def test_wizard_keeps_no_route_table_or_model_writer_of_its_own():
    """Operator, TASK-1297: the wizard uses the admin code paths, not a parallel copy."""
    for name in ("FIRST_BOT_PROVIDERS", "first_bot_provider", "TenantSeeder", "get_adapter",
                 "_tool_eligibility", "_require_tool_capable", "_agent_profile_fields",
                 "DEFAULT_FIRST_BOT_PROMPT"):
        assert not hasattr(setup_routes, name), name
    paths = {route.path for route in setup_routes.router.routes}
    assert "/v1/setup/providers" not in paths


def test_first_agent_prompt_is_registered_with_an_owner_neutral_agent_default():
    # Operator identities are covered by the gate's general-use scan of the
    # prompt file; this test only pins the registration and fleet-neutral body.
    from llm_bawt.prompts.registry import PromptResolver

    definition = PromptResolver.definition_for("setup.first_agent_prompt")
    assert definition is not None and definition.category == "setup"
    body = definition.default_body()
    assert body.strip() and "agent" in body.lower()
    for forbidden in ("nova", "mira", "vex", "personal ai assistant"):
        assert forbidden.lower() not in body.lower()


# ---------------------------------------------------------------------------
# GET /v1/setup/agent-runtime
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("readiness", [
    _READY,
    BridgeReadiness(ready=False, backend="claude-code", instance=None, detail="no reply from the claude-code bridge within 5.0s"),
])
def test_agent_runtime_reports_probe_outcome_as_200(readiness):
    service = _service()
    probe = AsyncMock(return_value=readiness)
    with (
        patch.object(setup_routes, "get_service", return_value=service),
        patch.object(setup_routes, "check_agent_runtime", probe),
    ):
        response = _client().get("/v1/setup/agent-runtime")

    assert response.status_code == 200
    assert response.json() == readiness.to_dict()
    probe.assert_awaited_once_with(service.config)


# ---------------------------------------------------------------------------
# POST /v1/setup/seed (infrastructure only)
# ---------------------------------------------------------------------------


def test_setup_seed_uses_service_config_and_returns_report():
    service = _service()
    report = {"catalog_migration": {}, "prompts": {"created": [], "existing": []}}

    with (
        patch.object(setup_routes, "get_service", return_value=service),
        patch.object(setup_routes, "seed_tenant", return_value=report) as seed,
    ):
        response = _client().post("/v1/setup/seed")

    assert response.status_code == 200
    assert response.json() == {"ok": True, "report": report, "preferences": {}}
    seed.assert_called_once_with(service.config)


def test_setup_seed_persists_network_preferences():
    store = MagicMock()
    store.engine = MagicMock()

    with (
        patch.object(setup_routes, "get_service", return_value=_service()),
        patch.object(setup_routes, "get_runtime_settings_store", return_value=store),
        patch.object(setup_routes, "seed_tenant", return_value={}),
    ):
        response = _client().post(
            "/v1/setup/seed",
            json={
                "exposure": "public",
                "domains": ["App.Example.com", "app.example.com"],
            },
        )

    assert response.status_code == 200
    assert response.json()["preferences"] == {
        "tenant.exposure": "public",
        "tenant.domains": ["app.example.com"],
    }
    assert store.set_value.call_args_list == [
        (("global", "*", "tenant.exposure", "public"),),
        (("global", "*", "tenant.domains", ["app.example.com"]),),
    ]


def test_setup_seed_rejects_invalid_domains():
    response = _client().post("/v1/setup/seed", json={"domains": ["not a domain"]})
    assert response.status_code == 422


def test_setup_seed_reports_database_unavailable_as_503():
    with (
        patch.object(setup_routes, "get_service", return_value=_service()),
        patch.object(
            setup_routes,
            "seed_tenant",
            side_effect=RuntimeError("Tenant seed requires database credentials"),
        ),
    ):
        response = _client().post("/v1/setup/seed")

    assert response.status_code == 503
    assert response.json()["detail"] == "Tenant seed requires database credentials"


def test_setup_seed_hides_unexpected_internal_error():
    with (
        patch.object(setup_routes, "get_service", return_value=_service()),
        patch.object(setup_routes, "seed_tenant", side_effect=KeyError("secret detail")),
    ):
        response = _client().post("/v1/setup/seed")

    assert response.status_code == 500
    assert response.json()["detail"] == "Tenant seed failed"


# ---------------------------------------------------------------------------
# POST /v1/setup/first-bot
# ---------------------------------------------------------------------------


@contextmanager
def _first_bot_env(*, persist=None, runtime: BridgeReadiness = _READY, team=SetupCoordinators()):
    """Patch the route's collaborators; yield the mocks."""
    persist = persist or AsyncMock(return_value={"slug": "helper", "name": "Helper"})
    service = _service()
    probe = AsyncMock(return_value=runtime)
    with (
        patch.object(setup_routes, "get_service", return_value=service),
        patch.object(setup_routes, "check_agent_runtime", probe),
        patch.object(setup_routes, "_persist_bot_profile", persist),
        patch.object(setup_routes, "read_coordinators", return_value=team),
    ):
        yield SimpleNamespace(persist=persist, probe=probe, service=service)


def test_first_bot_happy_path_creates_agent_through_the_admin_writer():
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)

    assert response.status_code == 200, response.text
    env.probe.assert_awaited_once_with(env.service.config)
    payload = env.persist.call_args.args[0]
    assert env.persist.call_args.kwargs["create_only"] is True
    assert callable(env.persist.call_args.kwargs["on_create"])
    assert payload["slug"] == "helper"
    assert payload["endpoint_id"] == 7
    assert (payload["bot_type"], payload["agent_backend"]) == ("agent", "claude-code")
    assert payload["uses_tools"] is True and payload["uses_search"] is True
    body = response.json()
    assert body == {
        "ok": True,
        "bot": {"slug": "helper", "name": "Helper"},
        "runtime": _READY.to_dict(),
        "preferences": {},
    }


@pytest.mark.parametrize("local,tag,creates", [
    ({"coordinator"}, "coordinator", False), ({"captain"}, "captain", False), (set(), "coordinator", True)])
def test_custom_first_bot_is_the_new_installs_coordinator(local, tag, creates):
    """TASK-4069: a custom first bot is the only bot, so it coordinates."""
    team = SetupCoordinators(required=True, local_roles=frozenset(local))
    with _first_bot_env(team=team) as env:
        assert _client().post("/v1/setup/first-bot", json=_FIRST_BOT).status_code == 200
    assert env.persist.call_args.args[0]["tags"] == [tag]
    assert ("before_create" in env.persist.call_args.kwargs) is creates


def test_custom_bot_on_an_existing_install_gets_no_role():
    with _first_bot_env() as env:
        assert _client().post("/v1/setup/first-bot", json=_FIRST_BOT).status_code == 200
    assert "tags" not in env.persist.call_args.args[0]


_COMPANION = {"endpoint_id": 7, "slug": "luna", "name": "Luna", "companion": {"about": "Dry humor. Likes {braces}."},
              "first_job": {"timezone": "UTC"}}


@pytest.mark.parametrize("chat_endpoint", [9, None])
def test_a_companion_is_a_chat_bot_where_the_connection_runs_one_and_never_a_coordinator(chat_endpoint):
    team = SetupCoordinators(required=True, local_roles=frozenset({"coordinator"}))
    persist = AsyncMock(return_value={"slug": "luna"})
    down = BridgeReadiness(ready=False, backend="claude-code", instance=None, detail="no reply")
    with _first_bot_env(persist=persist, team=team, runtime=_READY if chat_endpoint is None else down), \
            patch.object(setup_routes.setup_connection, "chat_endpoint", return_value=chat_endpoint), \
            patch.object(setup_routes.first_run, "start") as start:
        response = _client().post("/v1/setup/first-bot?user_id=setup-owner", json=_COMPANION)
    assert response.status_code == 200, response.text
    payload, options = persist.call_args.args[0], persist.call_args.kwargs
    assert "tags" not in payload and payload["requires_memory"] and payload["uses_tools"]
    assert "You are Luna." in payload["system_prompt"] and "Dry humor. Likes {braces}." in payload["system_prompt"]
    style = shipped_body("companion.base")
    if chat_endpoint:  # needs no agent runtime
        assert (payload["bot_type"], payload["harness"], payload["endpoint_id"]) == ("chat", "chat", 9)
        assert "agent_backend" not in payload and style not in payload["system_prompt"]
        assert options["runtime_settings"] == {"companion_style": True}
    else:
        assert (payload["bot_type"], payload["agent_backend"], payload["endpoint_id"]) == ("agent", "claude-code", 7)
        assert style in payload["system_prompt"] and "runtime_settings" not in options
    assert start.call_args.kwargs["companion"] is True


@pytest.mark.parametrize("topic", ["space", None])
@pytest.mark.parametrize("already_there", [False, True])
def test_the_first_job_starts_for_the_signed_in_person(topic, already_there):
    persist = AsyncMock(side_effect=HTTPException(409, "exists") if already_there else None,
                        return_value={"slug": "helper"})
    store = MagicMock()
    with _first_bot_env(persist=persist), patch.object(setup_routes.first_run, "start") as start, \
            patch.object(setup_routes, "_record_first_default_bot"), \
            patch.object(setup_routes, "get_bot_profile_store", return_value=store):
        response = _client().post("/v1/setup/first-bot?user_id=setup-owner",
                                  json={**_FIRST_BOT, "first_job": {"topic": topic, "timezone": "UTC"}})
    assert response.status_code == (409 if already_there else 200), response.text
    start.assert_called_once()
    assert start.call_args.args[1] == "helper"
    assert start.call_args.kwargs["user_id"] == "setup-owner"
    assert start.call_args.kwargs["job"].topic == topic


@pytest.mark.parametrize(("existing_default", "env_default", "expected"), [
    (None, "", "helper"),
    ('"chosen"', "", "chosen"),
    ('"  "', "", "helper"),
    (None, "configured", None),
    # A default that names no saved bot gives way to the first one (TASK-4069).
    ('"gone"', "", "helper"),
    (None, "gone", "helper"),
])
def test_the_default_and_preferences_are_saved_with_the_first_bot(
    tmp_path, existing_default, env_default, expected,
):
    from sqlalchemy import create_engine, text

    engine = create_engine(f"sqlite:///{tmp_path / 'setup.db'}")
    with engine.begin() as conn:
        conn.execute(text("""CREATE TABLE runtime_settings (
            scope_type TEXT, scope_id TEXT, key TEXT, value_json TEXT, updated_at TIMESTAMP,
            PRIMARY KEY (scope_type, scope_id, key)
        )"""))
        conn.execute(text("CREATE TABLE bot_profiles (slug TEXT)"))
        conn.execute(text("INSERT INTO bot_profiles VALUES ('chosen'), ('configured')"))
        if existing_default is not None:
            conn.execute(text("INSERT INTO runtime_settings VALUES ('global', '*', 'default_bot', :value, NULL)"),
                         {"value": existing_default})
    observed = []

    async def persist(payload, *, create_only, on_create):
        assert create_only
        with engine.begin() as conn:
            on_create(conn, SimpleNamespace(slug=payload["slug"]))
        with engine.connect() as conn:
            rows = conn.execute(text("SELECT key, value_json FROM runtime_settings"))
            observed.append({key: value for key, value in rows})
        return {"slug": payload["slug"]}

    with (
        _first_bot_env(persist=AsyncMock(side_effect=persist)) as env,
        patch.object(setup_routes, "get_runtime_settings_store", return_value=MagicMock()),
    ):
        env.service.config.DEFAULT_BOT = env_default
        response = _client().post("/v1/setup/first-bot?user_id=setup-owner",
                                  json={**_FIRST_BOT, "exposure": "private"})
    assert response.status_code == 200, response.text
    assert observed == [{"tenant.exposure": '"private"', **({"default_bot": f'"{expected}"'} if expected else {})}]
    engine.dispose()


def test_a_first_job_needs_a_signed_in_person():
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot", json={**_FIRST_BOT, "first_job": {"topic": "space", "timezone": "America/New_York"}})
    assert response.status_code == 403
    env.persist.assert_not_awaited()


def test_first_bot_saves_chosen_avatar_and_color():
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot",
                                  json={**_FIRST_BOT, "color": "violet", "avatar": "emoji:🦊"})

    assert response.status_code == 200, response.text
    payload = env.persist.call_args.args[0]
    assert (payload["color"], payload["avatar"]) == ("violet", "emoji:🦊")


def test_first_bot_without_identity_leaves_automatic_look():
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot", json={**_FIRST_BOT, "avatar": ""})

    assert response.status_code == 200, response.text
    payload = env.persist.call_args.args[0]
    assert "color" not in payload and "avatar" not in payload


def test_first_bot_rejects_oversized_identity_fields():
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot", json={**_FIRST_BOT, "color": "x" * 65})

    assert response.status_code == 422
    env.persist.assert_not_awaited()


@pytest.mark.parametrize("access_path_key", list(ROUTES))
def test_admin_writer_settles_first_bot_harness_on_every_route(access_path_key):
    """The payload first-bot builds, run through the real profile validation."""
    vendor, protocol, harness = ROUTES[access_path_key]
    service = _service()
    service.config.ensure_model_catalog.return_value = _catalog(access_path_key, vendor=vendor, protocol=protocol)
    seen: dict = {}

    async def _persist(payload, *, create_only, on_create):
        bot_profile_validation._validate_profile_payload(payload)
        seen.update(payload)
        return {"slug": payload["slug"]}

    with (
        _first_bot_env(persist=AsyncMock(side_effect=_persist)),
        patch.object(bot_profile_validation, "get_service", return_value=service),
    ):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)

    assert response.status_code == 200, response.text
    assert (seen["harness"], seen["agent_backend"], seen["endpoint_id"]) == (harness, "claude-code", 7)
    assert seen["default_model"] == "m"


@pytest.mark.parametrize(("catalog", "detail"), [
    (_catalog("openai-api", vendor="openai", protocol="chat-completions"),
     "endpoint_id=7 access_path=openai-api is incompatible with harness=claude-code; choose a compatible model route"),
    (_catalog("xai-responses", vendor="xai", protocol="responses", endpoint_id=8),
     "Unknown model endpoint id: 7"),
])
def test_admin_writer_refusals_reach_the_wizard_as_422(catalog, detail):
    service = _service()
    service.config.ensure_model_catalog.return_value = catalog

    async def _persist(payload, *, create_only, on_create):
        bot_profile_validation._validate_profile_payload(payload)
        raise AssertionError("validation should have refused")

    with (
        _first_bot_env(persist=AsyncMock(side_effect=_persist)),
        patch.object(bot_profile_validation, "get_service", return_value=service),
    ):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)

    assert response.status_code == 422
    assert response.json()["detail"] == detail


def test_first_bot_refuses_when_agent_runtime_not_ready():
    down = BridgeReadiness(ready=False, backend="claude-code", instance=None,
                           detail="no reply from the claude-code bridge within 5.0s")
    with _first_bot_env(runtime=down) as env:
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)

    assert response.status_code == 503
    assert response.json()["detail"] == "Agent runtime not ready: no reply from the claude-code bridge within 5.0s"
    env.persist.assert_not_called()


@pytest.mark.parametrize("override", [
    {"slug": "Bad Slug"},
    {"system_prompt": ""},
    {"endpoint_id": 0},
    {"endpoint_id": None},
])
def test_first_bot_validates_request_shape(override):
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot", json={**_FIRST_BOT, **override})
    assert response.status_code == 422
    env.probe.assert_not_awaited()


def test_first_bot_ignores_legacy_route_fields_and_client_harness():
    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot", json={
            **_FIRST_BOT, "provider_id": "xai", "model_id": "grok-4.3", "harness": "chat",
        })
    assert response.status_code == 200, response.text
    assert env.persist.call_args.args[0]["harness"] == "claude-code"


def test_first_bot_passes_through_duplicate_slug_conflict():
    persist = AsyncMock(side_effect=HTTPException(status_code=409, detail="Bot 'helper' already exists"))
    with _first_bot_env(persist=persist):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)

    assert response.status_code == 409
    assert response.json()["detail"] == "Bot 'helper' already exists"


def test_first_bot_persists_preferences_and_an_older_client_starts_no_first_job():
    conn = object()

    async def _persist(payload, *, create_only, on_create):
        on_create(conn, SimpleNamespace(slug=payload["slug"]))
        return {"slug": payload["slug"]}

    with (
        _first_bot_env(persist=AsyncMock(side_effect=_persist)) as env,
        patch.object(setup_routes, "_write_first_bot_settings") as write,
        patch.object(setup_routes.first_run, "start") as choice,
    ):
        response = _client().post(
            "/v1/setup/first-bot",
            json={**_FIRST_BOT, "exposure": "private", "voice_enabled": True},
        )

    assert response.status_code == 200
    preferences = {"tenant.exposure": "private"}
    assert response.json()["preferences"] == preferences
    write.assert_called_once_with(conn, env.service.config, "helper", preferences)
    choice.assert_not_called()


def test_failed_bot_create_stores_no_preferences():
    persist = AsyncMock(side_effect=HTTPException(status_code=422, detail="nope"))
    with (
        _first_bot_env(persist=persist),
        patch.object(setup_routes, "_write_first_bot_settings") as write,
    ):
        response = _client().post("/v1/setup/first-bot", json={**_FIRST_BOT, "exposure": "private"})
    assert response.status_code == 422
    write.assert_not_called()


def test_first_bot_audit_names_the_proxy_bound_user():
    """TASK-1610: the wizard's create records who ran it, not ``api``."""
    from llm_bawt.bot_profile_changes import CHANGED_BY

    with _first_bot_env() as env:
        response = _client().post("/v1/setup/first-bot?user_id=fixture-user", json=_FIRST_BOT)

    assert response.status_code == 200, response.text
    assert env.persist.call_args.args[0][CHANGED_BY] == "fixture-user"


# TASK-2404: the first bot becomes the default; a partial setup recovers on retry.


def _default_store() -> MagicMock:
    return MagicMock()


def _profiles(existing: bool) -> MagicMock:
    profiles = MagicMock()
    profiles.get.return_value = object() if existing else None
    return profiles


def test_retry_after_partial_setup_records_default_then_keeps_409():
    store = _default_store()
    persist = AsyncMock(side_effect=HTTPException(status_code=409, detail="Bot 'helper' already exists"))
    with (
        _first_bot_env(persist=persist),
        patch.object(setup_routes, "get_bot_profile_store", return_value=_profiles(True)),
        patch.object(setup_routes, "get_runtime_settings_store", return_value=store),
        patch.object(setup_routes, "optional_default_bot_id", return_value=None),
    ):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)
    assert response.status_code == 409
    store.set_value.assert_called_once_with("global", "*", "default_bot", "helper")


def test_retry_conflict_keeps_an_existing_default():
    store = _default_store()
    persist = AsyncMock(side_effect=HTTPException(status_code=409, detail="exists"))
    with (
        _first_bot_env(persist=persist),
        patch.object(setup_routes, "get_bot_profile_store", return_value=_profiles(True)),
        patch.object(setup_routes, "get_runtime_settings_store", return_value=store),
        patch.object(setup_routes, "optional_default_bot_id", return_value="chosen"),
    ):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)
    assert response.status_code == 409
    store.set_value.assert_not_called()


def test_other_create_errors_record_no_default():
    store = _default_store()
    persist = AsyncMock(side_effect=HTTPException(status_code=422, detail="nope"))
    with (
        _first_bot_env(persist=persist),
        patch.object(setup_routes, "get_runtime_settings_store", return_value=store),
        patch.object(setup_routes, "optional_default_bot_id", return_value=None),
    ):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)
    assert response.status_code == 422
    store.set_value.assert_not_called()


def test_conflict_without_a_saved_profile_records_no_default():
    """Retired/retained identities and busy admission also 409 before any save."""
    store = _default_store()
    persist = AsyncMock(side_effect=HTTPException(status_code=409, detail="retained data"))
    with (
        _first_bot_env(persist=persist),
        patch.object(setup_routes, "get_bot_profile_store", return_value=_profiles(False)),
        patch.object(setup_routes, "get_runtime_settings_store", return_value=store),
        patch.object(setup_routes, "optional_default_bot_id", return_value=None),
    ):
        response = _client().post("/v1/setup/first-bot", json=_FIRST_BOT)
    assert response.status_code == 409
    store.set_value.assert_not_called()
