"""Offline deployment rendering: never contact Docker, Redis, bots or auth."""

from copy import deepcopy
from pathlib import Path

import pytest
import yaml

from agent_bridge.house_pool import (
    count_pool, render_bundle, render_compose, render_routes, validate_houses, validate_pool,
)

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def config():
    return {
        "image": "example-house:test",
        "base_image": "example-bridge@sha256:" + "a" * 64,
        "memory": "4g",
        "preview_network": "example-frontend",
        "service_token_volume": "example-service-token",
        "frontend_env_file": "/private/house-frontend.env",
        "houses": [
            {"id": "h1", "harness": "claude-code", "origin": "https://dev1.example.test"},
            {"id": "h2", "harness": "codex", "origin": "https://dev2.example.test"},
        ],
    }


@pytest.fixture
def template():
    return {"http": {"routers": {
        "frontend": {
            "rule": "Host(`dev.example.test`)", "priority": 10,
            "entryPoints": ["web"], "service": "frontend",
        },
        "frontend-api": {
            "rule": "(Host(`dev.example.test`)) && (PathPrefix(`/api/auth`) || PathPrefix(`/api/chat`))",
            "priority": 200, "entryPoints": ["web"], "service": "frontend",
        },
        "backend": {"rule": "PathPrefix(`/api`)", "priority": 100, "service": "backend"},
    }}}


def test_zero_pool_is_opt_in_and_resource_free():
    assert render_compose({}, ROOT / "docker-compose.yml") == {"services": {}}
    assert render_routes({}, {}) == {"http": {"routers": {}, "services": {}}}


def test_count_renderer_uses_one_count_without_mutating_settings(config, template):
    config.pop("houses")
    before = deepcopy(config)
    bundle = render_bundle({
        "count": 3, "pool": config, "origin_template": "https://{id}.example.test",
        "base_compose": str(ROOT / "docker-compose.yml"),
        "route_template": yaml.safe_dump(template),
    })
    assert config == before
    assert [h["id"] for h in bundle["pool"]["houses"]] == ["h1", "h2", "h3"]
    assert bundle["pool"]["houses"][2]["origin"] == "https://h3.example.test"
    assert set(bundle["compose"]["services"]) == {"house-h1", "house-h2", "house-h3"}
    assert len(bundle["routes"]["http"]["routers"]) == 6
    assert count_pool({}, 0, "") == {"houses": []}


@pytest.mark.parametrize("count", [-1, 17, True, "3"])
def test_count_renderer_refuses_invalid_counts(config, count):
    config.pop("houses")
    with pytest.raises(ValueError):
        count_pool(config, count, "https://{id}.example.test")


def test_count_renderer_refuses_second_house_list_or_repeated_origin(config):
    with pytest.raises(ValueError, match="houses list"):
        count_pool(config, 3, "https://{id}.example.test")
    config.pop("houses")
    with pytest.raises(ValueError, match="unique"):
        count_pool(config, 2, "https://shared.example.test")


def test_count_bundle_preserves_aliases_voice_route_and_environment(config, template):
    config.pop("houses")
    config["preview_aliases"] = {
        "h1": ["old-one.example.test"], "h2": ["old-two.example.test"],
    }
    api = template["http"]["routers"]["frontend-api"]
    api["rule"] = api["rule"].replace(
        "PathPrefix(`/api/chat`)", "PathPrefix(`/api/chat`) || PathPrefix(`/api/v1`)")
    before = deepcopy(config)
    bundle = render_bundle({
        "count": 3, "pool": config, "origin_template": "https://{id}.example.test",
        "base_compose": str(ROOT / "docker-compose.yml"),
        "route_template": yaml.safe_dump(template),
    })
    for index in (1, 2, 3):
        service = f"house-h{index}"
        for suffix in ("frontend", "frontend-api"):
            rule = bundle["routes"]["http"]["routers"][f"{service}-{suffix}"]["rule"]
            assert f"Host(`h{index}.example.test`)" in rule
            aliases = config["preview_aliases"].get(f"h{index}", [])
            for alias in aliases:
                assert f"Host(`{alias}`)" in rule
            for other in {"old-one.example.test", "old-two.example.test"} - set(aliases):
                assert other not in rule
        assert "PathPrefix(`/api/v1`)" in bundle["routes"]["http"]["routers"][
            f"{service}-frontend-api"]["rule"]
        rendered = bundle["compose"]["services"][service]
        assert rendered["env_file"] == [config["frontend_env_file"]]
        assert rendered["environment"]["BAWTHUB_VOICE_PROXY_TOKEN_FILE"] == (
            "/run/bawthub-service-token/token")
        assert rendered["environment"]["BAWTHUB_LLM_URL"] == "http://app:8642"
    assert config == before
    smaller = count_pool(config, 1, "https://{id}.example.test")
    routes = render_routes(smaller, template)["http"]["routers"]
    assert len(routes) == 2
    assert all("old-two.example.test" not in row["rule"] for row in routes.values())
    assert render_routes(count_pool(config, 0, ""), {})["http"]["routers"] == {}


@pytest.mark.parametrize("aliases", [
    [], {"BAD": []}, {"h1": "old.example.test"}, {"h1": [None]},
    {"h1": ["https://old.example.test"]}, {"h1": ["old.example.test:443"]},
    {"h1": ["old.example.test`) || PathPrefix(`/"]},
    {"h1": ["old.example.test", "old.example.test"]},
    {"h1": ["old.example.test"], "h2": ["old.example.test"]},
    {"h1": ["dev2.example.test"]},
])
def test_preview_aliases_refuse_invalid_or_ambiguous_hosts(config, aliases):
    config["preview_aliases"] = aliases
    with pytest.raises(ValueError, match="aliases|unique"):
        validate_pool(config)


def test_one_definition_supports_either_command(config):
    before = deepcopy(config)
    rendered = render_compose(config, ROOT / "docker-compose.yml")
    claude, codex = rendered["services"].values()
    assert claude["command"] == ["python", "-m", "claude_code_bridge"]
    assert codex["command"] == ["python", "-m", "codex_bridge"]
    for name, service in rendered["services"].items():
        assert service["extends"] == {
            "file": str(ROOT / "docker-compose.yml"), "service": "claude-code-bridge",
        }
        assert service["environment"]["BAWT_HOUSE"] == name.removeprefix("house-")
        assert service["environment"]["CODEX_MODEL"] == ""
        assert service["environment"]["CODEX_BIN"].endswith("/codex}")
        assert service["environment"]["CODEX_BRIDGE_HEALTH_PORT"] == "8681"
        # TASK-3216: a house runs the mansion bridge's own image.
        assert "image" not in service
        assert "build" not in service
        assert service["init"] is True
        assert service["mem_limit"] == "4g"
        assert "cgroup_parent" not in service
        assert "ports" not in service
        assert service["networks"] == ["default", "house-previews"]
        assert "${HOME}/.codex/sessions:/home/bridge/.codex/sessions" in service["volumes"]
        assert f"{ROOT}/src:/app/src" in service["volumes"]
        assert service["env_file"] == ["/private/house-frontend.env"]
    assert rendered["networks"]["house-previews"]["external"] is True
    assert rendered["volumes"]["house-service-token"]["external"] is True
    assert config == before


def test_mansion_parent_supplies_identical_session_paths():
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    parent = base["services"]["claude-code-bridge"]
    assert "${HOME}/dev:/home/bridge/dev" in parent["volumes"]
    assert "${HOME}/dev:${HOME}/dev" in parent["volumes"]
    assert "${HOME}/.config/claude-code-bridge:/home/bridge/.claude" in parent["volumes"]
    assert "${HOME}/.config/claude-code-bridge/.claude.json:/home/bridge/.claude.json" in parent["volumes"]


def test_effective_dev_account_mount_preserved(config):
    dev = yaml.safe_load((ROOT / "docker-compose.dev.yml").read_text())
    account = "${BRIDGE_GIT_CONFIG_DIR:-${HOME}/.config/bawthub-git/bridge}:/home/bridge/.config/bawthub-git:ro"
    assert account in dev["services"]["claude-code-bridge"]["volumes"]
    for service in render_compose(config, ROOT / "docker-compose.yml")["services"].values():
        assert account in service["volumes"]


def test_repos_viewer_gets_read_only_dev_tree(config):
    for service in render_compose(config, ROOT / "docker-compose.yml")["services"].values():
        assert "${HOME}/dev:/repos:ro" in service["volumes"]
        assert service["environment"]["REPOS_HOST_ROOT"] == "${HOME}/dev"


def test_preview_db_url_is_injected_not_read_from_the_env_file(config):
    """TASK-2386: null overrides the frontend env file's value with Compose's
    environment (the secrets volume), so the file need not hold it."""
    for service in render_compose(config, ROOT / "docker-compose.yml")["services"].values():
        assert service["environment"]["DATABASE_URL"] == ""
        assert service["environment"]["DATABASE_URL_FILE"] == "/run/secrets/DATABASE_URL"


def test_parent_limits_and_per_house_override(config):
    config["cgroup_parent"] = "tenant-agents.slice"
    config["houses"][1]["memory"] = "6144m"
    services = render_compose(config, ROOT / "docker-compose.yml")["services"]
    assert services["house-h1"]["cgroup_parent"] == "tenant-agents.slice"
    assert services["house-h2"]["mem_limit"] == "6144m"


def _mib(size: str) -> int:
    value, unit = int(size[:-1]), size[-1]
    return value * {"m": 1, "g": 1024}[unit]


def test_tenant_scratch_is_capped_tmpfs_under_the_house_limit(config):
    base = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    shared = {v["target"] if isinstance(v, dict) else v.split(":")[1]
              for v in base["services"]["claude-code-bridge"]["volumes"]}
    for service in render_compose(config, ROOT / "docker-compose.yml")["services"].values():
        mounts = {entry.split(":", 1)[0]: dict(
            (opt.split("=", 1) + [True])[:2] for opt in entry.split(":", 1)[1].split(","))
            for entry in service["tmpfs"]}
        # Cached tool executables (pre-commit hooks) must run from ~/.cache.
        assert mounts["/home/bridge/.cache"].get("exec") is True
        assert set(mounts) == {"/tmp", "/home/bridge/.cache", "/home/bridge/.config",
                               "/home/bridge/.codex", "/home/bridge/.npm"}
        # The restart-surviving container layer is read-only: a tenant write
        # anywhere else (~/tenant-marker, ~/.local/...) fails, never persists.
        assert service["read_only"] is True
        # Image tools under ~/.local and every shared mount stay as they are.
        assert "/home/bridge/.local" not in mounts and not shared & set(mounts)
        assert sum(_mib(m["size"]) for m in mounts.values()) < _mib("4g") // 2
        for path, opts in mounts.items():
            if path != "/tmp":
                assert (opts["uid"], opts["gid"]) == ("1001", "1001")
        # Shared Codex state still binds on top of the scratch ~/.codex.
        assert "${HOME}/.codex/sessions:/home/bridge/.codex/sessions" in service["volumes"]


def test_preview_auth_comes_only_from_the_shared_frontend_env(config):
    # TASK-2135: a preview signs in exactly like the shared dev site; the
    # renderer never forces sessions or a per-house auth origin.
    services = render_compose(config, ROOT / "docker-compose.yml")["services"]
    for service in services.values():
        env = service["environment"]
        assert "BAWTHUB_AUTH_URL" not in env
        assert "BAWTHUB_AUTH_SESSIONS" not in env
        assert service["env_file"] == [config["frontend_env_file"]]
        assert env["BAWT_HOUSE_PREVIEW"] == "on"
        assert env["npm_config_store_dir"] == "/home/bridge/dev/.pnpm-store"
        assert env["BAWTHUB_LLM_URL"] == "http://app:8642"
        assert env["BAWTHUB_SERVICE_TOKEN_FILE"] == "/run/bawthub-service-token/token"
        assert env["DATABASE_URL"] == ""  # never a value; a bound file (TASK-2842)


def test_routes_clone_owning_api_prefixes_and_leave_voice_shared(config, template):
    before = deepcopy(template)
    routes = render_routes(config, template)["http"]
    assert len(routes["routers"]) == 4
    assert len(routes["services"]) == 2
    for index in (1, 2):
        prefix = f"house-h{index}"
        page = routes["routers"][prefix + "-frontend"]
        api = routes["routers"][prefix + "-frontend-api"]
        assert page["rule"] == f"Host(`dev{index}.example.test`)"
        assert api["priority"] == 200
        assert api["service"] == prefix
        assert "PathPrefix(`/api/auth`)" in api["rule"]
        assert "PathPrefix(`/api/chat`)" in api["rule"]
        assert "PathPrefix(`/api`)" not in api["rule"]
        assert routes["services"][prefix]["loadBalancer"]["servers"] == [
            {"url": f"http://{prefix}:5173"},
        ]
    assert template == before


def test_routes_require_unambiguous_host_rule(config, template):
    template["http"]["routers"]["frontend-api"]["rule"] = "PathPrefix(`/api/auth`)"
    with pytest.raises(ValueError, match="exactly one Host"):
        render_routes(config, template)


@pytest.mark.parametrize("house_id", ["", "H1", "h_1", "-h", "a" * 32, "h\n", None])
def test_invalid_house_ids(config, house_id):
    config["houses"][0]["id"] = house_id
    with pytest.raises(ValueError, match="house id"):
        validate_pool(config)


@pytest.mark.parametrize("origin", [
    "https://dev1.example.test/path",
    "https://dev1.example.test:443", "http://dev1.example.test:80",
    "http://host.example.test:0", "http://host.example.test:99999",
    "ftp://dev1.example.test", "https://user@dev1.example.test",
    "https://dev1.example.test?x=1", "https://dev1.example.test/#x",
    "https://dev1..example.test", "https://-dev.example.test", None,
])
def test_invalid_preview_origin(config, origin):
    config["houses"][0]["origin"] = origin
    with pytest.raises(ValueError):
        validate_pool(config)


def test_tenant_pool_previews_on_ports_of_one_http_origin():
    """TASK-2129: a self-hosted tenant ships only houses; previews are ports."""
    tenant = {"houses": [
        {"id": "h1", "harness": "claude-code", "origin": "http://10.0.0.20:3101", "memory": "3g"},
        {"id": "h2", "harness": "claude-code", "origin": "http://10.0.0.20:3102/", "memory": "3g"},
    ]}
    houses = validate_houses(tenant)
    assert [h["origin"] for h in houses] == ["http://10.0.0.20:3101", "http://10.0.0.20:3102"]
    with pytest.raises(ValueError, match="preview_network"):
        validate_pool(tenant)  # the echo renderers still need their deployment keys
    tenant["houses"][1]["origin"] = "http://10.0.0.20:3101"
    with pytest.raises(ValueError, match="unique"):
        validate_houses(tenant)


def test_routes_refuse_ported_or_http_origins(config, template):
    for origin in ("http://dev1.example.test", "https://dev1.example.test:8443"):
        config["houses"][0]["origin"] = origin
        validate_pool(config)
        with pytest.raises(ValueError, match="bare HTTPS"):
            render_routes(config, template)


@pytest.mark.parametrize("memory", ["0", 0, -1, "", None, "unlimited", "0g", "4g\n"])
def test_uncapped_or_invalid_house_rejected(config, memory):
    config["memory"] = memory
    with pytest.raises(ValueError, match="memory"):
        validate_pool(config)


@pytest.mark.parametrize("field", ["id", "origin"])
def test_duplicate_slot_or_hostname_rejected(config, field):
    config["houses"][1][field] = config["houses"][0][field]
    with pytest.raises(ValueError, match="unique"):
        validate_pool(config)


def test_bad_harness_and_unknown_config_fail_closed(config):
    config["houses"][0]["harness"] = "python -m arbitrary"
    with pytest.raises(ValueError, match="harness"):
        validate_pool(config)
    config["houses"][0]["harness"] = "codex"
    config["house_count_typo"] = 3
    with pytest.raises(ValueError, match="documented keys"):
        validate_pool(config)


def test_launcher_has_no_schema_or_backend_startup():
    script = (ROOT / "docker" / "house-preview").read_text()
    assert "exec python -m agent_bridge.house_preview_supervisor use" in script
    assert "BAWTHUB_AUTH_SESSIONS" not in script
    from agent_bridge.house_preview_supervisor import PAIR
    pair = " ".join(PAIR)
    assert "--strictPort" in pair and "vite --host 0.0.0.0" in pair
    assert "tsx watch server/index.ts" in pair
    assert "db:push" not in pair and "migrate" not in pair
    assert "db:push" not in script
    assert "db:migrate" not in script
    assert "uvicorn" not in script


def test_tenant_bridge_image_ships_the_preview_launcher():
    dockerfile = (ROOT / "Dockerfile.agent-bridge").read_text()
    assert "COPY docker/house-preview /usr/local/bin/house-preview" in dockerfile


def test_bridge_image_keeps_house_tests_separate_from_harness_environment():
    # TASK-3216: houses run the bridge image, which carries the test env.
    assert not (ROOT / "Dockerfile.house").exists()
    dockerfile = (ROOT / "Dockerfile.agent-bridge").read_text()
    assert "COPY uv.lock README.md LICENSE /app/" in dockerfile
    assert "UV_PROJECT_ENVIRONMENT=/opt/house-tests uv sync --frozen --no-dev" in dockerfile
    assert "--extra dev --extra service --extra mcp --extra search" in dockerfile
    assert "ln -s /opt/house-tests/bin/pytest /usr/local/bin/pytest" in dockerfile
    assert "chown -R bridge:bridge /app /opt/house-tests" in dockerfile
    # The harness venv stays the constraints-pinned one.
    assert dockerfile.index("agent-bridge-constraints.txt") < dockerfile.index("uv sync")


def test_house_build_context_includes_required_package_readme():
    ignored = (ROOT / ".dockerignore").read_text().splitlines()
    assert ignored.index("!README.md") > ignored.index("*.md")
    for path in (
        "pyproject.toml", "setup.cfg", "uv.lock", "README.md", "LICENSE", "docker/house-preview",
    ):
        assert (ROOT / path).is_file()
