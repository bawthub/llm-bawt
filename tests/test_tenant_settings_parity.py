"""Settings our own stack turns on reach installed tenants too (TASK-3813).

Features worked only on the development host because this ``docker-compose.yml``
set a variable the tenant stack never did. The tenant stack lives in the bawthub
repository (``deploy/compose``), so every variable given to the app or the agent
bridge here must be listed below: either the tenant stack sets it, or the reason
a tenant works without it. A new variable fails until someone decides.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]

TENANT_SETS = "set by bawthub deploy/compose or its bootstrap.sh"

SETTINGS: dict[str, dict[str, tuple[str, ...]]] = {
    "app": {
        TENANT_SETS: (
            "BAWTHUB_BROWSER_CHECK_INTERNAL_URL", "BAWTHUB_BROWSER_CHECK_ORIGIN",
            "BAWTHUB_SERVICE_TOKEN_EXPORT_FILE", "BAWTHUB_SERVICE_TOKEN_EXPORT_UID",
            "BAWTHUB_TASK_ASSOCIATION_INTERNAL_URL", "BAWT_HOUSE_POOL_FILE",
            "BRIDGE_BOT_SECRETS_TOKEN_EXPORT_FILE", "BRIDGE_GIT_CREDENTIAL_TOKEN_EXPORT_FILE",
            "BRIDGE_TOKEN_EXPORT_UID", "CLAUDE_CODE_SKILLS_PATH",
            "CRAWL4AI_API_TOKEN_BRIDGE_EXPORT_FILE", "CRAWL4AI_API_TOKEN_EXPORT_FILE",
            "CRAWL4AI_API_TOKEN_EXPORT_UID", "CRAWL4AI_API_TOKEN_FILE",
            "LLM_BAWT_ALLOWED_HOSTS", "LLM_BAWT_API_AUTH_MODE", "LLM_BAWT_API_KEY_EXPORTS",
            "LLM_BAWT_API_KEY_FILE", "LLM_BAWT_MCP_AUTH_MODE",
            "LLM_BAWT_CRAWL4AI_URL", "LLM_BAWT_HOST_GUARD", "LLM_BAWT_MCP_ALLOWED_HOSTS",
            "LLM_BAWT_MCP_OAUTH_INTROSPECT_URL",
            "LLM_BAWT_POSTGRES_DATABASE", "LLM_BAWT_POSTGRES_HOST",
            "LLM_BAWT_POSTGRES_PASSWORD_FILE", "LLM_BAWT_POSTGRES_PORT", "LLM_BAWT_POSTGRES_USER",
            "LLM_BAWT_PUBLIC_ORIGIN", "LLM_BAWT_SECRET_KEY_FILE", "LLM_BAWT_SERVICE_HOST",
            "LLM_BAWT_WORKSPACE_BRIDGE_URL", "LOCAL_MODEL_EMBED_URL",
            "SKILL_SOURCES_CURRENT", "SKILL_SOURCES_ROOT",
        ),
        "a tenant uses another name or route for the same thing": (
            "ANTHROPIC_API_KEY_FILE",  # provider keys are connected in the app
            "BRIDGE_BROKER_TOKEN_EXPORT_FILE",  # BRIDGE_CLAUDE_TOKEN_SECRET
            "CLAUDE_USAGE_CREDENTIALS_MODE", "CLAUDE_USAGE_CREDENTIALS_PATH",
            "LLM_BAWT_REDIS_URL_FILE",  # LLM_BAWT_REDIS_URL
            "POSTGRES_DATABASE", "POSTGRES_HOST", "POSTGRES_PASSWORD_FILE", "POSTGRES_PORT",
            "POSTGRES_USER", "PGSSLMODE",
        ),
        "the code default is right for a tenant": (
            "LLM_BAWT_AGENT_ORIGIN", "LLM_BAWT_HISTORY_DURATION_SECONDS",
            "LLM_BAWT_HISTORY_RELOAD_TTL_SECONDS", "LLM_BAWT_LOG_DIR", "LLM_BAWT_LOG_PREFIX",
            "LLM_BAWT_MCP_SERVER_URL", "LLM_BAWT_MODEL_CACHE_DIR", "LLM_BAWT_S3_FALLBACK_FS",
            "LLM_BAWT_SEARCH_PROVIDER", "LLM_BAWT_SERVICE_PORT", "LLM_BAWT_STORAGE_BACKEND",
            "LLM_BAWT_USE_SERVICE", "SERVICE_PORT",
        ),
        "optional integration or access the owner sets up": (
            "LLM_BAWT_ALLOWED_ORIGINS", "LLM_BAWT_HA_MCP_TIMEOUT", "LLM_BAWT_HA_MCP_TOOL_EXCLUDE",
            "LLM_BAWT_HA_NATIVE_MCP_URL", "LLM_BAWT_MCP_OAUTH_ISSUER",
            "LLM_BAWT_MCP_OAUTH_PRINCIPALS", "LLM_BAWT_MCP_OAUTH_RESOURCE",
            "LLM_BAWT_NEXTCLOUD_URL", "LLM_BAWT_REDDIT_CLIENT_ID",
            "LLM_BAWT_REDDIT_CLIENT_SECRET_FILE", "LLM_BAWT_REDDIT_USER_AGENT",
            "LLM_BAWT_TALK_PROVISIONER_TOKEN_FILE", "LLM_BAWT_TALK_PROVISIONER_URL",
            "LLM_BAWT_VOICE_BACKEND_ORIGINS",
        ),
        "this host's own operations, logging or library tuning": (
            "LLM_BAWT_API_AUTH_MODE_FORCE", "LLM_BAWT_MCP_AUTH_MODE_FORCE",
            "BRIDGE_VAULT_TOKEN_EXPORT_FILE", "BRIDGE_VAULT_TOKEN_HOST_EXPORT_FILE",
            "HF_HUB_DISABLE_PROGRESS_BARS", "LLM_BAWT_DEBUG_TURN_LOG",
            "LLM_BAWT_LLAMA_CPP_FLASH_ATTN", "LLM_BAWT_LLAMA_CPP_N_BATCH",
            "LLM_BAWT_LLAMA_CPP_N_CTX", "LLM_BAWT_LLAMA_CPP_N_GPU_LAYERS",
            "LLM_BAWT_OPS_RECEIPT_VOLUME", "LLM_BAWT_OPS_WORKER_IMAGE",
            "LLM_BAWT_PROMETHEUS_METRICS", "PYTHONDONTWRITEBYTECODE", "PYTHONPYCACHEPREFIX",
            "TOKENIZERS_PARALLELISM", "TRANSFORMERS_NO_ADVISORY_WARNINGS",
            "TRANSFORMERS_VERBOSITY",
        ),
        "KNOWN GAP: code must not depend on it (TASK-3807, TASK-3812)": ("LLM_BAWT_DEFAULT_USER",),
        "not confirmed either way by the TASK-3810 audit": (
            "LLM_BAWT_DEFAULT_BOT", "LLM_BAWT_DEFAULT_MODEL_ALIAS",
        ),
    },
    "claude-code-bridge": {
        TENANT_SETS: (
            "BRIDGE_BOT_SECRETS_TOKEN_FILE", "BRIDGE_GIT_CREDENTIAL_TOKEN_FILE",
            "CLAUDE_CODE_BAWTHUB_MCP_URL", "CLAUDE_CODE_SKILLS_PATH", "CRAWL4AI_API_TOKEN_FILE",
            "ENABLE_TOOL_SEARCH", "LLM_BAWT_API_KEY_FILE", "LLM_BAWT_API_URL",
            "LLM_BAWT_SERVICE_HOST", "SKILL_SOURCES_CURRENT",
        ),
        "a tenant uses another name or route for the same thing": (
            "ANTHROPIC_API_KEY_FILE",  # provider keys come from the app's broker
            "BRIDGE_BROKER_TOKEN_FILE",  # BRIDGE_CLAUDE_TOKEN_SECRET
            "LLM_BAWT_REDIS_URL_FILE",  # REDIS_URL
        ),
        "the code default is right for a tenant": (
            "CLAUDE_CODE_BRIDGE_LOG_LEVEL", "CLAUDE_CODE_CRAWL4AI_MCP_URL", "CLAUDE_CODE_CWD",
            "CLAUDE_CODE_PERMISSION_MODE", "CLAUDE_CODE_PLAYWRIGHT_MCP_URL",
            "LLM_BAWT_CLAUDE_BACKGROUND_TASKS", "LLM_BAWT_HARNESS_TELEMETRY",
        ),
        "optional integration the owner sets up": (
            "LOCAL_ANTHROPIC_API_KEY_FILE", "LOCAL_ANTHROPIC_BASE_URL",
        ),
        "this host's own operations or development": (
            "BAWT_WT_DEV_ROOT", "BRIDGE_VAULT_TOKEN_FILE", "PYTHONPYCACHEPREFIX", "UV_CACHE_DIR",
            "UV_LINK_MODE",
        ),
    },
}


def _names(service: str) -> set[str]:
    document = yaml.safe_load((ROOT / "docker-compose.yml").read_text())
    environment = document["services"][service]["environment"]
    # `${NAME+NAME=}...` passes NAME through only when it is set.
    return {
        re.sub(r"^\$\{(\w+)\+.*$", r"\1", str(entry)).split("=", 1)[0] for entry in environment
    }


@pytest.mark.parametrize("service", SETTINGS)
def test_every_setting_has_a_tenant_answer(service: str) -> None:
    ours = _names(service)
    listed = [name for names in SETTINGS[service].values() for name in names]
    assert len(listed) == len(set(listed)), "a setting is listed twice"
    undecided = sorted(ours - set(listed))
    assert undecided == [], (
        f"docker-compose.yml gives {service} settings no tenant decision covers. Make the "
        "code default right, or set them in bawthub deploy/compose, then list them here: "
        f"{undecided}"
    )
    assert sorted(set(listed) - ours) == [], "no longer in docker-compose.yml; drop from the list"


@pytest.mark.parametrize(
    ("value", "enabled"), [(None, True), ("", True), ("1", True), ("0", False), ("off", False)]
)
def test_background_tasks_are_on_unless_turned_off(monkeypatch, value, enabled) -> None:
    from claude_code_bridge.send_stream import background_tasks_enabled

    monkeypatch.delenv("LLM_BAWT_CLAUDE_BACKGROUND_TASKS", raising=False)
    if value is not None:
        monkeypatch.setenv("LLM_BAWT_CLAUDE_BACKGROUND_TASKS", value)
    assert background_tasks_enabled() is enabled
