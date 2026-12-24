"""Canonical operation catalog seeds (TASK-639).

Every row here is inserted per-slug via
:meth:`OpsStore.seed_operation_if_missing` — an existing row with the same
slug is preserved as-is, never overwritten. Operators own the catalog after
first insert; seeds only bootstrap or add net-new slugs.

Seeds ship **disabled** so nothing dangerous is invocable until an operator
explicitly enables the row in the BawtHub UI. This is a deliberate safety
choice — the TASK-639 spec explicitly warns against "a safety feature that
ships disabled protects nothing", but that guidance applies to *approval
policies*, not to the executable ops catalog itself. Restart-your-own-bridge
scripts should require a human enable.

Argument schemas use ``additionalProperties: false`` so unknown args are
rejected before any script runs.

Every op targets the local Docker daemon via the mounted socket. The
``command_script`` column holds a JSON spec that
:class:`~llm_bawt.ops.executor.DockerExecutor` parses:

    {"action": "restart", "container_name": "..."}
    {"action": "restart", "compose_project": "...", "compose_service": "..."}
    {"action": "restart", "compose_project": "...",
     "compose_service_from_arg": "<arg-key>"}

A restart/start may add ``health_url``/``health_field``/``health_value``/
``health_timeout_seconds`` (TASK-1697, :mod:`.restart_health`): the job then
fails unless the service answers healthy afterwards.
"""

from __future__ import annotations

import json
import os
import re
from typing import Any

from .execution_mode import EXECUTION_ISOLATED
from .models import (
    EXECUTOR_DOCKER,
    EXECUTOR_FREEZE,
    RISK_CRITICAL,
    RISK_HIGH,
    RISK_LOW,
    RISK_MEDIUM,
)
from .probe_contract import DESTINATION_PROBES


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

# Compose project as seen in the docker labels (com.docker.compose.project).
_LLM_BAWT_PROJECT = "llm-bawt"
_BAWTHUB_PROJECT = "bawthub"


def _schema(props: dict[str, Any] | None = None, required: list[str] | None = None) -> str:
    body: dict[str, Any] = {
        "type": "object",
        "additionalProperties": False,
        "properties": props or {},
    }
    if required:
        body["required"] = required
    return json.dumps(body, ensure_ascii=False)


def _no_args_schema() -> str:
    return _schema({})


def _defaults(d: dict[str, Any] | None = None) -> str:
    return json.dumps(d or {}, ensure_ascii=False)


def _spec(**fields: Any) -> str:
    return json.dumps(fields, ensure_ascii=False)


# TASK-2403: what the bridge container's processes run from its mounted source.
# A bridge reconcile/restart imports these (and every module their files name)
# in a throwaway container before it stops the running bridge.
_BRIDGE_IMPORT_PREFLIGHT = {
    "source_mount": "/app/src",
    "modules": ["claude_code_bridge.__main__", "codex_bridge.__main__", "agent_bridge.house_preview_supervisor"],
}


# ---------------------------------------------------------------------------
# llm-bawt service restarts
# ---------------------------------------------------------------------------

_LLM_BAWT_SEEDS: list[dict[str, Any]] = [
    {
        "slug": "llm-bawt.restart-app",
        "title": "Restart llm-bawt app",
        "description": (
            "Reload Python source in the `app` container. Safe for `.py` edits — "
            "does not rebuild image. Executor forces a start_delay so the "
            "response has time to drain before Docker kills us."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        # The production app has a stable explicit container_name. Prefer it to
        # Compose labels here: an ops worker image can inherit Compose labels
        # from its base image and otherwise impersonate the target service.
        "command_script": _spec(
            action="restart",
            container_name="llm-bawt-app",
            # TASK-1697: the job fails unless the app answers healthy again.
            health_url="http://127.0.0.1:8642/health", health_field="status", health_value="ok",
            health_timeout_seconds=150,
        ),
        "args_schema_json": _no_args_schema(),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 240,
        "start_delay_seconds": 5,
        "risk_level": RISK_MEDIUM,
        "category": "restart",
        "approval_prompt_prefix": "Restart llm-bawt app container",
    },
    {
        "slug": "llm-bawt.restart-aux",
        "title": "Restart llm-bawt aux service",
        "description": (
            "Restart a non-bridge llm-bawt service (crawl4ai, playwright-mcp, "
            "local-model-bridge). Bridges + redis are excluded — those need "
            "explicit dedicated ops."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_LLM_BAWT_PROJECT,
            compose_service_from_arg="service",
        ),
        "args_schema_json": _schema(
            {
                "service": {
                    "type": "string",
                    "enum": ["crawl4ai", "playwright-mcp", "local-model-bridge"],
                }
            },
            required=["service"],
        ),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 180,
        "start_delay_seconds": 0,
        "risk_level": RISK_LOW,
        "category": "restart",
        "approval_prompt_prefix": "Restart llm-bawt aux service",
    },
    {
        "slug": "llm-bawt.restart-bridge",
        "title": "Restart an agent bridge",
        "description": (
            "Restart claude-code-bridge. HIGH "
            "risk: kills active agent sessions hosted by that bridge. Requires "
            "explicit operator approval each time."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_LLM_BAWT_PROJECT,
            compose_service_from_arg="bridge",
            import_preflight=_BRIDGE_IMPORT_PREFLIGHT,
        ),
        "args_schema_json": _schema(
            {
                "bridge": {
                    "type": "string",
                    "enum": ["claude-code-bridge"],
                }
            },
            required=["bridge"],
        ),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 180,
        "start_delay_seconds": 10,
        "risk_level": RISK_HIGH,
        "category": "restart",
        "approval_prompt_prefix": "Restart bridge (KILLS ACTIVE AGENTS)",
        # TASK-1233: off until an operator enables it. When on, the restart
        # holds the named bridge's agent turns and waits for them to drain.
        "quiesce_enabled": False,
        "quiesce_timeout_seconds": 600,
        "quiesce_scope_json": json.dumps({
            "backend_from_arg": "bridge",
            "map": {"claude-code-bridge": "claude-code"},
        }, sort_keys=True),
    },
    {
        # TASK-2100: the operator's restart of one pool house (e.g. a stuck
        # one). Routine recycling needs no ops: a vacated house restarts
        # itself (TASK-2080). Recreate/image repin stays a deployment step.
        "slug": "llm-bawt.restart-house",
        "title": "Restart a house",
        "description": (
            "Restart one agent house (Compose service house-<id>); never a mansion bridge, volume or "
            "worktree. Runs only from an approval card. Refuses while the house has a tenant, a running "
            "turn or an unread send, checked when the card is prepared and again before dispatch, unless "
            "override_occupied is set (that kills the house's running turns). The house comes back on "
            "its own container with empty scratch, and the job fails unless its bridge answers healthy."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_LLM_BAWT_PROJECT,
            compose_service_from_arg="house",
            health_url="http://127.0.0.1:8681/health", health_field="redis", health_value=True,
            health_timeout_seconds=120,
        ),
        "args_schema_json": _schema(
            {
                "house": {"type": "string", "pattern": r"^house-[a-z0-9][a-z0-9-]{0,30}$"},
                "override_occupied": {"type": "boolean"},
            },
            required=["house"],
        ),
        "args_defaults_json": _defaults({"override_occupied": False}),
        "timeout_seconds": 240,
        "start_delay_seconds": 0,
        "max_concurrent": 1,
        "risk_level": RISK_HIGH,
        "category": "restart",
        "approval_prompt_prefix": "Restart house",
    },
    {
        "slug": "llm-bawt.restart-redis",
        "title": "Restart Redis",
        "description": (
            "Restart the shared Redis instance. CRITICAL risk: cuts the agent "
            "bridge event bus. Every in-flight agent turn dies. Requires "
            "explicit operator approval each time."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_LLM_BAWT_PROJECT,
            compose_service="redis",
        ),
        "args_schema_json": _no_args_schema(),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 180,
        "start_delay_seconds": 10,
        "risk_level": RISK_CRITICAL,
        "category": "restart",
        "approval_prompt_prefix": "Restart Redis (KILLS ALL AGENTS)",
    },
]


# ---------------------------------------------------------------------------
# BawtHub restarts (rebuild-prod dropped — that's a `make` shell command, not
# a docker action; add back with a future SSH executor if needed).
# ---------------------------------------------------------------------------

_BAWTHUB_SEEDS: list[dict[str, Any]] = [
    # TASK-915: narrowly scoped voice controls. Seeds stay disabled until the
    # operator reviews/enables each one; no generic container action is exposed.
    *[
        {
            "slug": f"bawthub.{action}-moshi-{service}",
            "title": f"{action.title()} Moshi {service.upper()}",
            "description": (
                f"{action.title()} the dedicated Moshi {service.upper()} container for an explicitly "
                "consented GPU handoff. Voice admission and active calls must be checked separately."
            ),
            "enabled": False,
            "executor_kind": EXECUTOR_DOCKER,
            "target_host": "",
            "working_directory": None,
            "command_script": _spec(action=action, compose_project=_BAWTHUB_PROJECT, compose_service=service),
            "args_schema_json": _no_args_schema(),
            "args_defaults_json": _defaults(),
            "timeout_seconds": 120,
            "start_delay_seconds": 0,
            "risk_level": RISK_HIGH,
            "category": "gpu-handoff",
            "approval_prompt_prefix": f"{action.title()} Moshi {service.upper()} for a GPU handoff",
        }
        for action in ("stop", "start") for service in ("stt", "tts")
    ],
    {
        "slug": "bawthub.restart-backend",
        "title": "Restart bawthub backend",
        "description": "Restart the bawthub Python voice/agent backend container.",
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_BAWTHUB_PROJECT,
            compose_service="backend",
        ),
        "args_schema_json": _no_args_schema(),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 120,
        "start_delay_seconds": 0,
        "risk_level": RISK_MEDIUM,
        "category": "restart",
        "approval_prompt_prefix": "Restart bawthub backend",
    },
    {
        # TASK-1171: the TTS admin page's restart. It must be dispatched only
        # through the GPU handoff controller, under its fence. Seeded disabled;
        # enable it only once that fence is deployed (TASK-1173).
        "slug": "bawthub.restart-tts",
        "title": "Restart bawthub TTS",
        "description": (
            "Restart the Moshi TTS container. Only the GPU handoff controller can dispatch it, "
            "and only while voice owns the GPU."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_BAWTHUB_PROJECT,
            compose_service="tts",
        ),
        "args_schema_json": _no_args_schema(),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 120,
        "start_delay_seconds": 0,
        "risk_level": RISK_HIGH,
        "category": "gpu-handoff",
        "approval_prompt_prefix": "Restart bawthub TTS",
    },
    {
        "slug": "bawthub.restart-frontend",
        "title": "Restart bawthub frontend (HMR)",
        "description": "Restart the bawthub Vite/Hono HMR container.",
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            compose_project=_BAWTHUB_PROJECT,
            compose_service="frontend",
            # TASK-1697: probe the Hono API through Vite's /api proxy, so a
            # dead API (not just a dead Vite) fails the job.
            health_url="http://127.0.0.1:5173/api/health", health_field="status", health_value="healthy",
            health_timeout_seconds=150,
        ),
        "args_schema_json": _no_args_schema(),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 240,
        "start_delay_seconds": 0,
        "risk_level": RISK_LOW,
        "category": "restart",
        "approval_prompt_prefix": "Restart bawthub frontend HMR",
    },
]


# The official Docker CLI image, pinned by digest (it ships the Compose
# plugin); config reconciles render the declared Compose service with it.
_RENDERER_IMAGE = (
    "docker.io/library/docker@sha256:625d9431a9f54c5a2bc90f24f0e1c3d55b1349fd857dd85035f98c2c9acbdd4d"
)


# TASK-1518: recreate the target from its rendered Compose service at the SAME
# pinned image. Approval shows drift names, mounts and closed-enum values only.
_CONFIG_SEEDS: list[dict[str, Any]] = [{
    # TASK-1474: the same for the llm-bawt app, whose image Compose builds.
    # The app serves the approval itself, so the worker waits start_delay
    # for the reply to drain; the ops reconciler records the outcome.
    "slug": "llm-bawt.recreate-app",
    "title": "Recreate llm-bawt app (same image, current config)",
    "description": (
        "Recreate the llm-bawt app from its declared Compose service using the SAME running image. "
        "Always recreates to load the approved bind-mounted source, even when configuration matches. "
        "No build or pull; the image is bound by ID, never by tag. Approval shows changed names, "
        "ports and dependencies only, never values. Dependencies must already be running and are "
        "never restarted. Refuses unless the bind-mounted source is exactly the published branch "
        "head. Verifies health and restores the previous container on failure. "
        "Cuts in-flight chat turns and MCP calls."
    ),
    "enabled": False,
    "executor_kind": EXECUTOR_DOCKER,
    "target_host": "",
    "working_directory": None,
    "command_script": _spec(
        action="reconcile_app_config", container_name="llm-bawt-app",
        compose_project=_LLM_BAWT_PROJECT, compose_service="app",
        compose_config={"renderer_image": _RENDERER_IMAGE},
        display_values={}, stat_paths=[], stop_grace_seconds=10, health_timeout_seconds=180,
        health_url="http://127.0.0.1:8642/health", health_field="status", health_value="ok",
        # The app runs its source from bind mounts of the checkout, so the
        # source must be exactly the published branch head. Every container
        # mount is named here as source or data; anything else refuses.
        # Destinations are the product's own Compose files' container paths.
        source_repository="bawthub/llm-bawt", source_branch="master",
        # TASK-631: Alembic config and revisions are checkout source too.
        source_mounts=["/app/src", "/app/server.sh", "/app/alembic.ini", "/app/migrations"],
        data_mounts=["/app/.logs", "/app/models", "/app/storage", "/root/.config/llm-bawt",
                     "/root/.cache/huggingface", "/root/.cache/llm-bawt/models", "/var/lib/llm-bawt/media",
                     "/var/lib/llm-bawt-ops", "/var/run/docker.sock", "/home/bridge/dev/agent-skills",
                     "/var/lib/bawthub/skill-sources",
                     "/run/bawthub-service-token", "/run/llm-bawt-bridge-tokens", "/run/llm-bawt-house-pool.json",
                     "/run/llm-bawt-crawl4ai-token",
                     # TASK-2386: the reconciler's secrets, which the app exports.
                     "/run/llm-bawt-ops-secrets",
                     # TASK-2380: per-caller API key export directories the app writes.
                     "/run/llm-bawt-api-keys/app", "/run/llm-bawt-api-keys/bridge-claude-code",
                     "/run/llm-bawt-api-keys/bridge-local-model", "/run/llm-bawt-api-keys/bawthub-web",
                     "/run/llm-bawt-api-keys/bawthub-voice",
                     # Read-only pin list the weekly harness check reads (TASK-1975); never executed.
                     "/app/docker/agent-bridge-constraints.txt",
                     # TASK-2842: Compose secret files (the env holds only NAME_FILE).
                     "/run/secrets/POSTGRES_PASSWORD", "/run/secrets/LLM_BAWT_POSTGRES_PASSWORD", "/run/secrets/LLM_BAWT_SECRET_KEY", "/run/secrets/LLM_BAWT_REDIS_URL", "/run/secrets/ANTHROPIC_API_KEY", "/run/secrets/LLM_BAWT_REDDIT_CLIENT_SECRET", "/run/secrets/LLM_BAWT_TALK_PROVISIONER_TOKEN"],
        # Every environment name the container carries beyond the product's
        # own runtime variables is app data, opaque to the approver: the
        # install's operator lists its names here (never values). Empty fails
        # closed: a reconcile refuses until each name is classified.
        env_names=[],
    ),
    "args_schema_json": _schema({}),
    "args_defaults_json": _defaults(),
    "timeout_seconds": 900,
    "start_delay_seconds": 5,
    "max_output_bytes": 65536,
    "max_concurrent": 1,
    "risk_level": RISK_HIGH,
    "category": "configuration",
    "approval_prompt_prefix": "Recreate llm-bawt app with the same image (cuts in-flight turns)",
}, {
    # TASK-1844: the GPU local-model bridge, Compose-built from the CUDA image.
    # ``gpu: true`` selects the native-CDI GPU profile; the job reserves the
    # GPU handoff row from insert until its outcome is known.
    "slug": "llm-bawt.recreate-local-model-bridge",
    "title": "Recreate local-model-bridge (same image, current config)",
    "description": (
        "Recreate the GPU local-model bridge from its declared Compose service using the SAME running image. "
        "Always recreates to load the approved bind-mounted source. No build or pull; the image is bound by "
        "ID. Native CDI only: refuses unless the daemon offers every declared CDI device and runc, and the "
        "created container carries exactly the declared runtime, IPC, devices and security options. Holds "
        "the GPU handoff for the whole job; refuses while a handoff, video ownership or render is active. "
        "Verifies health and restores the previous container on failure. Unloads local models and cuts "
        "in-flight local inference and embeddings."
    ),
    "enabled": False,
    "executor_kind": EXECUTOR_DOCKER,
    "target_host": "",
    "working_directory": None,
    "command_script": _spec(
        action="reconcile_app_config", container_name="llm-bawt-local-model-bridge",
        compose_project=_LLM_BAWT_PROJECT, compose_service="local-model-bridge", gpu=True,
        compose_config={"renderer_image": _RENDERER_IMAGE},
        display_values={}, stat_paths=[], stop_grace_seconds=30, health_timeout_seconds=180,
        health_url="http://127.0.0.1:8683/health", health_field="redis", health_value=True,
        source_repository="bawthub/llm-bawt", source_branch="master", source_mounts=["/app/src"],
        # Destinations are the product's own Compose file's container paths.
        data_mounts=["/app/.logs", "/app/models", "/root/.config/llm-bawt", "/root/.cache/huggingface",
                     "/root/.cache/llm-bawt/models", "/run/bawthub-service-token", "/run/llm-bawt-api-key",
                     "/run/secrets/POSTGRES_PASSWORD", "/run/secrets/LLM_BAWT_POSTGRES_PASSWORD", "/run/secrets/LLM_BAWT_REDIS_URL",
                     "/run/secrets/HF_TOKEN"],
        # The service's own Compose environment names (never values).
        env_names=["BAWTHUB_SERVICE_TOKEN_FILE", "FLASHINFER_CUDA_ARCH_LIST", "HF_HUB_DISABLE_PROGRESS_BARS", "HF_HUB_DISABLE_XET", "HF_TOKEN",
                   "HF_TOKEN_FILE",
                   "LLAMA_CPP_N_GPU_LAYERS", "LLM_BAWT_API_KEY_FILE", "LLM_BAWT_API_URL", "LLM_BAWT_DEFAULT_MODEL_ALIAS",
                   "LLM_BAWT_DEFAULT_USER", "LLM_BAWT_LLAMA_CPP_FLASH_ATTN", "LLM_BAWT_LLAMA_CPP_N_BATCH",
                   "LLM_BAWT_LLAMA_CPP_N_CTX", "LLM_BAWT_LLAMA_CPP_N_GPU_LAYERS", "LLM_BAWT_LOG_DIR",
                   "LLM_BAWT_LOG_PREFIX", "LLM_BAWT_MODEL_CACHE_DIR", "LLM_BAWT_POSTGRES_DATABASE",
                   "LLM_BAWT_POSTGRES_HOST", "LLM_BAWT_POSTGRES_PASSWORD", "LLM_BAWT_POSTGRES_PORT",
                   "LLM_BAWT_POSTGRES_USER", "LLM_BAWT_REDIS_URL", "LLM_BAWT_SERVICE_HOST",
                   "LLM_BAWT_VOICE_BACKEND_ORIGINS", "LOCAL_MODEL_BACKEND_NAME", "LOCAL_MODEL_BRIDGE_EMBED_PORT", "LOCAL_MODEL_BRIDGE_HEALTH_PORT",
                   "LOCAL_MODEL_BRIDGE_LOG_LEVEL", "LOCAL_MODEL_BRIDGE_REQUEST_TIMEOUT", "LOCAL_MODEL_EMBED_DEVICE",
                   "LOCAL_MODEL_VIDEO_PORT", "PGSSLMODE", "POSTGRES_DATABASE", "POSTGRES_HOST", "POSTGRES_PASSWORD",
                   "POSTGRES_PORT", "POSTGRES_USER", "PYTORCH_CUDA_ALLOC_CONF",
                   "TOKENIZERS_PARALLELISM", "TRANSFORMERS_NO_ADVISORY_WARNINGS", "TRANSFORMERS_VERBOSITY",
                   "VLLM_USE_FLASHINFER_SAMPLER", "POSTGRES_PASSWORD_FILE", "LLM_BAWT_POSTGRES_PASSWORD_FILE", "LLM_BAWT_REDIS_URL_FILE"],
    ),
    "args_schema_json": _schema({}),
    "args_defaults_json": _defaults(),
    "timeout_seconds": 900,
    "start_delay_seconds": 0,
    "max_output_bytes": 65536,
    "max_concurrent": 1,
    "risk_level": RISK_HIGH,
    "category": "configuration",
    "approval_prompt_prefix": "Recreate local-model-bridge with the same image (unloads local models)",
}, {
    # TASK-1476: Crawl4AI runs a public image by tag; recreated at the SAME
    # local image (never pulled). A cutover plan target.
    "slug": "llm-bawt.recreate-crawl4ai",
    "title": "Recreate Crawl4AI (same image, current config)",
    "description": (
        "Recreate Crawl4AI from its declared Compose service using the SAME local image the running "
        "container uses. No pull; a moved tag is reported, never followed. Approval shows changed names, "
        "mounts and dependencies only, never values. Verifies health and restores the previous container "
        "on failure. Cuts in-flight page fetches."
    ),
    "enabled": False,
    "executor_kind": EXECUTOR_DOCKER,
    "target_host": "",
    "working_directory": None,
    "command_script": _spec(
        action="reconcile_tagged_config", container_name="llm-bawt-crawl4ai",
        compose_project=_LLM_BAWT_PROJECT, compose_service="crawl4ai", image_tag="unclecode/crawl4ai:latest",
        compose_config={"renderer_image": _RENDERER_IMAGE},
        display_values={}, stat_paths=[], stop_grace_seconds=10, health_timeout_seconds=180,
        health_url="http://127.0.0.1:11235/health", health_field="status", health_value="ok",
    ),
    "args_schema_json": _schema({}),
    "args_defaults_json": _defaults(),
    "timeout_seconds": 900,
    "start_delay_seconds": 0,
    "max_output_bytes": 65536,
    "max_concurrent": 1,
    "risk_level": RISK_HIGH,
    "category": "configuration",
    "approval_prompt_prefix": "Recreate Crawl4AI with the same image (cuts page fetches)",
}, {
    # TASK-1831: Redis carries the agent bridge transport and runs a public
    # tagged image with no HTTP endpoint, so its own Docker healthcheck is the
    # probe. Shared infrastructure: the Compose source guard binds the rendered
    # service to the published branch head and a clean tree.
    "slug": "llm-bawt.recreate-redis",
    "title": "Recreate Redis (same image, current config)",
    "description": (
        "Recreate Redis from its declared Compose service using the SAME local image the running "
        "container uses. No pull; a moved tag is reported, never followed. Refuses unless the checkout "
        "is clean and exactly the published branch head. Approval shows changed names, ports and mounts "
        "only, never values. Verifies the container's own Docker healthcheck and restores the previous "
        "container on failure. The data volume is kept. Interrupts every bridge's Redis connection: "
        "in-flight agent turns may fail."
    ),
    "enabled": False,
    "executor_kind": EXECUTOR_DOCKER,
    "target_host": "",
    "working_directory": None,
    "command_script": _spec(
        action="reconcile_tagged_config", container_name="llm-bawt-redis",
        compose_project=_LLM_BAWT_PROJECT, compose_service="redis", image_tag="redis:7-alpine",
        compose_config={"renderer_image": _RENDERER_IMAGE},
        display_values={}, stat_paths=[], stop_grace_seconds=10, health_timeout_seconds=120,
        health_probe={"type": "docker_health"},
        source_repository="bawthub/llm-bawt", source_branch="master",
    ),
    "args_schema_json": _schema({}),
    "args_defaults_json": _defaults(),
    "timeout_seconds": 900,
    "start_delay_seconds": 0,
    "max_output_bytes": 65536,
    "max_concurrent": 1,
    "risk_level": RISK_CRITICAL,
    "category": "configuration",
    "approval_prompt_prefix": "Recreate Redis with the same image (interrupts the bridge transport)",
}, *(
    # TASK-1476: the agent bridges, Compose-built from the shared bridge image
    # and recreated at the same image. Same refusals and trust block as the
    # app row. The source guard binds the bridge's OWN source; the agents it
    # hosts run code from the mounted workspace by design.
    {
        "slug": f"llm-bawt.recreate-{bridge}",
        "title": f"Recreate {bridge} (same image, current config)",
        "description": (
            f"Recreate {bridge} from its declared Compose service using the SAME running image. "
            "Always recreates to load the approved bind-mounted source, even when configuration matches. No build "
            "or pull; the image is bound by ID, never by tag. Approval shows changed names, mounts and "
            "dependencies only, never environment values. Refuses unless the bind-mounted source is exactly "
            "the published branch head. Verifies health and restores the previous container on failure. "
            "KILLS every agent session the bridge hosts."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="reconcile_app_config", container_name=f"llm-bawt-{bridge}",
            compose_project=_LLM_BAWT_PROJECT, compose_service=bridge,
            compose_config={"renderer_image": _RENDERER_IMAGE},
            display_values={}, stat_paths=[], stop_grace_seconds=10, health_timeout_seconds=180,
            health_url=f"http://127.0.0.1:{port}/health", health_field="redis", health_value=True,
            source_repository="bawthub/llm-bawt", source_branch="master", source_mounts=["/app/src"],
            import_preflight=_BRIDGE_IMPORT_PREFLIGHT,
            # Destinations are the product's own Compose files' container paths.
            data_mounts=data_mounts,
            # The bridge's own Compose environment names (never values): URLs,
            # keys, log levels, token FILE paths and workspace paths it reads.
            env_names=env_names,
        ),
        "args_schema_json": _schema({}),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 900,
        "start_delay_seconds": 0,
        "max_output_bytes": 65536,
        "max_concurrent": 1,
        "risk_level": RISK_CRITICAL,
        "category": "configuration",
        "approval_prompt_prefix": f"Recreate {bridge} with the same image (KILLS ACTIVE AGENTS)",
    }
    for bridge, port, data_mounts, env_names in (
        ("claude-code-bridge", 8681,
         # ${HOME}/dev is the identical-path workspace view (TASK-1275), resolved
         # from the row's interpolation_env HOME; bawthub-git is the read-only
         # bridge git identity (TASK-1985).
         ["/app/.logs", "/home/bridge/dev", "${HOME}/dev", "/home/bridge/.claude", "/home/bridge/.claude.json",
          "/home/bridge/.config/bawthub-git", "/home/bridge/.ssh", "/etc/ssh/ssh_config", "/opt/agent-skills/bin",
          "/run/llm-bawt-bridge-tokens", "/run/llm-bawt-api-key",
          # TASK-2707: the app's skill-source store, read-only.
          "/var/lib/bawthub/skill-sources",
          # TASK-2842: Compose secret files.
          "/run/secrets/ANTHROPIC_API_KEY", "/run/secrets/LLM_BAWT_REDIS_URL", "/run/secrets/LOCAL_ANTHROPIC_API_KEY"],
         ["ANTHROPIC_API_KEY", "BAWT_WT_DEV_ROOT", "BRIDGE_BOT_SECRETS_TOKEN_FILE", "BRIDGE_BROKER_TOKEN_FILE", "BRIDGE_GIT_CREDENTIAL_TOKEN_FILE",
          "BRIDGE_VAULT_TOKEN_FILE", "CLAUDE_CODE_BAWTHUB_MCP_URL", "CLAUDE_CODE_BRIDGE_LOG_LEVEL", "CLAUDE_CODE_CRAWL4AI_MCP_URL",
          "CLAUDE_CODE_CWD", "CLAUDE_CODE_OAUTH_TOKEN", "CLAUDE_CODE_PERMISSION_MODE",
          "CLAUDE_CODE_PLAYWRIGHT_MCP_URL", "CLAUDE_CODE_SKILLS_PATH",
          "CRAWL4AI_API_TOKEN_FILE", "ENABLE_TOOL_SEARCH", "LLM_BAWT_API_KEY_FILE", "LLM_BAWT_API_URL", "LLM_BAWT_REDIS_URL",
          "LLM_BAWT_CLAUDE_BACKGROUND_TASKS", "LLM_BAWT_HARNESS_TELEMETRY",
          "LLM_BAWT_SERVICE_HOST", "LLM_BAWT_XAI_API_KEY", "LOCAL_ANTHROPIC_API_KEY", "LOCAL_ANTHROPIC_BASE_URL",
          "OPENAI_API_KEY", "REDIS_URL", "SKILL_SOURCES_CURRENT", "XAI_API_KEY",
          "ANTHROPIC_API_KEY_FILE", "LLM_BAWT_REDIS_URL_FILE", "LOCAL_ANTHROPIC_API_KEY_FILE"]),
    )
)]


def _gpu_image_swap_seed(mode: str, slug: str, title: str, arg: dict, description: str, prefix: str) -> dict:
    """TASK-2299: the local-model-bridge GPU reconcile, recreating onto another
    LOCAL image by ID (deploy) or back to a deploy's recorded previous image
    (rollback). Same target, guard and verification as the reconcile row."""
    base = next(s for s in _CONFIG_SEEDS if s["slug"] == "llm-bawt.recreate-local-model-bridge")
    spec = json.loads(base["command_script"])
    spec["image_swap"] = mode
    name = next(iter(arg))
    return {**base, "slug": slug, "title": title, "description": description,
            "command_script": json.dumps(spec, ensure_ascii=False),
            "args_schema_json": _schema(arg, [name]), "args_defaults_json": _defaults(),
            "approval_prompt_prefix": prefix}


_CONFIG_SEEDS += [
    _gpu_image_swap_seed(
        "deploy", "llm-bawt.deploy-local-model-bridge-image", "Deploy a local image to local-model-bridge",
        {"image_id": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$",
                      "description": "Full ID of a local llm-bawt-local-model-bridge image (never pulled)"}},
        "Recreate the GPU local-model bridge from its declared Compose service onto ANOTHER local image, named "
        "by ID; the image must carry the service's image name. The Compose tag is not moved. Same GPU handoff "
        "hold, config drift check, CDI verification and health check as the reconcile; restores the previous "
        "container on failure. The job record keeps the previous image ID for the rollback operation. Unloads "
        "local models and cuts in-flight local inference and embeddings.",
        "Deploy a local image to local-model-bridge (unloads local models)"),
    _gpu_image_swap_seed(
        "rollback", "llm-bawt.rollback-local-model-bridge-image", "Roll back the local-model-bridge image",
        {"deploy_job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$",
                           "description": "The succeeded deploy job whose previous image to restore"}},
        "Recreate the GPU local-model bridge onto the previous image recorded by a succeeded image deploy job; "
        "refuses unless the bridge still runs the image that deploy installed. Same guard and verification as "
        "the reconcile. Unloads local models and cuts in-flight local inference and embeddings.",
        "Roll back the local-model-bridge image (unloads local models)"),
]


def _bridge_image_swap_seed(mode: str, slug: str, title: str, arg: dict, description: str, prefix: str) -> dict:
    """TASK-2469: the claude-code-bridge reconcile, recreating onto a rebuilt
    LOCAL image by ID (deploy) or back to a deploy's recorded previous image
    (rollback). Same guards as the reconcile; the image is built beforehand
    from published source and its pinned constraints, never by this op."""
    base = next(s for s in _CONFIG_SEEDS if s["slug"] == "llm-bawt.recreate-claude-code-bridge")
    spec = json.loads(base["command_script"])
    spec["image_swap"] = mode
    # TASK-3216: houses run this bridge's image; move them with it.
    spec["houses_follow"] = True
    name = next(iter(arg))
    return {**base, "slug": slug, "title": title, "description": description,
            "command_script": json.dumps(spec, ensure_ascii=False),
            "args_schema_json": _schema(arg, [name]), "args_defaults_json": _defaults(),
            "approval_prompt_prefix": prefix,
            # Off until an operator enables it; holds the bridge's agent turns
            # and resumes them durably, like the live bridge reconcile row.
            "quiesce_enabled": True, "quiesce_timeout_seconds": 600,
            # TASK-3216: houses follow, and a house may run a native Codex agent.
            "quiesce_scope_json": json.dumps({"backends": ["claude-code", "codex"]}, sort_keys=True)}


_CONFIG_SEEDS += [
    _bridge_image_swap_seed(
        "deploy", "llm-bawt.deploy-claude-code-bridge-image", "Deploy a rebuilt image to claude-code-bridge",
        {"image_id": {"type": "string", "pattern": "^sha256:[0-9a-f]{64}$",
                      "description": "Full ID of a local llm-bawt-agent-bridge image (never pulled)"}},
        "Recreate claude-code-bridge from its declared Compose service onto ANOTHER local image, named by ID; "
        "the image must carry the service's image name. The bridge source is import-checked inside that image "
        "before anything stops. Same config drift check, published-source guard and health check as the "
        "reconcile; restores the previous container on failure and moves the Compose tag after a healthy swap. "
        "The job record keeps the previous image ID for rollback and the harness versions the new image runs. "
        "KILLS every agent session the bridge hosts.",
        "Deploy a rebuilt claude-code-bridge image (KILLS ACTIVE AGENTS)"),
    _bridge_image_swap_seed(
        "rollback", "llm-bawt.rollback-claude-code-bridge-image", "Roll back the claude-code-bridge image",
        {"deploy_job_id": {"type": "string", "pattern": "^[0-9a-f]{32}$",
                           "description": "The succeeded deploy job whose previous image to restore"}},
        "Recreate claude-code-bridge onto the previous image recorded by a succeeded image deploy job; refuses "
        "unless the bridge still runs the image that deploy installed. The source is import-checked inside the "
        "restored image before anything stops. Same guard and verification as the reconcile. KILLS every agent "
        "session the bridge hosts.",
        "Roll back the claude-code-bridge image (KILLS ACTIVE AGENTS)"),
]


# The env_import destinations a plan may accept losing (closed list).
_DESTINATIONS = sorted(DESTINATION_PROBES)

# TASK-1476: the one-window cutover. Recreates each target in order, each
# only after the previous one is verified, then probes every credential the
# app had; any failure reverts every recreated target in reverse. Every
# target is its own catalog row and must itself be enabled.
_PLAN_SEEDS: list[dict[str, Any]] = [{
    "slug": "llm-bawt.recreate-app-crawl4ai-bridge",
    "title": "Recreate the app, Crawl4AI and claude-code-bridge (same images, current config)",
    "description": (
        "Recreate the app, Crawl4AI and the claude-code bridge in that order, each at "
        "its SAME image and each only after the previous one is verified. Approval shows every target's "
        "own card plus how each stored credential is carried over (migrated, kept in env, unconfigured or "
        "an accepted loss). Source-mounted app/bridge targets always recreate even when configuration matches; "
        "a credential the app would lose without a stored record refuses unless named "
        "in accept_loss. Probes run after the last target; any failure reverts every recreated target in "
        "reverse. KILLS every agent session and cuts in-flight chat turns."
    ),
    "enabled": False,
    "executor_kind": EXECUTOR_DOCKER,
    "target_host": "",
    "working_directory": None,
    "command_script": _spec(
        action="reconcile_service_plan",
        targets=["llm-bawt.recreate-app", "llm-bawt.recreate-crawl4ai",
                 "llm-bawt.recreate-claude-code-bridge"],
        records_target="llm-bawt.recreate-app",
        probes=[{"id": "crawl4ai_bearer", "target": "llm-bawt.recreate-app"},
                {"id": "web_fetch", "target": "llm-bawt.recreate-app"},
                {"id": "anthropic_models", "target": "llm-bawt.recreate-app"},
                {"id": "broker", "target": "llm-bawt.recreate-claude-code-bridge"}],
    ),
    "args_schema_json": _schema({
        "accept_loss": {"type": "array", "maxItems": len(_DESTINATIONS),
                        "items": {"type": "string", "enum": _DESTINATIONS}},
    }),
    "args_defaults_json": _defaults({"accept_loss": []}),
    "timeout_seconds": 1800,
    "start_delay_seconds": 5,
    "max_output_bytes": 65536,
    "max_concurrent": 1,
    "risk_level": RISK_CRITICAL,
    "category": "configuration",
    "approval_prompt_prefix": "Recreate the app, Crawl4AI and claude-code-bridge (KILLS ACTIVE AGENTS, cuts chat turns)",
    # Off until an operator enables it: holds every agent's turns first.
    "quiesce_enabled": False,
    "quiesce_timeout_seconds": 600,
    "quiesce_scope_json": json.dumps({"all_agents": True}),
}]


# TASK-1263: one approval and worker for a bounded, caller-ordered sequence.
# Each child owns its argument schema and runtime-source guard, validated by
# ordinary child admission. This seed enables nothing.
_SEQUENCE_OPERATIONS = [
    "llm-bawt.restart-app",
    "bawthub.restart-frontend",
    "llm-bawt.recreate-app",
    "llm-bawt.recreate-crawl4ai",
    "llm-bawt.recreate-claude-code-bridge",
]

_SEQUENCE_SEEDS: list[dict[str, Any]] = [{
    "slug": "llm-bawt.operation-sequence",
    "title": "Run an ordered service operation sequence",
    "description": (
        "Run one to six allowlisted service operations in the requested order, each only after "
        "the previous target is healthy. One approval and terminal callback; all-agent quiesce "
        "is held for the entire window. Stops on the first failure without undoing earlier "
        "successful steps. An interrupted mutation requires inspection, never automatic retry. "
        "Every child must already be enabled; duplicate containers, nested plans, executor/GPU "
        "targets and houses are refused. May kill agent sessions and cut in-flight chat turns."
    ),
    "enabled": False,
    "executor_kind": EXECUTOR_DOCKER,
    "target_host": "",
    "working_directory": None,
    "command_script": _spec(action="operation_sequence", operations=_SEQUENCE_OPERATIONS),
    "args_schema_json": _schema({
        "steps": {
            "type": "array", "minItems": 1, "maxItems": 6,
            "items": {
                "type": "object", "additionalProperties": False,
                "required": ["operation", "args"],
                "properties": {
                    "operation": {"type": "string", "enum": _SEQUENCE_OPERATIONS},
                    # Child prepare_invocation validates this object against
                    # the selected operation's current schema and defaults.
                    "args": {"type": "object", "additionalProperties": True},
                },
            },
        },
    }, required=["steps"]),
    "args_defaults_json": _defaults(),
    # Covers up to six seeded children's delay + execution + health budgets.
    "timeout_seconds": 5400,
    "start_delay_seconds": 5,
    "max_output_bytes": 65536,
    "max_concurrent": 1,
    "risk_level": RISK_CRITICAL,
    "category": "sequence",
    "approval_prompt_prefix": "Run ordered service operations (KILLS ACTIVE AGENTS, cuts chat turns)",
    # Mandatory whenever this disabled row is explicitly enabled by an operator.
    "quiesce_enabled": True,
    "quiesce_timeout_seconds": 600,
    "quiesce_scope_json": json.dumps({"all_agents": True}),
}]


# ---------------------------------------------------------------------------
# Standalone container restarts (not managed by a compose file the app owns).
# ---------------------------------------------------------------------------

_STANDALONE_CONTAINER_SEEDS: list[dict[str, Any]] = [
    {
        "slug": "container.restart",
        "title": "Restart an allowlisted container",
        "description": (
            "Restart a specific container by name. Only the allowlist below is "
            "runnable — every other name is rejected by the args schema."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(
            action="restart",
            container_name_from_arg="container",
        ),
        "args_schema_json": _schema(
            {
                "container": {
                    "type": "string",
                    # Only shipped containers on the executor's own Docker
                    # host. An install allowlists its extra containers by
                    # editing this row in its own catalog.
                    "enum": [
                        "llm-bawt-local-model-bridge",
                    ],
                }
            },
            required=["container"],
        ),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 120,
        "start_delay_seconds": 0,
        "risk_level": RISK_MEDIUM,
        "category": "restart",
        "approval_prompt_prefix": "Restart container",
    },
]


# ---------------------------------------------------------------------------
# Public seed set
# ---------------------------------------------------------------------------

# TASK-2430: the bot key's host access, driven from Settings > Host access.
# Callers pass only a host record id; host, login and fingerprints are pinned
# at approval. Disabled until the operator enables them with a capable worker,
# except on an installation that names its bridge container (TASK-2520):
# LLM_BAWT_HOST_ACCESS_KEY_CONTAINER, set by the tenant ops overlay.
_LEGACY_KEY_CONTAINER = "llm-bawt-claude-code-bridge"


def _host_access_key_container() -> str | None:
    name = (os.environ.get("LLM_BAWT_HOST_ACCESS_KEY_CONTAINER") or "").strip()
    return name or None


def _host_key_seed(op: str, title: str, description: str, risk: str, prefix: str) -> dict[str, Any]:
    return {
        "slug": f"llm-bawt.host-key-{op}",
        "title": title,
        "description": description,
        "enabled": _host_access_key_container() is not None,
        "executor_kind": EXECUTOR_DOCKER,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(action="host_key", op=op,
                                key_container=_host_access_key_container() or _LEGACY_KEY_CONTAINER),
        "args_schema_json": _schema({"host_id": {"type": "integer", "minimum": 1}}, required=["host_id"]),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 180,
        "start_delay_seconds": 0,
        "max_output_bytes": 16384,
        "max_concurrent": 1,
        "risk_level": risk,
        "category": "host-access",
        "approval_prompt_prefix": prefix,
    }


_HOST_KEY_SEEDS: list[dict[str, Any]] = [
    _host_key_seed(
        "scan", "Read a host's SSH key",
        "Read the SSH host keys a recorded host offers, without logging in, so the operator can confirm "
        "the fingerprint before the bots trust it. Changes nothing.",
        RISK_LOW, "Read host SSH key"),
    _host_key_seed(
        "verify", "Verify bot login to a host",
        "Log in to one recorded host with the bot key, confirm it works and report what the login can do. Changes nothing on the host.",
        RISK_LOW, "Verify bot SSH login"),
    _host_key_seed(
        "add", "Install the bot key on a host",
        "Use the bot's existing login to append the bot public key to the recorded user's authorized_keys, then verify the login.",
        RISK_HIGH, "Grant bots SSH access to a host"),
    _host_key_seed(
        "remove", "Remove the bot key from a host",
        "Remove the bot public key from the recorded user's authorized_keys, then confirm the login no longer works.",
        RISK_HIGH, "Revoke bots' SSH access to a host"),
]


# TASK-1489: the operator freeze as an ops job. Freeze cards are decided only
# by the user (approver_eligibility.USER_ONLY_OPERATIONS); thaw reaches only a
# freeze this operation opened, never one from the BawtHub button.
_FREEZE_SEEDS: list[dict[str, Any]] = [
    {
        "slug": "llm-bawt.freeze",
        "title": "Freeze agent bots",
        "description": (
            "Open an operator freeze over every agent bot: new turns are refused until the "
            "freeze is thawed or its TTL (at most 12 hours) lapses. Running turns are not "
            "cancelled. admit_user keeps the user's own chat working while bot work queues. "
            "A bot that requests the freeze is left out of it (admit_requester, default true), "
            "so this job's result wakes it to do the work and thaw; set admit_requester false "
            "to freeze it too."
        ),
        "enabled": False,
        "executor_kind": EXECUTOR_FREEZE,
        "execution_mode": "process",
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(action="operator_freeze", op="freeze"),
        "args_schema_json": _schema({
            "reason": {"type": "string", "minLength": 1, "maxLength": 500},
            "ttl_seconds": {"type": "integer", "minimum": 60, "maximum": 43200},
            "admit_user": {"type": "boolean"},
            "admit_requester": {"type": "boolean"},
        }, required=["reason", "ttl_seconds"]),
        "args_defaults_json": _defaults({"admit_user": False, "admit_requester": True}),
        "timeout_seconds": 60,
        "start_delay_seconds": 0,
        "max_output_bytes": 16384,
        "risk_level": RISK_HIGH,
        "approval_required": True,
        "category": "freeze",
        "approval_prompt_prefix": "Freeze every agent bot",
    },
    {
        "slug": "llm-bawt.thaw",
        "title": "Thaw an ops freeze",
        "description": "Release a freeze opened by the freeze operation, by its gate id.",
        "enabled": False,
        "executor_kind": EXECUTOR_FREEZE,
        "execution_mode": "process",
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(action="operator_freeze", op="thaw"),
        "args_schema_json": _schema({"gate_id": {"type": "integer", "minimum": 1}}, required=["gate_id"]),
        "args_defaults_json": _defaults(),
        "timeout_seconds": 60,
        "start_delay_seconds": 0,
        "max_output_bytes": 16384,
        "risk_level": RISK_MEDIUM,
        "category": "freeze",
        "approval_prompt_prefix": "Thaw an ops freeze",
    },
]


# TASK-2699: test runs as ops jobs. The read-only checkout and toolchain image
# are deployment configuration (env), so the product carries no host paths; a
# seed stays disabled until both are set. llm-bawt runs test-offline, not
# test-all: the general-use contract guard reads a private, host-only policy
# that never enters a test container (the commit hook and integrator gate
# still enforce it).
_TEST_RUN_SUITES: dict[str, dict[str, list[dict[str, Any]]]] = {
    "llm-bawt": {"gate": [{"name": "test-offline", "targets": ["test-offline"], "postgres": "private-socket",
                           "memory_mb": 12288, "cpus": 4}],
                 # Only the caller's tests: args.tests become NODES for make test-focused.
                 "focused": [{"name": "test-focused", "targets": ["test-focused"], "postgres": "private-socket",
                              "tests_var": "NODES", "memory_mb": 4096, "cpus": 4}]},
    "bawthub": {"gate": [
        {"name": "pre-commit", "targets": ["ci-pre-commit"], "memory_mb": 8192},
        {"name": "tenant-migrations", "postgres": True, "memory_mb": 8192,
         "targets": ["ci-tenant-migrations", "ci-pg-tests"]},
        {"name": "frontend-node-tests", "memory_mb": 10240,
         "targets": ["ci-frontend-typecheck", "ci-frontend-node-tests"]},
        {"name": "backend-unit-tests", "targets": ["ci-backend-unit"]},
    ],
        # TASK-3839: measured peak 4.2 GB (tsc plus node_modules in tmpfs).
        # Only the caller's tests (frontend node tests and/or Python tests).
        "focused": [{"name": "focused", "targets": ["ci-focused"], "postgres": True, "tests_var": "TESTS",
                     "memory_mb": 6144}]},
}

# Dependencies are prepared once per lockfile content into a shared read-only
# volume; each run's checkout, HOME and caches live in memory, so a run writes
# next to nothing to the Docker host's disk (TASK-2699).
_PURELIB = "python -c 'import sysconfig; print(sysconfig.get_path(\"purelib\"))'"
_TEST_RUN_DEPS: dict[str, dict[str, Any]] = {
    "llm-bawt": {
        "lockfiles": ["uv.lock", "pyproject.toml"],
        # --compile-bytecode: the volume is mounted read-only, so without .pyc
        # files every test subprocess recompiles its imports (real-process
        # timing tests then miss their budget).
        "build": ('cd "$SRC" && UV_PROJECT_ENVIRONMENT=/deps/venv uv sync -q --frozen --no-install-project '
                  "--compile-bytecode --extra dev --extra service --extra mcp --extra search --extra memory"),
        # A throwaway in-memory venv layered over the shared one, holding only
        # this commit's editable install (its entry points matter).
        "setup": ("python3 -m venv --without-pip /work/venv && "
                  f'echo "import site; site.addsitedir(\'$(/deps/venv/bin/{_PURELIB})\')" '
                  f'> "$(/work/venv/bin/{_PURELIB})/_deps.pth" && '
                  "UV_CACHE_DIR=/work/cache/uv uv pip install -q --offline --python /work/venv/bin/python "
                  "--no-deps --no-build-isolation -e ."),
        "make_vars": ["DEV_ENV=env PATH=/work/venv/bin:/deps/venv/bin:/usr/local/bin:/usr/bin:/bin "
                      "VIRTUAL_ENV=/work/venv"],
    },
    "bawthub": {
        "lockfiles": ["frontend/pnpm-lock.yaml", "frontend/package.json"],
        "build": ('cd "$SRC/frontend" && pnpm install --frozen-lockfile --store-dir /deps/.build/store '
                  "&& mv node_modules /deps/node_modules"),
        "setup": "cp -a /deps/node_modules frontend/node_modules",
    },
}


def _test_run_env(repo: str, field: str) -> str:
    return os.getenv(f"LLM_BAWT_OPS_TEST_RUN_{repo.upper().replace('-', '_')}_{field}", "").strip()


def _test_run_seed(repo: str) -> dict[str, Any]:
    source, image = _test_run_env(repo, "SOURCE"), _test_run_env(repo, "TOOLCHAIN_IMAGE")
    suites = _TEST_RUN_SUITES[repo]
    return {
        "slug": f"{repo}.test-run",
        "title": f"Run {repo} tests at a commit",
        "description": (f"Run a {repo} test suite at one exact commit in disposable containers, with a "
                        "throwaway database where needed. The result wakes the bot that asked."),
        "enabled": bool(source and image),
        "executor_kind": EXECUTOR_DOCKER,
        # An hour-long run must not hold one of the ops service's few child slots.
        "execution_mode": EXECUTION_ISOLATED,
        "target_host": "",
        "working_directory": None,
        "command_script": _spec(action="test_run", repo=repo, source_path=source or "/unset",
                                toolchain_image=image or "unset", suites=suites,
                                deps=_TEST_RUN_DEPS[repo]),
        "args_schema_json": _schema({
            "commit": {"type": "string", "pattern": "^[0-9a-f]{7,40}$"},
            "suite": {"type": "string", "enum": sorted(suites)},
            "tests": {"type": "array", "minItems": 1, "maxItems": 100,
                      "items": {"type": "string", "pattern": r"^[A-Za-z0-9_][A-Za-z0-9_.:/()\[\]-]{0,255}$"},
                      "description": "Focused suite only: repo-relative test files or pytest node IDs"},
        }, required=["commit", "suite"]),
        "args_defaults_json": _defaults({"suite": "gate"}),
        "timeout_seconds": 3600,
        "start_delay_seconds": 0,
        "max_output_bytes": 65536,
        "max_concurrent": 4,
        "risk_level": RISK_LOW,
        "category": "tests",
        "approval_prompt_prefix": f"Run {repo} tests",
    }


_TEST_RUN_SEEDS: list[dict[str, Any]] = [_test_run_seed(repo) for repo in _TEST_RUN_SUITES]


SEEDS: list[dict[str, Any]] = [
    *_TEST_RUN_SEEDS,
    *_LLM_BAWT_SEEDS,
    *_BAWTHUB_SEEDS,
    *_STANDALONE_CONTAINER_SEEDS,
    *_CONFIG_SEEDS,
    *_PLAN_SEEDS,
    *_SEQUENCE_SEEDS,
    *_HOST_KEY_SEEDS,
    *_FREEZE_SEEDS,
]


def seed_all(store) -> tuple[list[str], list[str]]:
    """Insert every seed row that doesn't already exist.

    Returns ``(inserted_slugs, skipped_slugs)``. Preserves operator edits —
    any slug already present is skipped even if the seed dict differs.
    """
    inserted: list[str] = []
    skipped: list[str] = []
    rename_recreate_slugs(store)
    for seed in SEEDS:
        row = store.seed_operation_if_missing(seed)
        if row is None:
            skipped.append(seed["slug"])
        else:
            inserted.append(seed["slug"])
    _adopt_host_key_container(store)
    return inserted, skipped


_RENAMED_SLUGS = {"llm-bawt.cutover-plan": "llm-bawt.recreate-app-crawl4ai-bridge",
                  "bawthub.reconcile-prod-config": "bawthub.recreate-prod-frontend"}
_RECONCILE_SLUG = re.compile(r"^(llm-bawt|bawthub)\.reconcile-(.+)-config$")


def _renamed_slug(slug: str) -> str | None:
    if slug in _RENAMED_SLUGS:
        return _RENAMED_SLUGS[slug]
    match = _RECONCILE_SLUG.match(slug)
    return f"{match[1]}.recreate-{match[2]}" if match else None


def _recreate_wording(text: str, suffix: str) -> str:
    """"Reconcile X configuration[ with …]" -> "Recreate X …"; the plan's "Cut over llm-bawt services"."""
    text = re.sub(r"^Cut over llm-bawt services( to their declared configuration)?",
                  "Recreate the app, Crawl4AI and claude-code-bridge", text)
    text = re.sub(r"^Reconcile (.*?) configuration with", r"Recreate \1 with", text)
    return re.sub(r"^Reconcile (.*) configuration$", lambda m: f"Recreate {m[1]}{suffix}", text)


def rename_recreate_slugs(store) -> list[tuple[str, str]]:
    """TASK-3695: "reconcile-*-config" rows recreate containers, so they are
    named ``recreate-*``. Renames existing rows in place, keeping their
    operator edits and revisions; job history keeps the slug it ran under.
    Targets named inside other rows (plans, sequences) follow."""
    engine = getattr(store, "engine", None)
    if engine is None:
        return []
    from sqlalchemy import inspect, text

    renames: list[tuple[str, str]] = []
    with engine.begin() as conn:
        # An install that never proposed a catalog edit has no proposals table.
        slug_tables = [t for t in ("ops_operation_revisions", "ops_catalog_proposals")
                       if inspect(conn).has_table(t)]
        rows = conn.execute(text("SELECT slug, title, approval_prompt_prefix FROM ops_operations")).all()
        existing = {row[0] for row in rows}
        for old, title, prefix in rows:
            new = _renamed_slug(old)
            if not new or new in existing:
                continue
            renames.append((old, new))
            conn.execute(text("UPDATE ops_operations SET slug = :new, title = :title, approval_prompt_prefix = :prefix"
                              " WHERE slug = :old"),
                         {"old": old, "new": new, "title": _recreate_wording(title or "", " (same image, current config)"),
                          "prefix": _recreate_wording(prefix, "") if prefix else prefix})
            for table in slug_tables:
                conn.execute(text(f"UPDATE {table} SET operation_slug = :new WHERE operation_slug = :old"),
                             {"old": old, "new": new})
        # Every row, not only when something was renamed above: installs that ran
        # the first version of this rename still name old slugs in their schemas.
        slugs = (existing - {old for old, _ in renames}) | {new for _, new in renames}

        def current(match: re.Match[str]) -> str:
            new = _renamed_slug(match[1])
            return f'"{new}"' if new in slugs and match[1] not in slugs else match[0]

        fields = ("command_script", "args_schema_json", "args_defaults_json")
        for slug, *values in conn.execute(text(f"SELECT slug, {', '.join(fields)} FROM ops_operations")).all():
            for field, value in zip(fields, values):
                updated = re.sub(r'"([^"\s]+)"', current, value or "")
                if updated != (value or ""):
                    conn.execute(text(f"UPDATE ops_operations SET {field} = :value WHERE slug = :slug"),
                                 {"value": updated, "slug": slug})
    return renames


def _adopt_host_key_container(store) -> None:
    """TASK-2520: host-key rows an installation seeded before it named its
    bridge container still point at the legacy name, disabled. Repoint and
    enable exactly those untouched rows; any operator-edited row is kept."""
    name = _host_access_key_container()
    if name is None:
        return
    for seed in _HOST_KEY_SEEDS:
        row = store.get_operation_by_slug(seed["slug"])
        # Only never-edited seed rows (version 1); any operator edit is kept.
        if row is None or row.enabled or row.soft_deleted_at is not None or row.version != 1:
            continue
        try:
            spec = json.loads(row.command_script or "{}")
        except ValueError:
            continue
        if spec.get("action") == "host_key" and spec.get("key_container") == _LEGACY_KEY_CONTAINER:
            store.update_operation(row.slug, {"enabled": True, "command_script": seed["command_script"]},
                                   actor="system-seed", expect_version=1)


__all__ = ["SEEDS", "seed_all"]
