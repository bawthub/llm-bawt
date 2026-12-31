"""Plain names for restarted services in Events (TASK-3959).

The Python twin of BawtHub's ``frontend/src/app/system/restartNames.ts``, which
names the same restarts in the banner, toast and Operations page. Change both
together, so one restart never goes by two names.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

_AGENTS = "Claude and Codex bots"  # the bridge container also runs Codex
_VOICE = "voice server (calls and dictation)"

#: By Compose service; a tenant's own service names sit beside this install's.
SERVICE_NAMES = {
    "app": "chat server (llm-bawt)",
    "claude-code-bridge": _AGENTS,
    "agent-bridge": _AGENTS,
    "workspace": "bots' workspace",
    "codex-bridge": "Codex bots",
    "local-model-bridge": "local models",
    "redis": "bot message relay (Redis)",
    "ops-reconciler": "ops runner (restarts and releases)",
    "crawl4ai": "web page reader (Crawl4AI)",
    "playwright-mcp": "bots' test browser (Playwright)",
    "docconv": "PDF converter",
    "backend": _VOICE,
    "voice-backend": _VOICE,
    "frontend": "dev web app",
    "frontend-prod": "web app",
    "tts": "text-to-speech",
    "pocket-tts": "text-to-speech (Pocket TTS)",
    "stt": "speech-to-text",
    "stt-final": "speech-to-text (final pass)",
    "traefik": "web router (Traefik)",
    "nocodb": "database viewer (NocoDB)",
}

_TARGET_ARGS = ("service", "container", "bridge", "house", "target")


def restart_target(slug: str, args: Mapping[str, Any]) -> str | None:
    """What a restart operation restarts, or None for any other operation.

    A service the map doesn't know keeps its full container name.
    """
    prefix, _, action = slug.rpartition(".")
    match = re.fullmatch(r"restart(?:-(.+))?", action)
    if match is None:
        return None
    kind = match[1] or ""
    project = prefix.split(".")[0]
    if project == "container":
        project = ""
    named = (args.get(key) for key in _TARGET_ARGS)
    raw = next((value for value in named if isinstance(value, str) and value), kind)
    if not raw:
        return "a service"
    # Container names wrap the service: "llm-bawt-redis", "bawthub-frontend-1".
    service = re.sub(r"-\d+$", "", re.sub(r"^(?:llm-bawt|bawthub)-", "", raw))
    if kind == "house" or re.match(r"house-.", service):
        return f"bot house {service.removeprefix('house-')}"
    if service in SERVICE_NAMES:
        return SERVICE_NAMES[service]
    return raw if service != raw or not project else f"{project}-{raw}"


def operation_label(slug: str, args: Mapping[str, Any]) -> str:
    """"chat server (llm-bawt) restart"; other operations keep their slug."""
    target = restart_target(slug, args)
    return slug if target is None else f"{target} restart"
