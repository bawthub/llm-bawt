"""Bootstrap persistent Claude bridge config inside the container.

This normalizes the on-disk ~/.claude layout every time the bridge starts so
skills and MCP config survive image rebuilds and host config drift.
"""

from __future__ import annotations

import json
import logging
import os
import shlex
import sys
from pathlib import Path

from agent_bridge import crawl4ai_token
from agent_bridge.mcp_inventory import BAWTHUB_SERVER

logger = logging.getLogger(__name__)

_DEFAULT_SKILLS_PATH = "/home/bridge/dev/agent-skills"
_DEFAULT_BAWTHUB_MCP_URL = "http://app:8001/mcp"
_DEFAULT_PLAYWRIGHT_MCP_URL = "http://playwright-mcp:8931/mcp"
_DEFAULT_CRAWL4AI_MCP_URL = "http://crawl4ai:11235/mcp/sse"


def _write_json_if_changed(path: Path, payload: dict) -> bool:
    rendered = json.dumps(payload, indent=2, sort_keys=True) + "\n"
    if path.exists():
        try:
            if path.read_text() == rendered:
                return False
        except OSError:
            pass
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(rendered)
    return True


def skills_link_target(configured: str, current: str | None = None) -> Path:
    """The directory Claude's skills link points at.

    ``SKILL_SOURCES_CURRENT`` (a skill-source store's ``current`` entry) wins
    only when it resolves to an existing directory; otherwise the single
    ``CLAUDE_CODE_SKILLS_PATH`` (the image bundle) applies, exactly as before.
    """
    if current:
        try:
            if Path(current).resolve(strict=True).is_dir():
                return Path(current)
        except OSError:
            pass
    return Path(configured)


def _ensure_skills_link(claude_dir: Path, target: Path) -> None:
    skills_link = claude_dir / "skills"
    if target.exists():
        if skills_link.is_symlink():
            try:
                if skills_link.resolve() == target.resolve():
                    return
            except OSError:
                pass
            skills_link.unlink()
        elif skills_link.exists():
            raise RuntimeError(
                f"Refusing to replace non-symlink Claude skills path: {skills_link}"
            )
        skills_link.symlink_to(target)
        logger.info("Claude skills linked: %s -> %s", skills_link, target)
        return
    logger.warning("Claude skills source missing; leaving %s untouched", target)


def _normalize_mcp_settings(settings: dict) -> dict:
    mcp_servers = settings.get("mcpServers")
    if not isinstance(mcp_servers, dict):
        mcp_servers = {}
    else:
        mcp_servers = dict(mcp_servers)

    legacy = mcp_servers.pop("llm-bawt-memory", None)
    legacy_url = legacy.get("url") if isinstance(legacy, dict) else None

    bawthub_url = (
        os.getenv("CLAUDE_CODE_BAWTHUB_MCP_URL")
        or legacy_url
        or _DEFAULT_BAWTHUB_MCP_URL
    )
    playwright_url = (
        os.getenv("CLAUDE_CODE_PLAYWRIGHT_MCP_URL") or _DEFAULT_PLAYWRIGHT_MCP_URL
    )
    crawl4ai_url = (
        os.getenv("CLAUDE_CODE_CRAWL4AI_MCP_URL") or _DEFAULT_CRAWL4AI_MCP_URL
    )

    # "http" is the only URL-based type the Agent SDK/CLI accepts here —
    # "url" is silently dropped (server never registers).
    mcp_servers[BAWTHUB_SERVER] = {
        "type": "http",
        "url": bawthub_url,
    }
    # Overwritten each boot like the others so the env var stays authoritative.
    mcp_servers["playwright"] = {
        "type": "http",
        "url": playwright_url,
    }

    # Crawl4AI exposes its native MCP server over SSE transport.
    crawl4ai_config: dict = {
        "type": "sse",
        "url": crawl4ai_url,
    }
    # Derived token file first, legacy env second (TASK-1476).
    crawl4ai_headers = crawl4ai_token.auth_headers()
    if crawl4ai_headers:
        crawl4ai_config["headers"] = crawl4ai_headers
    mcp_servers["crawl4ai"] = crawl4ai_config

    normalized = dict(settings)
    normalized["mcpServers"] = mcp_servers
    return normalized


def _ensure_compact_hook(settings: dict) -> dict:
    """Install our command hook without replacing user or other CLI hooks."""
    normalized = dict(settings)
    hooks = normalized.get("hooks")
    if hooks is None:
        hooks = {}
    if not isinstance(hooks, dict):
        logger.warning("Unexpected Claude hooks settings; leaving them unchanged")
        return normalized
    precompact = hooks.get("PreCompact", [])
    if not isinstance(precompact, list):
        logger.warning("Unexpected PreCompact hooks; leaving them unchanged")
        return normalized
    command = shlex.join([sys.executable, "-m", "claude_code_bridge.compact_hook"])
    if any(
        isinstance(group, dict) and any(
            isinstance(hook, dict) and hook.get("command") == command
            for hook in (group.get("hooks") or [])
        )
        for group in precompact
    ):
        return normalized
    normalized["hooks"] = {
        **hooks,
        "PreCompact": [*precompact, {
            "hooks": [{"type": "command", "command": command, "timeout": 10}],
        }],
    }
    return normalized


def bootstrap_claude_home() -> None:
    claude_dir = Path.home() / ".claude"
    claude_dir.mkdir(parents=True, exist_ok=True)

    _ensure_skills_link(claude_dir, skills_link_target(
        os.getenv("CLAUDE_CODE_SKILLS_PATH") or _DEFAULT_SKILLS_PATH,
        os.getenv("SKILL_SOURCES_CURRENT")))

    settings_path = claude_dir / "settings.json"
    settings: dict = {}
    if settings_path.exists():
        try:
            raw = json.loads(settings_path.read_text())
            if isinstance(raw, dict):
                settings = raw
        except Exception as exc:
            logger.warning("Failed to parse %s, rebuilding it: %s", settings_path, exc)

    from .skill_hooks import install_settings

    normalized = install_settings(_ensure_compact_hook(_normalize_mcp_settings(settings)))
    # Suppress Claude Code's built-in Co-Authored-By/PR attribution. Bots sign
    # commits with their own per-bot trailer (agent-skills git-commits skill);
    # the harness default otherwise gets appended alongside it.
    normalized["attribution"] = {"commit": "", "pr": ""}
    if _write_json_if_changed(settings_path, normalized):
        logger.info("Claude settings bootstrapped at %s", settings_path)
