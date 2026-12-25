"""The instructions a bridge itself sends a model (TASK-3975).

Their text is in the app's prompt registry, category ``bridge``, like every other
prompt. A bridge refreshes its copy of the saved edits at most every
``CACHE_SECONDS``, when a turn starts; :func:`bridge_prompt` then needs no
network. A text never fetched, or one that can't be used, is the shipped default.
One text serves every bot: a per-bot edit of these keys is not read.
"""
from __future__ import annotations

import json
import logging
import time
from collections.abc import Iterable, Mapping

import httpx
from agent_bridge.shared_tls import shared_tls

from llm_bawt.prompts.text import usable_text

logger = logging.getLogger(__name__)

CATEGORY = "bridge"
CACHE_SECONDS = 300.0
RETRY_SECONDS = 30.0
#: Carries edited hook texts to the CLI hook processes, which can't see this one.
HOOK_PROMPTS_ENV = "BAWT_HOOK_PROMPTS"
#: Linux refuses to start a process with one env entry over 128 KiB.
HOOK_PROMPTS_MAX_BYTES = 100_000

_saved: dict[str, str] = {}
_refresh_at = 0.0


async def refresh_bridge_prompts(app_api_url: str | None) -> None:
    """Fetch the bridge texts when the copy is due; keep the last copy on failure."""
    global _saved, _refresh_at
    now = time.monotonic()
    if not app_api_url or now < _refresh_at:
        return
    _refresh_at = now + RETRY_SECONDS  # also keeps parallel turns from all asking
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=5) as client:
            resp = await client.get(f"{app_api_url}/v1/prompts", params={"category": CATEGORY})
            resp.raise_for_status()
            saved = {item["key"]: item["body"] for item in resp.json()["prompts"]
                     if item["scope_type"] == "global"}
    except Exception as error:
        logger.warning("bridge prompts could not be fetched (%s); keeping the last ones", error)
        return
    _saved, _refresh_at = saved, now + CACHE_SECONDS


def bridge_prompt(key: str, **variables: object) -> str:
    return usable_text(key, _saved.get(key), variables or None)


def hook_prompts_env(keys: Iterable[str]) -> dict[str, str]:
    """The env carrying the saved texts of ``keys``; ``{}`` before the first fetch.

    A text that would overfill the entry is left out, so its hook uses the shipped one.
    """
    encoded = ""
    saved: dict[str, str] = {}
    for key in keys:
        if key not in _saved:
            continue
        candidate = json.dumps({**saved, key: _saved[key]})  # ASCII, so length is bytes
        if len(candidate) > HOOK_PROMPTS_MAX_BYTES:
            logger.warning("saved prompt %s is too long for hooks; they use the shipped text", key)
            continue
        saved[key], encoded = _saved[key], candidate
    return {HOOK_PROMPTS_ENV: encoded} if saved else {}


def hook_prompt(env: Mapping[str, str], key: str, **variables: object) -> str:
    """A hook process's :func:`bridge_prompt`, from the env its bridge gave the CLI."""
    try:
        saved = json.loads(env.get(HOOK_PROMPTS_ENV) or "{}").get(key)
    except (ValueError, AttributeError):
        saved = None
    return usable_text(key, saved if isinstance(saved, str) else None, variables or None)


__all__ = ["CACHE_SECONDS", "CATEGORY", "HOOK_PROMPTS_ENV", "bridge_prompt", "hook_prompt",
           "hook_prompts_env", "refresh_bridge_prompts"]
