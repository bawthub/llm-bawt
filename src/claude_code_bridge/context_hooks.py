"""What the bridge does when a Claude session's context changes: a skill loads, or it is compacted.

These are SDK callbacks, so they work the same wherever the CLI runs.
"""
from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable, Mapping
from typing import Any

from claude_agent_sdk import HookMatcher

from .compact_prompt_lookup import fetch_compact_prompt
from .skill_hooks import record, resume_reminder

logger = logging.getLogger(__name__)


def compact_guidance(
    data: Mapping[str, Any], api_url: str | None,
    *, lookup: Callable[[str | None], str | None] = fetch_compact_prompt,
) -> str:
    """The saved compaction prompt, unless the caller gave instructions of its own."""
    if data.get("trigger") not in {"auto", "manual"}:
        return ""
    custom = data.get("custom_instructions")
    if custom is not None and (not isinstance(custom, str) or custom.strip()):
        return ""
    return lookup(api_url) or ""


def context_hooks(env: Mapping[str, str], api_url: str | None) -> dict[str, list[HookMatcher]]:
    """The hooks of one run. ``env`` is what its CLI would have in the bridge."""

    def callback(answer: Callable[[Mapping[str, Any]], dict | None]):
        async def hook(data: Any, _tool_use_id: Any, _context: Any) -> dict:
            try:
                return await asyncio.to_thread(answer, data) or {}
            except Exception:
                logger.exception("context hook failed; the turn goes on without it")
                return {}

        return hook

    def guide(data: Mapping[str, Any]) -> dict | None:
        # The CLI adds this text to its summary request, as it does a hook command's output.
        text = compact_guidance(data, api_url)
        return {"systemMessage": text} if text else None

    return {
        "PostToolUse": [HookMatcher(matcher="Skill", hooks=[callback(lambda data: record(data, env))])],
        "PreCompact": [HookMatcher(hooks=[callback(guide)])],
        # Not "resume": every turn resumes, and nothing is lost then.
        "SessionStart": [HookMatcher(matcher="compact", hooks=[callback(lambda data: resume_reminder(data, env))])],
    }
