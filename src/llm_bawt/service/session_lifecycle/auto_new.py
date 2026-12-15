"""TASK-3279: start a fresh session before the compact threshold is reached.

The decision reads the active session's last terminal usage snapshot, so it is
taken from where the previous turn ended, never mid-turn. When it fires, the
next turn runs exactly like a typed ``/new <message>``: summarize the outgoing
thread, build the configured seed, rotate, and answer the message in the new
session. Native auto-compact remains the fallback for a single turn that
outgrows the threshold on its own.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

log = logging.getLogger(__name__)

AUTO_NEW_BACKENDS = frozenset({"claude-code", "codex"})


@dataclass(frozen=True)
class AutoNewDecision:
    percent_used: int
    trigger_percent: int
    resident_tokens: int
    compact_threshold: int
    usage_turn_id: str | None


def trigger_ratio_reached(resident: int | None, threshold: int | None, percent: int) -> bool:
    if percent <= 0 or not resident or not threshold or threshold <= 0:
        return False
    return resident * 100 >= threshold * percent


def auto_new_due(
    service: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
    backend_name: str, thread_binding: dict | None,
) -> AutoNewDecision | None:
    """Return a decision when this turn must start on a fresh session.

    Any failure to read the settings or the gauge keeps the session: a missed
    rotation only means native compaction still applies.
    """
    if backend_name not in AUTO_NEW_BACKENDS:
        return None
    binding = thread_binding or {}
    if binding.get("explicit_thread"):
        return None
    try:
        from ...runtime_setting_resolution import (
            resolve_bot_runtime_setting,
            resolve_global_runtime_setting,
        )

        if not _truthy(resolve_bot_runtime_setting(service.config, bot_id, "agent_auto_new")):
            return None
        percent = int(resolve_global_runtime_setting(service.config, "agent_auto_new_percent") or 0)
        bot_config = getattr(getattr(llm_bawt, "client", None), "_bot_config", None) or {}
        threshold = int(bot_config.get("compact_threshold") or 0)
        if percent <= 0 or threshold <= 0:
            return None
        from ...agent_context import AgentContextStore

        health = AgentContextStore(service.config).health(
            bot_id=bot_id, user_id=user_id, backend=backend_name,
            configured_ceiling=threshold,
        )
    except Exception:
        log.warning("auto /new check failed for bot=%s; keeping session", bot_id, exc_info=True)
        return None
    session_id = binding.get("thread_session_id")
    if session_id and health.get("session_id") and health["session_id"] != session_id:
        return None
    resident = health.get("resident_prompt_tokens")
    if not trigger_ratio_reached(resident, threshold, percent):
        return None
    return AutoNewDecision(
        percent_used=int(resident * 100 // threshold), trigger_percent=percent,
        resident_tokens=int(resident), compact_threshold=threshold,
        usage_turn_id=health.get("usage_turn_id"),
    )


def _truthy(value: Any) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def stamp_auto_new(usage: Any, decision: AutoNewDecision | None) -> Any:
    """Record the fresh-session action on the turn's usage for chat and history.

    A compaction reported by the same turn keeps its own action.
    """
    if decision is None or not isinstance(usage, dict) or usage.get("context_action"):
        return usage
    return {
        **usage,
        "context_action": "auto_new",
        "context_action_outcome": "success",
        "context_action_pre_tokens": decision.resident_tokens,
        "context_action_percent": decision.percent_used,
        "context_action_threshold": decision.compact_threshold,
    }
