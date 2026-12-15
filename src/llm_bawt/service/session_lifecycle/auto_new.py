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
    return resident * 100 > threshold * percent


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


# TASK-3303: producers whose turn never starts a fresh session. A retry
# re-runs a failed or interrupted turn whose session holds its partial work;
# setup and maintenance turns are system plumbing, not work.
NO_AUTO_NEW_PRODUCERS = frozenset({"retry", "setup", "maintenance"})


def auto_new_source_allowed(service: Any, request: Any) -> bool:
    """Whether this turn's source may start a fresh session (TASK-3303).

    The requirement is "any turn that ends > 80%". Human turns, bot sends, schedules
    and wake-ups all rotate; retries, setup and maintenance never do, and an
    explicit session policy on a delivery is the caller's own choice. The
    producer comes from the trusted admission stamp, never request fields.
    """
    inbound = getattr(request, "inter_bot_delivery_id", None)
    if not inbound:
        return True
    if getattr(request, "inter_bot_session_policy", None):
        return False
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    try:
        record = dispatcher.store.get(inbound) if dispatcher is not None else None
    except Exception:
        return False
    if record is None:
        return False
    metadata = getattr(record, "metadata", None) or {}
    if metadata.get("_session_policy_explicit"):
        # The sender chose this session's policy itself, "continue" included.
        return False
    producer = metadata.get("_request_identity_producer")
    return bool(producer) and producer not in NO_AUTO_NEW_PRODUCERS


def replayed_auto_new(
    service: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
    delivery_id: str, backend_name: str,
) -> tuple[dict, AutoNewDecision] | None:
    """A redispatched delivery whose earlier attempt already rotated (TASK-3303).

    The keyed successor exists, so the gauge now reads the fresh session.
    Replay the same reset from the archived predecessor (idempotent rotation,
    same seed source) instead of answering unseeded in the successor.
    """
    from ..agent_new_rotation import delivery_new_predecessor

    predecessor = delivery_new_predecessor(
        llm_bawt, bot_id=bot_id, user_id=user_id, delivery_id=delivery_id,
    )
    if not predecessor:
        return None
    binding = service._resolve_thread_sdk_key(
        llm_bawt, {"thread_session_id": predecessor}, backend_name,
    )
    bot_config = getattr(getattr(llm_bawt, "client", None), "_bot_config", None) or {}
    threshold = int(bot_config.get("compact_threshold") or 0)
    resident = _predecessor_resident(llm_bawt, predecessor)
    percent = int(resident * 100 // threshold) if resident and threshold > 0 else 0
    return binding, AutoNewDecision(
        percent_used=percent, trigger_percent=percent, resident_tokens=resident,
        compact_threshold=threshold, usage_turn_id=None,
    )


def _predecessor_resident(llm_bawt: Any, session_id: str) -> int:
    """The archived session's last terminal resident size, 0 when unknown."""
    backend = getattr(getattr(llm_bawt, "history_manager", None), "_db_backend", None)
    try:
        row = backend.get_session(session_id) if backend is not None else None
        stats = ((row or {}).get("session_metadata") or {}).get("context_stats") or {}
        usage = stats.get("usage") or {}
        return int(usage.get("resident_tokens") or usage.get("input_tokens") or 0)
    except Exception:
        return 0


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
