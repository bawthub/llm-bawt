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
    # TASK-3394: "compact" (the previous turn ended near the threshold),
    # "idle_gap" (the session went quiet for conversation_gap_hours) or
    # "cache_expired" (TASK-3918: a person wrote after the prompt cache expired).
    reason: str = "compact"
    idle_seconds: float | None = None


def idle_gap_due(
    llm_bawt: Any, *, gap_hours: float, thread_binding: dict | None,
    now: float | None = None,
) -> AutoNewDecision | None:
    """Start a fresh session when the active one has been quiet too long (TASK-3394).

    One rule for chat and agent bots. The active session's newest
    conversation row (the in-flight message aside) must be older than
    ``gap_hours``. A session with no rows of its own is already fresh, so a
    retried turn after the rotation never rotates twice. An explicitly opened
    thread never rotates. Any read failure keeps the session.
    """
    import time

    if (thread_binding or {}).get("explicit_thread"):
        return None
    try:
        gap = float(gap_hours or 0) * 3600
    except (TypeError, ValueError):
        return None
    if gap <= 0:
        return None
    try:
        refresh = getattr(llm_bawt, "_refresh_history_if_stale", None)
        if callable(refresh):
            refresh()
        history = getattr(llm_bawt, "history_manager", None)
        backend = getattr(history, "_db_backend", None)
        getter = getattr(backend, "get_active_session", None)
        active = getter() if callable(getter) else None
        active_id = (active or {}).get("id") if isinstance(active, dict) else None
        rows = [m for m in getattr(history, "messages", None) or []
                if getattr(m, "role", None) in ("user", "assistant")]
    except Exception:
        log.warning("idle-gap check failed; keeping session", exc_info=True)
        return None
    if rows and rows[-1].role == "user" and not getattr(rows[-1], "db_id", None):
        rows = rows[:-1]  # the in-flight message, not yet stored
    # The loaded pool is continuous across threads: a newer row in a
    # background or archived thread says nothing about the active session.
    rows = [m for m in rows if active_id and getattr(m, "session_id", None) == active_id]
    if not rows:
        return None
    stamp = getattr(rows[-1], "timestamp", None)
    if not stamp:
        return None
    idle = (time.time() if now is None else now) - float(stamp)
    if idle < gap:
        return None
    return AutoNewDecision(
        percent_used=0, trigger_percent=0, resident_tokens=0, compact_threshold=0,
        usage_turn_id=None, reason="idle_gap", idle_seconds=idle,
    )


def idle_gap_hours(llm_bawt: Any, *, is_agent: bool) -> float:
    """The bot's ``conversation_gap_hours`` for the idle-gap rotation.

    Chat bots use the resolved setting (default 30 minutes). An agent bot
    rotates on idle only when its own bot row sets the gap: coders wait on
    gates for long stretches and keep their working session by default.
    """
    from ...config_resolver import SOURCE_BOT

    try:
        resolved = llm_bawt.config_resolver.resolve_scalar(
            "conversation_gap_hours", fallback=0.5,
        )
        if is_agent and resolved.source != SOURCE_BOT:
            return 0.0
        return float(resolved.value or 0)
    except Exception:
        log.warning("conversation_gap_hours lookup failed; no idle rotation", exc_info=True)
        return 0.0


def fresh_session_due(
    service: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
    backend_name: str, thread_binding: dict | None, is_agent: bool,
    from_person: bool = False,
) -> AutoNewDecision | None:
    """The one automatic fresh-session decision for chat and agent bots.

    The idle gap applies to both bot types. The compact-threshold trigger is
    agent-only: chat bots compact in place at turn end (TASK-3189). The expired
    cache trigger is agent-only too, and only for a person's message.
    """
    if is_agent and backend_name not in AUTO_NEW_BACKENDS:
        return None  # no bridge that can reset with the message attached
    decision = idle_gap_due(
        llm_bawt, gap_hours=idle_gap_hours(llm_bawt, is_agent=is_agent),
        thread_binding=thread_binding,
    )
    if decision is not None or not is_agent:
        return decision
    decision = auto_new_due(
        service, llm_bawt, bot_id=bot_id, user_id=user_id,
        backend_name=backend_name, thread_binding=thread_binding,
    )
    if decision is not None or not from_person:
        return decision
    return cache_expired_due(
        service, llm_bawt, bot_id=bot_id, user_id=user_id,
        backend_name=backend_name, thread_binding=thread_binding,
    )


def cache_expired_due(
    service: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
    backend_name: str, thread_binding: dict | None, now: float | None = None,
) -> AutoNewDecision | None:
    """Start fresh once the session's own prompt cache has expired (TASK-3918).

    Only Claude Code records a cache expiry. An unknown expiry, an explicitly
    opened thread or any read failure keeps the session. So does a session no
    larger than ``agent_auto_new_cache_min_tokens``, or of unknown size: a fresh
    one already carries most of that (TASK-3954). 0 skips the size check.
    """
    import time

    binding = thread_binding or {}
    session_id = binding.get("thread_session_id")
    resident = 0
    if backend_name != "claude-code" or binding.get("explicit_thread") or not session_id:
        return None
    try:
        from ...runtime_setting_resolution import (
            resolve_bot_runtime_setting,
            resolve_global_runtime_setting,
        )
        from .cache_expiry import session_cache_expiry

        if not _truthy(resolve_bot_runtime_setting(
                service.config, bot_id, "agent_auto_new_cache_expired")):
            return None
        bot_config = getattr(getattr(llm_bawt, "client", None), "_bot_config", None) or {}
        model = str(bot_config.get("model") or "")
        expiry = session_cache_expiry(
            service.config, bot_id=bot_id, user_id=user_id, session_id=session_id,
            # A provider prefix ("openai_chatgpt/...") goes through the proxy.
            native_model=bool(model) and "/" not in model,
        )
        current = time.time() if now is None else now
        if expiry is None or current < expiry.expires_at:
            return None
        min_tokens = int(resolve_global_runtime_setting(
            service.config, "agent_auto_new_cache_min_tokens"))
        if min_tokens > 0:
            health = _session_health(
                service, bot_id=bot_id, user_id=user_id, backend_name=backend_name,
                session_id=session_id,
                threshold=int(bot_config.get("compact_threshold") or 0) or None,
            )
            resident = int((health or {}).get("resident_prompt_tokens") or 0)
            if resident <= min_tokens:
                return None
    except Exception:
        log.warning("prompt cache expiry check failed for bot=%s; keeping session",
                    bot_id, exc_info=True)
        return None
    return AutoNewDecision(
        percent_used=0, trigger_percent=0, resident_tokens=resident, compact_threshold=0,
        usage_turn_id=expiry.turn_id, reason="cache_expired",
        idle_seconds=current - expiry.last_used_at,
    )


def _session_health(
    service: Any, *, bot_id: str, user_id: str, backend_name: str,
    session_id: str | None, threshold: int | None,
) -> dict | None:
    """The active session's usage gauge, or None when it is another session's."""
    from ...agent_context import AgentContextStore

    health = AgentContextStore(service.config).health(
        bot_id=bot_id, user_id=user_id, backend=backend_name,
        configured_ceiling=threshold,
    )
    if session_id and health.get("session_id") and health["session_id"] != session_id:
        return None
    return health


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
        health = _session_health(
            service, bot_id=bot_id, user_id=user_id, backend_name=backend_name,
            session_id=binding.get("thread_session_id"), threshold=threshold,
        )
    except Exception:
        log.warning("auto /new check failed for bot=%s; keeping session", bot_id, exc_info=True)
        return None
    if health is None:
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


def sent_by_person(service: Any, request: Any) -> bool:
    """Whether a person wrote this turn's message (TASK-3918).

    A bot woken by another bot, a schedule, a finished job or an approval is
    mid-task. The delivery row's admission stamp decides, never request fields.
    """
    if (getattr(request, "_internal_approval_claim", None) is not None
            or getattr(request, "_internal_inter_bot_sender_id", None)
            or getattr(request, "answered_question_id", None)):
        return False
    inbound = getattr(request, "inter_bot_delivery_id", None)
    if not inbound:
        return True
    dispatcher = getattr(service, "_inter_bot_dispatcher", None)
    try:
        record = dispatcher.store.get(inbound) if dispatcher is not None else None
    except Exception:
        return False
    metadata = getattr(record, "metadata", None) or {}
    author = getattr(record, "author", None)
    return (metadata.get("_request_identity_producer") == "ordinary"
            and getattr(author, "entity_type", None) == "user")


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
        "context_action_reason": decision.reason,
    }
