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
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import text

from ..scheduled_prompts.stale import STALE_KEY, settled

log = logging.getLogger(__name__)

AUTO_NEW_BACKENDS = frozenset({"claude-code", "codex"})
#: The chat outgrew its model and started over in the same thread (context_fit).
MODEL_WINDOW = "model_window"
#: An out-of-date prompt waits this long after its last change, so a burst of
#: edits costs one reset.
PROMPT_SETTLE_MINUTES = 10


@dataclass(frozen=True)
class AutoNewDecision:
    percent_used: int
    trigger_percent: int
    resident_tokens: int
    compact_threshold: int
    usage_turn_id: str | None
    # TASK-3394: "compact" (the previous turn ended near the threshold),
    # "idle_gap" (the session went quiet for conversation_gap_hours), or one of
    # quiet_session_due's: "cache_expired", "prompt_stale", "house_idle".
    # MODEL_WINDOW keeps the thread: compact_threshold is then the model's window.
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
        resolved = llm_bawt.config_resolver.resolve_scalar("conversation_gap_hours")
        if is_agent and resolved.source != SOURCE_BOT:
            return 0.0
        return float(resolved.value or 0)
    except Exception:
        log.warning("conversation_gap_hours lookup failed; no idle rotation", exc_info=True)
        return 0.0


def fresh_session_due(
    service: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
    backend_name: str, thread_binding: dict | None, is_agent: bool,
) -> AutoNewDecision | None:
    """The one automatic fresh-session decision for chat and agent bots.

    The idle gap applies to both bot types. The compact-threshold trigger is
    agent-only: chat bots compact in place at turn end (TASK-3189). The quiet
    session triggers are agent-only too. Nothing resets a bot between messages
    (TASK-5143). Who sent the message never matters;
    ``auto_new_source_allowed`` names the turns that keep their session.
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
    if decision is not None:
        return decision
    return quiet_session_due(
        service, llm_bawt, bot_id=bot_id, user_id=user_id,
        backend_name=backend_name, thread_binding=thread_binding,
    )


def quiet_session_due(
    service: Any, llm_bawt: Any, *, bot_id: str, user_id: str,
    backend_name: str, thread_binding: dict | None, now: float | None = None,
) -> AutoNewDecision | None:
    """Start fresh when the session has gone quiet and there is a reason to (TASK-3918).

    * ``cache_expired``: its prompt cache is gone and it is larger than
      ``agent_auto_new_cache_min_tokens`` (0 means any size). A fresh session
      already carries most of a smaller one (TASK-3954).
    * ``prompt_stale``: its cache is gone and its system prompt has been out of
      date for a while, at any size (TASK-1771).
    * ``house_idle``: an unpinned house tenant that has been quiet leaves its
      house with a fresh session, whatever its cache or size (TASK-2080).

    A private or inactive bot only starts fresh on a cache lifetime its own
    session recorded. An explicitly opened thread, an unknown size or any read
    failure keeps the session.
    """
    import time

    binding = thread_binding or {}
    session_id = binding.get("thread_session_id")
    if binding.get("explicit_thread") or not session_id:
        return None
    try:
        from ...bot_tags import BotTags
        from ...runtime_setting_resolution import (
            resolve_bot_runtime_setting,
            resolve_global_runtime_setting,
        )
        from ...utils.db import get_shared_engine
        from .cache_expiry import UNRECORDED_SECONDS, session_cache_expiry

        if not _truthy(resolve_bot_runtime_setting(
                service.config, bot_id, "agent_auto_new_cache_expired")):
            return None
        bot_config = getattr(getattr(llm_bawt, "client", None), "_bot_config", None) or {}
        model = str(bot_config.get("model") or "")
        expiry = session_cache_expiry(
            service.config, bot_id=bot_id, user_id=user_id, session_id=session_id,
            # A provider prefix ("openai_chatgpt/...") goes through the proxy.
            native_model=backend_name == "claude-code" and bool(model) and "/" not in model,
        )
        current = time.time() if now is None else now
        if expiry is None:
            return None
        expired = current >= expiry.expires_at

        def decision(reason: str, resident: int = 0) -> AutoNewDecision:
            return AutoNewDecision(
                percent_used=0, trigger_percent=0, resident_tokens=resident, compact_threshold=0,
                usage_turn_id=expiry.turn_id, reason=reason,
                idle_seconds=current - expiry.last_used_at,
            )

        def over_the_minimum() -> tuple[bool, int]:
            minimum = int(resolve_global_runtime_setting(
                service.config, "agent_auto_new_cache_min_tokens"))
            if minimum <= 0:
                return True, 0
            health = _session_health(
                service, bot_id=bot_id, user_id=user_id, backend_name=backend_name,
                session_id=session_id,
                threshold=int(bot_config.get("compact_threshold") or 0) or None,
            )
            resident = int((health or {}).get("resident_prompt_tokens") or 0)
            return resident > minimum, resident

        if expired and expiry.recorded:
            large, resident = over_the_minimum()
            if large:
                return decision("cache_expired", resident)
        if current < expiry.finished_at + UNRECORDED_SECONDS:
            return None  # the bot only just finished
        engine = get_shared_engine(service.config)
        if engine is None or BotTags(engine).excluded_reason(bot_id):
            return None
        if expired and not expiry.recorded:
            large, resident = over_the_minimum()
            if large:
                return decision("cache_expired", resident)
        marker, house_idle = _prompt_marker_and_house(
            engine, bot_id, session_id, quiet_since=current - UNRECORDED_SECONDS)
        if house_idle:
            return decision("house_idle")
        if expired and settled(
                marker, now=datetime.fromtimestamp(current, timezone.utc),
                settle_minutes=PROMPT_SETTLE_MINUTES):
            return decision("prompt_stale")
    except Exception:
        log.warning("quiet session check failed for bot=%s; keeping session",
                    bot_id, exc_info=True)
    return None


def _prompt_marker_and_house(
    engine: Any, bot_id: str, session_id: str, *, quiet_since: float,
) -> tuple[Any, bool]:
    """The session's stale-prompt marker, and whether the bot has sat idle in a house it didn't pin.

    Work in any of its threads keeps the house.
    """
    with engine.connect() as conn:
        row = conn.execute(text("""
            SELECT s.session_metadata -> CAST(:key AS text) AS marker,
                   COALESCE(b.house, '') <> '' AND NOT COALESCE(b.house_pinned, false)
                   AND NOT EXISTS (SELECT 1 FROM turn_logs t
                                   WHERE t.bot_id = b.slug AND t.ended_at > :quiet_since) AS tenant
            FROM sessions s JOIN bot_profiles b ON b.slug = s.bot_id
            WHERE s.id = :session AND s.bot_id = :bot
        """), {
            "key": STALE_KEY, "session": session_id, "bot": bot_id,
            "quiet_since": datetime.fromtimestamp(quiet_since, timezone.utc),
        }).mappings().first()
    return (row["marker"], bool(row["tenant"])) if row else (None, False)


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
    """Whether this turn may start a fresh session, for every trigger (TASK-3303).

    What the turn resumes decides, never who sent it (TASK-5143). Retries,
    setup and maintenance never rotate, and an explicit session policy on a
    delivery is the caller's own choice. Neither does a turn that only its
    session can make sense of: an answer names a choice, not the question, and
    a native tool approval is for the session that asked. (An MCP approval
    result is pinned to its session, so no trigger reaches it.) The producer
    comes from the trusted admission stamp, never request fields.
    """
    if getattr(request, "answered_question_id", None):
        return False
    if (getattr(request, "_internal_approval_claim", None) is not None
            and getattr(request, "continuation_payload", None) is None):
        return False
    inbound = getattr(request, "inter_bot_delivery_id", None)
    if not inbound:
        return True
    if getattr(request, "inter_bot_session_policy", None):
        return False
    try:
        record = service.dispatcher.store.get(inbound)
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
        "context_action_reason": decision.reason,
    }
