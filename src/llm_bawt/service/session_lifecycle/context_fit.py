"""TASK-4641: a chat that outgrew its model starts over from its own recent history.

A chat keeps one agent transcript across model changes. Moved to a model with a
smaller window it can already be past that window, and the CLI would then ask
the new model to summarize more than it can read. Instead the same thread lets
go of that transcript and is seeded from its own history, sized to the model
(as after transcript retention). No model call, so the old model isn't needed.
"""
from __future__ import annotations

import json
import logging
from collections.abc import Iterable
from typing import Any

from sqlalchemy import text

from agent_bridge.context_limits import largest_prompt

from ...context_usage import is_estimated_context
from ...utils.token_estimate import estimate_message_tokens
from .auto_new import AUTO_NEW_BACKENDS, MODEL_WINDOW, AutoNewDecision

log = logging.getLogger(__name__)

# Several turns, because a failed one ends without a measurement.
_RECENT_USAGE = text("""
    SELECT t.token_usage_json
    FROM turn_logs t
    JOIN messages m ON m.bot_id=:storage_bot AND m.id=t.trigger_message_id
    WHERE t.bot_id=:bot AND t.user_id=:user AND m.session_id=:session
      AND t.ended_at IS NOT NULL AND t.token_usage_json IS NOT NULL
    ORDER BY t.created_at DESC, t.id DESC LIMIT 20
""")


def last_measured_size(usages: Iterable[str | None]) -> int:
    """The newest measured transcript size, 0 when none was measured."""
    for raw in usages:
        try:
            usage = json.loads(raw or "null")
        except (TypeError, ValueError):
            continue
        if not isinstance(usage, dict) or is_estimated_context(usage):
            continue
        resident = int(usage.get("resident_tokens") or 0)
        if resident > 0:
            return resident
    return 0


def _transcript_size(config: Any, *, bot_id: str, user_id: str, session_id: str) -> int:
    from ...memory.postgresql import _sanitize_table_name
    from ...utils.db import get_shared_engine

    engine = get_shared_engine(config)
    if engine is None:
        return 0
    with engine.connect() as conn:
        return last_measured_size(conn.execute(_RECENT_USAGE, {
            "bot": bot_id, "storage_bot": _sanitize_table_name(bot_id),
            "user": user_id, "session": session_id,
        }).scalars())


def _side_parent(llm_bawt: Any, session_id: str) -> str | None:
    row = llm_bawt.history_manager._db_backend.get_session(session_id) or {}
    return (row.get("session_metadata") or {}).get("side_of")


def refit_to_model(
    service: Any, llm_bawt: Any, thread_binding: dict | None, *,
    bot_id: str, user_id: str, backend_name: str, message: str,
) -> tuple[dict | None, AutoNewDecision | None]:
    """The binding to run with, and why it changed (None when the chat fits).

    Any failure to read the size keeps the transcript.
    """
    binding = thread_binding or {}
    session_id = binding.get("thread_session_id")
    if (backend_name not in AUTO_NEW_BACKENDS or not session_id
            or not binding.get("thread_resume_id")):
        return thread_binding, None
    try:
        bot_config = getattr(getattr(llm_bawt, "client", None), "_bot_config", None) or {}
        window = int(bot_config.get("context_window") or 0)
        if window <= 0:
            return thread_binding, None
        # A side chat's first turn resumes the main chat's transcript.
        forking = bool(binding.get("fork_session"))
        owner = _side_parent(llm_bawt, session_id) if forking else session_id
        if not owner:
            return thread_binding, None
        size = _transcript_size(service.config, bot_id=bot_id, user_id=user_id, session_id=owner)
        if not size or size + estimate_message_tokens(message or "") <= largest_prompt(window):
            return thread_binding, None
        refit = {key: value for key, value in binding.items()
                 if key not in ("thread_resume_id", "fork_session")}
        if forking:
            from ..side_chat import latest_message_id

            latest = latest_message_id(
                getattr(service._turn_log_store, "engine", None), bot_id, owner)
            if latest:
                refit["fork_from"] = {"session_id": owner, "at_message_id": latest}
        else:
            refit["transcript_released"] = True
    except Exception:
        log.warning("context fit check failed for bot=%s; keeping session", bot_id, exc_info=True)
        return thread_binding, None
    log.info("chat no longer fits its model: bot=%s thread=%s size=%s window=%s; "
             "reseeding from its own history", bot_id, session_id, size, window)
    return refit, AutoNewDecision(
        percent_used=0, trigger_percent=0, resident_tokens=size, compact_threshold=window,
        usage_turn_id=None, reason=MODEL_WINDOW,
    )
