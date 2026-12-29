"""Turn-end compaction of a chat bot's current conversation (TASK-3189).

A chat bot's raw history grows append-only (so the prompt prefix stays
cacheable) up to a compact threshold, a share of the model's prompt budget.
When a turn ends with the current thread over that threshold, the thread's
oldest raw turns are summarized right away until what stays raw fits the lower
target, the way Claude Code compacts. Older threads keep the scheduled
summarization job's trigger.

Compaction needs a maintenance (summarization) model. Without one, the bot
keeps the fixed ``history_tokens`` sliding window it had before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

from ..utils.token_estimate import estimate_message_tokens

logger = logging.getLogger(__name__)

THRESHOLD_KEY = "session_compact_threshold_pct"
TARGET_KEY = "session_compact_target_pct"


@dataclass(frozen=True)
class CompactionWindow:
    """Token sizes for one bot and model: compact above ``threshold`` down to ``target``."""

    threshold: int
    target: int


def compaction_window(
    budget: int, setting: Callable[[str], Any],
) -> CompactionWindow | None:
    """The window for a prompt ``budget``, or None when compaction is off.

    Off when the budget is unknown or the threshold share is 0. The target is
    clamped below the threshold so a compaction always frees room.
    """
    if budget <= 0:
        return None
    try:
        threshold_pct = int(setting(THRESHOLD_KEY))
        target_pct = int(setting(TARGET_KEY))
    except (TypeError, ValueError):
        return None
    threshold_pct = min(threshold_pct, 95)
    if threshold_pct <= 0:
        return None
    target_pct = max(1, min(target_pct, threshold_pct - 1)) if threshold_pct > 1 else 1
    threshold = budget * threshold_pct // 100
    target = budget * target_pct // 100
    if threshold <= 0 or target <= 0:
        return None
    return CompactionWindow(threshold=threshold, target=target)


def compaction_model_configured(config: Any, bot_id: str) -> bool:
    """Whether a summarization model is set (the bot's own choice, the job's model, else maintenance_model)."""
    try:
        if (config.resolve_summarization_job() or {}).get("model"):
            return True
        from ..runtime_settings import RuntimeSettingsStore, resolve_job_model, uses_own_job_model

        return uses_own_job_model(RuntimeSettingsStore(config), bot_id) or bool(
            resolve_job_model(config, "maintenance_model"))
    except Exception as e:  # noqa: BLE001 - unknown means no compaction, never a failed turn
        logger.debug("Compaction model lookup failed: %s", e)
        return False


def bot_compacts(config: Any, bot: Any, setting: Callable[[str], Any]) -> bool:
    """Whether this bot compacts its live threads at turn end (chat bot, window, model)."""
    if bot is None or getattr(bot, "bot_type", "chat") == "agent":
        return False
    try:
        from ..model_catalog import bot_model_ref

        _, _, budget = config.resolve_context_budget(bot_model_ref(config, bot))
        if compaction_window(int(budget or 0), setting) is None:
            return False
    except Exception as e:  # noqa: BLE001 - unknown means the job keeps every thread
        logger.debug("Compaction budget lookup failed: %s", e)
        return False
    return compaction_model_configured(config, bot.slug)


def live_thread_ids(engine: Any, bot_id: str) -> set[str]:
    """Active threads of ``bot_id``: turn-end compaction owns these, not the job."""
    from sqlalchemy import text

    with engine.connect() as conn:
        rows = conn.execute(
            text("SELECT id FROM sessions WHERE bot_id = :bot AND status = 'active'"
                 " AND ended_at IS NULL"),
            {"bot": bot_id},
        ).fetchall()
    return {str(r.id) for r in rows}


def job_skipped_threads(config: Any, bot: Any, setting: Callable[[str], Any],
                        summarizer: Any) -> set[str]:
    """Threads the scheduled job leaves to turn-end compaction (empty when the bot doesn't compact).

    Only live threads: once a thread is closed the job's own trigger applies
    to it again, so nothing waits indefinitely.
    """
    if not bot_compacts(config, bot, setting):
        return set()
    try:
        return live_thread_ids(summarizer._backend.engine, summarizer.bot_id)
    except Exception as e:  # noqa: BLE001 - keep the job's normal behavior
        logger.debug("Live thread lookup failed: %s", e)
        return set()


def _is_conversation(msg: Any) -> bool:
    return getattr(msg, "role", "") in ("user", "assistant") and bool(
        (getattr(msg, "content", "") or "").strip()
    )


def raw_conversation_tokens(messages: list) -> int:
    """Tokens of the unsummarized user/assistant rows compaction can fold."""
    return sum(estimate_message_tokens(m.content) for m in messages if _is_conversation(m))


def select_compaction_ids(
    messages: list, window: CompactionWindow, protected_recent_turns: int = 1,
) -> list[str]:
    """Ids of the oldest raw rows to summarize, or [] when under the threshold.

    ``messages`` is one thread's rows, chronological. Only user/assistant rows
    count and get folded: tool evidence and persona rows are never summarized.
    The newest ``protected_recent_turns`` user turns always stay raw. Folding
    stops at a user row so a summary never splits a question from its answer.
    """
    convo = [m for m in messages if _is_conversation(m) and getattr(m, "db_id", None)]
    total = sum(estimate_message_tokens(m.content) for m in convo)
    if total <= window.threshold:
        return []

    protected_from = len(convo)
    turns = 0
    for i in range(len(convo) - 1, -1, -1):
        if convo[i].role == "user":
            turns += 1
            protected_from = i
            if turns >= max(1, protected_recent_turns):
                break
    foldable = convo[:protected_from]

    picked: list = []
    remaining = total
    for msg in foldable:
        if remaining <= window.target and msg.role == "user":
            break
        picked.append(msg)
        remaining -= estimate_message_tokens(msg.content)
    return [str(m.db_id) for m in picked]


def current_thread_id(engine: Any, bot_id: str, user_id: str) -> str | None:
    """The user's active thread with this bot (the one a continuous turn writes to)."""
    from sqlalchemy import text

    with engine.connect() as conn:
        row = conn.execute(
            text("SELECT id FROM sessions WHERE bot_id = :bot AND user_id = :user"
                 " AND status = 'active' AND ended_at IS NULL"
                 " ORDER BY started_at DESC LIMIT 1"),
            {"bot": bot_id, "user": user_id},
        ).fetchone()
    return str(row.id) if row else None


def compact_thread(
    summarizer: Any, user_id: str, session_id: str | None, window: CompactionWindow,
    protected_recent_turns: int, max_tokens_per_chunk: int = 4000,
) -> dict:
    """Compact one of ``user_id``'s threads when it is over the threshold.

    ``session_id`` is the turn's explicit thread, else the user's active one.
    Rows are read here, owner-scoped and unsummarized only, so a stale turn-end
    view never folds another thread or another user's rows. No heuristic
    fallback: a failed model call leaves the rows raw, and the next turn tries
    again. ``summarize_session`` refuses a chunk whose sources another run
    folded first.
    """
    from sqlalchemy import text

    from .read_scope import history_owner_clause

    engine = summarizer._backend.engine
    thread = session_id or current_thread_id(engine, summarizer.bot_id, user_id)
    empty = {"session_id": thread, "summaries_created": 0, "messages_summarized": 0, "errors": []}
    if not thread:
        return empty
    params: dict = {"sid": thread}
    owner = history_owner_clause(params, bot_id=summarizer.bot_id, user_id=user_id)
    with engine.connect() as conn:
        rows = conn.execute(
            text(f"""
                SELECT id, role, content FROM {summarizer._backend._messages_table_name}
                WHERE session_id = :sid AND role IN ('user', 'assistant')
                  AND COALESCE(summarized, FALSE) = FALSE
                  AND COALESCE(recalled_history, FALSE) = FALSE AND {owner}
                ORDER BY timestamp ASC, id ASC
            """),
            params,
        ).fetchall()
    messages = [SimpleNamespace(db_id=r.id, role=r.role, content=r.content) for r in rows]
    ids = select_compaction_ids(messages, window, protected_recent_turns)
    if not ids:
        return empty
    result = summarizer.summarize_thread(
        thread, message_ids=ids, use_heuristic_fallback=False,
        min_messages=1, max_tokens_per_chunk=max_tokens_per_chunk,
    )
    return {
        "session_id": thread,
        "summaries_created": int(result.get("summaries_created", 0)),
        "messages_summarized": int(result.get("messages_summarized", 0)),
        "errors": list(result.get("errors", [])),
    }
