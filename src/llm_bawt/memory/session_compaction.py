"""Turn-end compaction of a chat bot's raw history (TASK-3189).

A chat bot's raw history grows append-only (so the prompt prefix stays
cacheable) up to a compact threshold, a share of the model's prompt budget.
When a turn ends over that threshold, the oldest raw turns are summarized right
away until what stays raw fits the lower target, the way Claude Code compacts.

Compaction needs a maintenance (summarization) model. Without one, the bot
keeps the fixed ``history_tokens`` sliding window it had before.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Callable

from ..setting_definitions import setting_default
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
    budget: int, setting: Callable[[str, Any], Any],
) -> CompactionWindow | None:
    """The window for a prompt ``budget``, or None when compaction is off.

    Off when the budget is unknown or the threshold share is 0. The target is
    clamped below the threshold so a compaction always frees room.
    """
    if budget <= 0:
        return None
    try:
        threshold_pct = int(setting(THRESHOLD_KEY, setting_default(THRESHOLD_KEY, 70)))
        target_pct = int(setting(TARGET_KEY, setting_default(TARGET_KEY, 40)))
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


def compaction_model_configured(config: Any) -> bool:
    """Whether a summarization model is set (the job's own model, else maintenance_model)."""
    try:
        if (config.resolve_summarization_job() or {}).get("model"):
            return True
        from ..runtime_settings import resolve_job_model

        return bool(resolve_job_model(config, "maintenance_model"))
    except Exception as e:  # noqa: BLE001 - unknown means no compaction, never a failed turn
        logger.debug("Compaction model lookup failed: %s", e)
        return False


def job_thread_budget(config: Any, bot: Any, setting: Callable[[str, Any], Any],
                      trigger_tokens: int) -> int:
    """Per-thread raw budget for the scheduled summarization job.

    The job folds a thread's raw rows beyond ``trigger_tokens``. For a chat bot
    that compacts at turn end, that would cut the live conversation at the
    trigger, so the job waits for the compact threshold instead.
    """
    if trigger_tokens <= 0 or bot is None or getattr(bot, "bot_type", "chat") == "agent":
        return trigger_tokens
    try:
        from ..model_catalog import bot_model_ref

        _, _, budget = config.resolve_context_budget(bot_model_ref(config, bot))
        window = compaction_window(int(budget or 0), setting)
    except Exception as e:  # noqa: BLE001 - keep the job's own trigger
        logger.debug("Compaction budget lookup failed: %s", e)
        return trigger_tokens
    if window is None or not compaction_model_configured(config):
        return trigger_tokens
    return max(trigger_tokens, window.threshold)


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

    ``messages`` is the bot's history pool (summary rows and raw rows,
    chronological). Only user/assistant rows count and get folded: tool
    evidence and persona rows are never summarized. The newest
    ``protected_recent_turns`` user turns always stay raw. Folding stops at a
    user row so a summary never splits a question from its answer.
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


def compact_messages(
    summarizer: Any, message_ids: list[str], user_id: str, max_tokens_per_chunk: int = 4000,
) -> dict:
    """Summarize the given raw rows, one thread at a time.

    Rows are re-read so only this user's still-unsummarized rows are folded:
    a row another run already summarized, or a stale id, is skipped. No
    heuristic fallback: a failed model call leaves the rows raw, and the
    assembler's threshold cap keeps the prompt in budget until the next try.
    """
    from sqlalchemy import text

    from .short_term_message_reads import history_owner_clause

    if not message_ids:
        return {"summaries_created": 0, "messages_summarized": 0, "errors": []}
    table = summarizer._backend._messages_table_name
    params: dict = {"ids": list(message_ids)}
    owner = history_owner_clause(params, bot_id=summarizer.bot_id, user_id=user_id)
    with summarizer._backend.engine.connect() as conn:
        rows = conn.execute(
            text(f"""
                SELECT id, session_id FROM {table}
                WHERE id = ANY(:ids) AND role IN ('user', 'assistant')
                  AND COALESCE(summarized, FALSE) = FALSE AND {owner}
                ORDER BY timestamp ASC, id ASC
            """),
            params,
        ).fetchall()
    by_thread: dict[str, list[str]] = {}
    for row in rows:
        by_thread.setdefault(str(row.session_id), []).append(str(row.id))

    created = folded = 0
    errors: list[str] = []
    for session_id, ids in by_thread.items():
        result = summarizer.summarize_thread(
            session_id, message_ids=ids, use_heuristic_fallback=False,
            min_messages=1, max_tokens_per_chunk=max_tokens_per_chunk,
        )
        created += int(result.get("summaries_created", 0))
        folded += int(result.get("messages_summarized", 0))
        errors.extend(result.get("errors", []))
    return {"summaries_created": created, "messages_summarized": folded, "errors": errors}
