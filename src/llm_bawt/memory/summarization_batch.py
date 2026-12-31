"""Summarize several sessions in one model call.

Used by the manual summarize and rebuild routes when the job model's window is
large enough that sessions need no chunking. Sessions the model skips, or
describes too vaguely, are left out of the result; ``HistorySummarizer`` gives
those the heuristic summary.
"""

from __future__ import annotations

import logging
from typing import Any

from ..models.message import Message
from ..prompts.text import prompt_text
from ..utils.token_estimate import estimate_tokens
from .summarization import (
    Session,
    _extract_json_object,
    compress_structured_summary_text,
    format_session_for_summarization,
    is_summary_low_quality,
)

logger = logging.getLogger(__name__)

# Reply room per session. Real summaries ran to about 490 tokens each (TASK-4924);
# a reply that is cut off loses the sessions at its end.
_REPLY_TOKENS_PER_SESSION = 640


def _batch_messages(sessions: list[Session], config: Any, bot_id: str) -> list[Message]:
    blob = "\n\n".join(
        f"### SESSION {idx}\nSESSION_INDEX: {idx}\nMESSAGE_COUNT: {session.message_count}\n"
        f"CONVERSATION:\n{format_session_for_summarization(session)}"
        for idx, session in enumerate(sessions, start=1)
    )
    return [
        Message(role="system", content=prompt_text(
            "history.summarization.batch.system", bot_id, {}, config=config)),
        Message(role="user", content=prompt_text(
            "history.summarization.batch", bot_id, {"sessions_blob": blob}, config=config)),
    ]


def _item_text(item: dict, session: Session) -> str:
    def field(name: str) -> str:
        return str(item.get(name, "")).strip()

    open_loops = field("open_loops")
    if cross_links := field("cross_session_links"):
        open_loops = f"{open_loops} Cross-session links: {cross_links}".strip()
    return compress_structured_summary_text(
        "\n".join((
            f"Summary: {field('summary')}".rstrip(),
            f"Key Details: {field('key_details')}".rstrip(),
            f"Intent: {field('intent')}".rstrip(),
            f"Tone: {field('tone')}".rstrip(),
            f"Open Loops: {open_loops}".rstrip(),
        )),
        source_session=session,
    )


def summarize_sessions_with_client(
    sessions: list[Session],
    client: Any,
    config: Any,
    *,
    bot_id: str,
    model_alias: str | None,
    max_prompt_tokens: int,
) -> dict[int, str] | None:
    """``{1-based session index: summary}``, or None when the caller should go one by one."""
    if client is None or not sessions:
        return None
    try:
        messages = _batch_messages(sessions, config, bot_id)
        if estimate_tokens(messages[1].content) > max_prompt_tokens:
            logger.warning("Batch of %d sessions is too large for %s", len(sessions), model_alias)
            return None

        model_max_tokens = int(config.get_model_max_tokens(model_alias) or 4096)
        limits = {
            "max_tokens": max(900, min(model_max_tokens, _REPLY_TOKENS_PER_SESSION * len(sessions))),
            "plaintext_output": True, "stream": False,
        }
        # json_object is the most widely supported JSON mode; retry once without it.
        response = client.query(messages=messages, temperature=0.2,
                                response_format={"type": "json_object"}, **limits)
        if not response:
            return None
        payload = _extract_json_object(response)
        if not payload:
            logger.error("Batch summarization returned non-JSON output; retrying without response_format")
            payload = _extract_json_object(
                client.query(messages=messages, temperature=0.1, **limits) or "")
        summaries = (payload or {}).get("summaries")
        if not isinstance(summaries, list):
            logger.error("Batch summarization returned no 'summaries' list")
            return None

        mapped: dict[int, str] = {}
        for item in summaries:
            try:
                index = int(item["session_index"])
            except (KeyError, TypeError, ValueError):
                continue
            if not 1 <= index <= len(sessions):
                continue
            session = sessions[index - 1]
            text = _item_text(item, session)
            if is_summary_low_quality(text, source_session=session):
                logger.info("Batch summary %d was too vague; dropped", index)
                continue
            mapped[index] = text
        return mapped or None
    except Exception as e:  # noqa: BLE001 - the caller falls back to one by one
        logger.error("Batch LLM summarization failed: %s", e)
        return None
