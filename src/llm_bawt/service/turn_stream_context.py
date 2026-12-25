"""TASK-622: shared per-turn streaming state (extracted from chat_streaming.py).

``TurnStreamContext`` carries every local the extracted turn-worker / publisher
methods used to capture as closures. It is threaded BY REFERENCE, so the mutable
holder lists (``*_holder``) and the approval/await guard sets stay shared with
``chat_completion_stream`` exactly as they were when these were nested closures.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

# TASK-286: coalesce assistant text deltas into >= this many chars before
# publishing a ``text_delta`` to the unified Redis stream.
_TEXT_DELTA_FLUSH_CHARS = 80
# TASK-2613: a stream goes quiet after text (e.g. the model is writing a tool
# input); the producer then emits one internal STREAM_IDLE_ITEM so the
# sub-threshold text tail is published instead of waiting for the tool_call.
STREAM_IDLE_FLUSH_S = 0.25
STREAM_IDLE_ITEM = {"event": "stream_idle"}
# TASK-3455: text that stops this long without a paragraph break or tool call
# (the model is thinking) ends the speech block so the voice says it now.
SPEECH_IDLE_S = 1.0
SPEECH_IDLE_ITEM = {"event": "speech_idle"}
# Bounded retry for the row behind an approval card or question form (TASK-306).
_CARD_PERSIST_MAX_ATTEMPTS = 3
_CARD_PERSIST_BACKOFF_S = 0.25
# TASK-2872: shown when a model reply has no text and no tool call (for
# example reasoning-only output) even after the one silent retry.
EMPTY_RESPONSE_ERROR = "the model returned an empty reply"
QUESTION_NOT_SAVED_ERROR = "the bot asked you a question, but it could not be saved, so you can't answer it here"


@dataclass
class TurnStreamContext:
    """Per-turn state shared between the coordinator and the turn worker."""

    svc: Any  # the composed BackgroundService (was ``self`` in the closures)
    _approval_handled: Any
    _await_handled: Any
    _redis_sub: Any
    _tool_event_coordinator: Any
    _upstream_model: Any
    agent_attachments_holder: Any
    animation_holder: Any
    approval_id_holder: Any
    approval_persist_failed_holder: Any
    assistant_message_id: Any
    attachments_to_persist: Any
    bot_id: Any
    cancel_event: Any
    cancelled_holder: Any
    chunk_queue: Any
    done_event: Any
    full_response_holder: Any
    inject_seed_messages: Any
    is_agent_backend: Any
    llm_bawt: Any
    loop: Any
    media_store: Any
    model_alias: Any
    question_id_holder: Any
    reasoning_holder: Any
    request: Any
    timing_holder: Any
    token_usage_holder: Any
    tool_call_details_holder: Any
    tool_context_holder: Any
    trigger_message_id: Any
    tts_scrub: Any
    tts_scrubber: Any
    turn_log_id: Any
    user_attachments: Any
    user_author: Any
    user_id: Any
    user_prompt: Any
    # TASK-252: request-local explicit-thread SDK binding
    # ({thread_session_id, thread_resume_id?}) or None for continuous turns.
    thread_binding: Any = None
    # TASK-3368: a private agent turn's non-image files (``save_only``
    # bridge attachments), held in memory only.
    private_files: Any = None
    bridge_reset_action: str | None = None
    bridge_prompt: str | None = None
    # TASK-3279: the automatic fresh-session decision this turn executed.
    auto_new: Any = None
    # TASK-2502: model-only fleet-delivery lineage marker (outbound prefix).
    content_note: str | None = None
    chat_reset: Any = None
    # TASK-1750: a reset's stored ``{refs, tokens}`` skill facts, set by
    # apply_session_pin and forwarded to the bridge's /new acknowledgement.
    reset_skill_facts: dict | None = None
    # TASK-701: opaque, signed current-turn capability forwarded only to
    # harnesses that support request-local MCP headers (Claude SDK today).
    task_turn_capability: str | None = None
    # TASK-2599: identity-only token for a regular bot's BawtHub MCP calls.
    mcp_turn_capability: str | None = None
    execution: Any = None
    terminal_follower: Any = None
    terminal_history_session_id: str | None = None
    terminal_error_text: str | None = None
    # TASK-3843: the plain message chat shows instead of terminal_error_text.
    model_failure: Any = None
    terminal_error_code: str | None = None  # TASK-2836
    abort_cause: str | None = None  # TASK-1231B: why the bridge itself cancelled
    # TASK-2872: the model's last reply had no text or tool call, even after
    # the silent retry; finalize records end_reason "empty_response".
    empty_response: bool = False
    # A question of this turn has no stored row, so its form was not shown.
    question_save_failed: bool = False
    # Preserve worker text/control/tool order through asynchronous Redis writes.
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    stream_text_offset: int = 0
    tool_start_persist_failures: int = 0

    @property
    def replaced(self) -> bool:
        """A newer message to the same chat bot stopped this turn (TASK-4140)."""
        return bool(self.cancelled_holder[0]) and getattr(self.cancel_event, "replaced", False)
