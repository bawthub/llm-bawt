"""One streamed turn: what it was started with, and what it has produced.

:class:`TurnStreamContext` is fixed once the turn starts. :class:`TurnProgress`
is the only part that changes: the worker thread writes it, and the finalizer
and the HTTP side read it.
"""
from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from threading import Event

    from agent_bridge.subscriber import RedisSubscriber

    from ..utils.speech_text import StreamingTTSScrubber
    from ..media.assets import MediaAssetStore
    from ..message_authorship import AuthorReference
    from .background_service import BackgroundService
    from .core import ServiceLLMBawt
    from .model_failure import ModelFailure
    from .schemas import ChatCompletionRequest
    from .session_lifecycle.auto_new import AutoNewDecision
    from .session_lifecycle.execution import PreparedChatSession
    from .tool_event_coordinator import ToolEventCoordinator
    from .turn_execution import TurnExecution
    from .turn_terminal_follower import TerminalFollower

# TASK-286: coalesce assistant text deltas into >= this many chars before
# publishing a ``text_delta`` to the unified Redis stream. A text block starts
# with no hold and doubles up to this, so a call can speak its first words at once.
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
# TASK-4311: the same, when the reply limit is what ended it.
OUT_OF_ROOM_ERROR = "the model ran out of room while thinking, before it could answer"
QUESTION_NOT_SAVED_ERROR = "the bot asked you a question, but it could not be saved, so you can't answer it here"


@dataclass(kw_only=True)
class TurnProgress:
    """What one turn has produced so far, and how it is ending."""

    text: str = ""
    # TASK-301: the model's reasoning, saved for display only.
    reasoning: str = ""
    # TASK-5043: BawtHub's own whole reply; no model runs and nothing reaches a bridge.
    ready_reply: str | None = None
    # TASK-5158: that reply is the bot's own words, such as its first hello, so it is saved as the bot's.
    ready_as_bot: bool = False
    # Picked by the embedding classifier once the reply is written (TASK-215).
    animation: str | None = None
    # What the tools returned, kept for the bot's next turn.
    tool_context: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    # ``{asset_id, kind}`` of media the agent saved during the turn, such as a
    # browser screenshot; attached to the reply.
    attachments: list[dict] = field(default_factory=list)
    # When the model was asked, and when it finished. 0 until then.
    started_at: float = 0.0
    finished_at: float = 0.0
    # What the provider measured, and the model it says it ran.
    token_usage: dict | None = None
    upstream_model: str | None = None
    # UTF-16 units of the reply already published as ``text_delta``.
    stream_text_offset: int = 0

    cancelled: bool = False
    abort_cause: str | None = None  # TASK-1231B: why the bridge itself cancelled
    # TASK-269: the question this turn is waiting on (its tool_use_id).
    question_id: str | None = None
    # A question of this turn has no stored row, so its form was not shown.
    question_save_failed: bool = False
    # TASK-292: the approval this turn is waiting on (its request id).
    approval_id: str | None = None
    # TASK-306: an approval whose row could not be saved, so the user never saw it.
    approval_persist_failure: dict | None = None
    # Cards already saved and shown, by id, so a repeated event adds nothing.
    handled_approvals: set[str] = field(default_factory=set)
    handled_questions: set[str] = field(default_factory=set)
    tool_start_persist_failures: int = 0

    terminal_error_text: str | None = None
    # TASK-3843: the plain message chat shows instead of terminal_error_text.
    model_failure: ModelFailure | None = None
    terminal_error_code: str | None = None  # TASK-2836
    compacting: bool = False  # the turn is inside a compaction right now
    # TASK-2872: the model's last reply had no text or tool call, even after
    # the silent retry; finalize records end_reason "empty_response".
    empty_response: bool = False
    empty_error: str = EMPTY_RESPONSE_ERROR
    # TASK-1750: a reset's stored ``{refs, tokens}`` skill facts, set by
    # apply_session_pin and forwarded to the bridge's /new acknowledgement.
    reset_skill_facts: dict | None = None

    def note_empty_reply(self) -> None:
        """Record that the model's last call gave nothing, and why.

        A model may end silently after saying its piece before a tool. One cut
        off at its limit had more to do, so that fails the turn even then.
        """
        from ..clients.usage_hook import ran_out_of_room
        from ..utils.provider_errors import FailedModelReply

        self.empty_response = True
        if ran_out_of_room():
            self.empty_error = OUT_OF_ROOM_ERROR
            if self.text.strip():
                raise FailedModelReply(OUT_OF_ROOM_ERROR)


@dataclass(frozen=True, kw_only=True)
class TurnStreamContext:
    """What one turn was started with, shared by everything that runs it.

    The fields with defaults are the ones a turn may not have. Following a run
    again after a restart (``turn_terminal_resume``) starts nothing, so it has
    no prompt, bot instance or reader.
    """

    svc: BackgroundService
    request: ChatCompletionRequest
    loop: asyncio.AbstractEventLoop
    turn_log_id: str
    bot_id: str
    user_id: str
    model_alias: str
    trigger_message_id: str | None
    assistant_message_id: str | None
    is_agent_backend: bool
    cancel_event: Event
    execution: TurnExecution | None
    # Writes the partial reply and the final record under this turn's lease.
    terminal_follower: TerminalFollower
    # Live events to every open window; None when Redis is not configured.
    redis_sub: RedisSubscriber | None
    tool_event_coordinator: ToolEventCoordinator
    # Turns the reply into speakable text; None when nothing reads it aloud.
    tts_scrubber: StreamingTTSScrubber | None
    # Preserve worker text/control/tool order through asynchronous Redis writes.
    publish_lock: asyncio.Lock = field(default_factory=asyncio.Lock)
    progress: TurnProgress = field(default_factory=TurnProgress)

    llm_bawt: ServiceLLMBawt | None = None
    # What the HTTP side reads, ending with None; set by the worker when done.
    chunk_queue: asyncio.Queue | None = None
    done_event: Event | None = None
    user_prompt: str = ""
    user_author: AuthorReference | None = None
    # Images for the model, and the ``{asset_id, kind}`` refs saved with the message.
    user_attachments: list[dict] = field(default_factory=list)
    attachments_to_persist: list[dict] = field(default_factory=list)
    media_store: MediaAssetStore | None = None
    # TASK-3368: a private agent turn's non-image files (``save_only``
    # bridge attachments), held in memory only.
    private_files: list[dict] = field(default_factory=list)
    # TASK-2502: model-only fleet-delivery lineage marker (outbound prefix).
    content_note: str | None = None
    # History pushed into a fresh agent session; [] is an explicit clean start.
    inject_seed_messages: list | None = None
    # TASK-252: request-local explicit-thread SDK binding
    # ({thread_session_id, thread_resume_id?}) or None for continuous turns.
    thread_binding: dict | None = None
    terminal_history_session_id: str | None = None
    bridge_reset_action: str | None = None
    bridge_prompt: str | None = None
    # TASK-3279: the automatic fresh-session decision this turn executed.
    auto_new: AutoNewDecision | None = None
    chat_reset: PreparedChatSession | None = None
    # TASK-701: opaque, signed current-turn capability forwarded only to
    # harnesses that support request-local MCP headers (Claude SDK today).
    task_turn_capability: str | None = None
    # TASK-2599: identity-only token for a regular bot's BawtHub MCP calls.
    mcp_turn_capability: str | None = None

    @property
    def replaced(self) -> bool:
        """A newer message to the same chat bot stopped this turn (TASK-4140)."""
        return self.progress.cancelled and getattr(self.cancel_event, "replaced", False)
