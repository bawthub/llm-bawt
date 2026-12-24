"""The ``turn_logs`` table: row model and lifecycle helpers.

Split out of ``turn_logs.py`` (TASK-1056) so the store module holds only data
access. ``turn_logs`` re-exports every public name here, so existing
``from .turn_logs import TurnLog`` imports keep working.
"""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import Boolean, Column, DateTime, String, Text
from sqlmodel import Field, SQLModel

# TASK-3751: the few turns whose usage records a context action (compaction).
# Queries must use this exact predicate so PostgreSQL picks the partial index
# (revision 0020).
CONTEXT_ACTION_SQL = "token_usage_json LIKE '%\"context_action\"%'"
# Terminal turn statuses — a turn in any of these is finished and no longer
# "in turn".  Non-terminal (in-progress) statuses are "streaming" (streaming
# path) and "pending" (non-streaming path).  Kept in ONE place so the
# ended_at stamp and any "is this bot in turn?"
# consumer agree on what "done" means.
TERMINAL_TURN_STATUSES = frozenset(
    {"ok", "completed", "error", "timeout", "cancelled", "aborted"}
)


def _extract_trigger_id(request_payload: dict) -> str | None:
    """Extract the last user message ID from a request payload."""
    messages = request_payload.get("messages")
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if not isinstance(message, dict) or str(message.get("role") or "") != "user":
            continue
        for key in ("id", "db_id", "message_id"):
            value = message.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
    return None


class TurnLog(SQLModel, table=True):
    """Persistent log for one chat turn."""

    __tablename__ = "turn_logs"

    id: str = Field(primary_key=True)
    created_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc),
        sa_column=Column(DateTime(timezone=True), nullable=False, index=True),
    )
    request_id: str | None = Field(default=None, index=True)
    path: str = Field(default="/v1/chat/completions", max_length=128)
    stream: bool = Field(default=False)
    model: str | None = Field(default=None, index=True)
    bot_id: str | None = Field(default=None)
    user_id: str | None = Field(default=None, index=True)
    status: str = Field(default="ok", max_length=32)
    latency_ms: float | None = Field(default=None)
    user_prompt: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    request_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    response_text: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    # TASK-360 (P4): partial model reasoning ("thinking") flushed DURING the turn
    # (mirrors response_text incremental persistence from TASK-286) so a mid-turn
    # cold reload can recover already-produced reasoning instead of losing it until
    # the final assistant row persists. Nullable; pre-existing rows stay NULL.
    reasoning: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    tool_calls_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    error_text: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    trigger_message_id: str | None = Field(default=None, index=True)
    assistant_message_id: str | None = Field(default=None, index=True)
    # TASK-2019: accounting snapshot, not task/conversation write authority.
    # NULL source means a legacy turn; unresolved attempts retain their reason.
    task_ref: str | None = Field(default=None, index=True, max_length=128)
    task_attribution_source: str | None = Field(default=None, max_length=32)
    agent_session_key: str | None = Field(default=None, max_length=128, index=True)
    agent_request_id: str | None = Field(default=None, max_length=128, index=True)
    # TASK-1232: the bridge backend the request was published to, persisted
    # with the ids above. Startup recovery's ``run.status`` asks only this
    # bridge; a row without it is never settled as absent.
    agent_backend: str | None = Field(default=None, sa_column=Column(String(64), nullable=True))
    # TASK-1243: the bound run's steer capabilities (``llm_bawt.steer_capabilities``),
    # written with the ids above. NULL on rows bound before it existed.
    agent_steer_caps: str | None = Field(default=None, sa_column=Column(String(64), nullable=True))
    animation: str | None = Field(default=None, sa_column=Column(String(255), nullable=True))
    # Per-turn token accounting from the upstream SDK (claude_code, etc.).
    # Stored as JSON text so older rows without this column still load cleanly.
    # Surfaced on TurnLogListItem / TurnLogDetail so the chat UI's per-bubble
    # usage pill survives reloads and history syncs.
    token_usage_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    # TASK-1501: the account quota report cached for this turn's access path
    # when it ended (see turn_quota_snapshot). NULL when none was cached.
    quota_snapshot_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    # Whether this turn's assistant output was scrubbed for TTS (voice-optimized
    # bots). Recorded so the scrub decision is tracked on the turn, not just
    # recomputed — single source of truth is should_scrub_for_tts().
    tts_scrubbed: bool | None = Field(default=None, sa_column=Column(Boolean, nullable=True))
    # --- Turn-lifecycle / continuation chain (TASK-269) ---
    # Why a turn ended.  Default "stop" (normal completion).  When the agent
    # asked an AskUserQuestion and deferred it, the turn ends cleanly with
    # end_reason="question" and question_id set to the originating tool_use_id —
    # the UI renders a first-class QuestionMessage off this instead of holding
    # the turn open.  Other terminal reasons: "error", "tool_limit", "aborted".
    end_reason: str | None = Field(default=None, sa_column=Column(String(32), nullable=True))
    # TASK-2836: structured terminal error code from the bridge ERROR event
    # (e.g. "usage_exhausted"); NULL when none was reported.
    error_code: str | None = Field(default=None, sa_column=Column(String(64), nullable=True))
    # TASK-2836 path C carry-back, on the failed primary turn: what its
    # secondary follow-up did, and the primary turn that was handed it.
    fallback_digest_json: str | None = Field(default=None, sa_column=Column(Text, nullable=True))
    fallback_digest_claimed_by: str | None = Field(
        default=None, sa_column=Column(String(64), nullable=True))
    # tool_use_id of the AskUserQuestion this turn ended on (FK-ish into
    # chat_pending_questions.tool_use_id).  Only set when end_reason="question".
    question_id: str | None = Field(default=None, index=True, max_length=128)
    # When this turn is the continuation that answered a prior question, point
    # back at the awaiting turn.  Lets the UI thread the chain and resolve the
    # prior QuestionMessage across tabs on turn_start{parent_turn_id}.
    parent_turn_id: str | None = Field(default=None, index=True, max_length=128)
    # Wall-clock completion timestamp.  NULL while the turn is in progress;
    # stamped exactly once on the first terminal transition.
    # This is the single, path-agnostic "is this
    # turn still running?" signal — `ended_at IS NULL` works identically for
    # streaming/non-streaming and local/agent-backend turns, unlike the
    # overloaded `status` string.  Also yields true turn duration and a clean
    # zombie sweep (NULL + old created_at).
    ended_at: datetime | None = Field(
        default=None,
        sa_column=Column(DateTime(timezone=True), nullable=True, index=True),
    )
    # TASK-1242: NULL is a legacy row and is never adopted by protocol recovery.
    # New admissions own "binding" immediately; owner-validated session setup
    # transitions to "open" before inference. Already-bound inserts may be open.
    terminal_protocol_state: str | None = Field(
        default=None, sa_column=Column(String(32), nullable=True),
    )
    history_session_id: str | None = Field(default=None)
    # TASK-3887: "main" (the bot's own conversation) or "side" (the one side
    # chat beside it). Each lane admits its own turn; see turn_admission.
    lane: str = Field(
        default="main",
        sa_column=Column(String(16), nullable=False, server_default="main"),
    )
    follower_owner: str | None = Field(default=None)
    follower_lease_until: datetime | None = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    terminal_snapshot_json: str | None = Field(
        default=None, sa_column=Column(Text, nullable=True),
    )
    terminal_history_projected_at: datetime | None = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    terminal_publication_deadline: datetime | None = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True),
    )
    terminal_published_stream_id: str | None = Field(default=None)
    terminal_published_at: datetime | None = Field(
        default=None, sa_column=Column(DateTime(timezone=True), nullable=True),
    )
