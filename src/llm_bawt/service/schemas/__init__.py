"""Pydantic schemas for the llm-bawt service API."""

import time
import uuid
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr, StrictBool, field_validator

from ...calls.handover import CallHandover
from ...inspection_admission import WebInspectionAdmission
from .status import SERVICE_VERSION

# =============================================================================
# OpenAI-Compatible Schemas
# =============================================================================

class ChatMessage(BaseModel):
    """OpenAI-compatible chat message.

    TASK-225: extended with ``attachment_ids`` so callers can attach
    images by reference to a ``media_assets`` row instead of inlining
    base64 in the content array. The server resolves each id at the
    LLM-call boundary via :class:`~llm_bawt.media.store.MediaStore` and
    persists a tiny ``{asset_id, kind}`` ref on the chat-history row.

    Backwards compatibility: the legacy multimodal shape
    ``content: [{type:"text"}, {type:"image_url"}]`` keeps working —
    Claude Code and other OpenAI-multimodal clients still send inline
    base64 image_url parts, and the server auto-uploads those to
    MediaStore so they too get a persistent asset_id and show up in
    history just like new-style uploads.
    """
    role: Literal["system", "user", "assistant", "function", "tool"]
    # list[dict] before str so Pydantic v2 left-to-right union matching
    # tries the list variant first for OpenAI content-array payloads.
    content: list[dict] | str | None = None
    name: str | None = None
    # TASK-225: optional list of ``ma_<ulid>`` ids referencing rows in the
    # ``media_assets`` table. Only meaningful on ``role=="user"`` — other
    # roles are ignored. Resolved server-side; clients never send base64.
    attachment_ids: list[str] | None = Field(
        default=None,
        description="Optional media_assets ids to attach (resolved server-side).",
    )


class ChatRequestAnimation(BaseModel):
    """One animation entry passed in by the caller (TASK-214).

    Mirrors the bawthub Prisma `AvatarAnimation` shape but only carries the
    fields llm-bawt needs at request time: name + description. Caller is
    expected to filter to enabled rows before sending.
    """
    name: str
    description: str | None = None


class McpToolResultContinuation(BaseModel):
    """Server-owned actual result of an already-executed approved MCP call."""

    kind: Literal["mcp_tool_result"] = "mcp_tool_result"
    approval_request_id: str
    original_tool_use_id: str | None = None
    tool_name: str
    result: Any
    is_error: bool = False


class ChatCompletionRequest(BaseModel):
    """OpenAI-compatible chat completion request."""
    model: str | None = None  # Optional, will use service default if not specified
    messages: list[ChatMessage]
    temperature: float = Field(default=0.7, ge=0.0, le=2.0)
    top_p: float = Field(default=1.0, ge=0.0, le=1.0)
    max_tokens: int | None = None
    stream: bool = False
    stop: str | list[str] | None = None
    presence_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    frequency_penalty: float = Field(default=0.0, ge=-2.0, le=2.0)
    user: str | None = None
    # llm-bawt extensions
    bot_id: str | None = Field(default=None, description="Bot personality to use")
    time_zone: str | None = Field(default=None, description="The IANA time zone of the user's browser; "
                                  "saved as theirs, so reminders and bots use their local time.")
    session_id: str | None = Field(
        default=None,
        description="TASK-251: converse in an explicitly selected thread — the "
        "turn persists to AND assembles context from this session. Absent "
        "(the primary mode): continuous history, byte-identical to before "
        "threads existed. Requested session must belong to (bot, user); "
        "deleted threads answer 410.",
    )
    lane: Literal["main", "side"] | None = Field(
        default=None, exclude=True,
        description="TASK-3887: 'side' asserts session_id is this bot's open side "
        "chat; anything else answers 409 side_ended and nothing is stored. It "
        "never selects a lane by itself: the session does.",
    )
    augment_memory: bool = Field(default=True, description="Whether to augment with memory context")
    include_summaries: bool = Field(default=True, description="Whether to inject conversation summary records into context")
    tts_mode: bool = Field(default=False, description="Whether to append TTS output formatting instructions to the system prompt")
    narrated: bool = Field(default=False, description="TASK-4696: on a call where Narrator, a live speech model, tells the user the short version of the reply. The bot is told to write in full (chat.narrated_prefix) in place of the tts_mode rules, and the stream also reports each tool step.")
    own_narrator: bool = Field(default=False, description="TASK-4751: with voice_input, the stream also carries short lines to say aloud while the bot works (service.narration), written by the narrator_model setting's model. A first frame with on=true says they will come; without it the caller speaks the reply itself.")
    narrator_pronoun: Literal["she", "he", "they"] = Field(default="they", description="With own_narrator: what Narrator calls the bot after its name, by the bot's own voice.")
    narrator_resume_heard: str | None = Field(default=None, max_length=900, description="With own_narrator and voice_input: the end of what played before the caller cut in and asked to continue.")
    voice_input: bool = Field(default=False, description="Speech-originated input: prefer durable next-tool-boundary steering of a busy compatible agent. Independent of TTS output formatting; typed chat must leave this false.")
    head_start_id: str | None = Field(default=None, max_length=64, description="TASK-5203: names one spoken message before it is sent. /v1/chat/head-start starts on its reply under this id, and only the message sent with the same id can use that reply.")
    after_turn: bool = Field(default=False, description="TASK-3514: the user chose 'Send after this turn': never steer this typed message into a running turn; it waits and runs as its own next turn.")
    send_past_freeze: bool = Field(default=False, description="TASK-2853: the user confirmed Send anyway on a freeze refusal. Their own chat message is admitted past the live system gates covering the bot (recorded as a user_send_now escalation); everything else stays frozen. Ignored for bot-authored requests.")
    join: str | None = Field(default=None, description="TASK-4901: the user's waiting message this one is shown as part of, or 'any'. It is added to that one if it still waits; otherwise it is its own message.")
    assistant_mode: bool = Field(default=False, description="Turn sent from the phone's side-key assistant: stamp chat.assistant_mode_prefix (voice rules plus when to ask a follow-up) on the outbound user message, for chatbots and agents. Replaces the agent voice prefix for the turn.")
    inject_user_prefix: bool = Field(default=False, description="For agent backends only: prepend chat.agent_user_prefix body to every user message. Survives agent-SDK session resume (unlike system prompt edits). Stacks independently with the voice-mode prefix.")
    client_system_context: str | None = Field(default=None, description="System context extracted from client messages (set by routes, not by callers)", exclude=True)
    ha_mode: bool = Field(default=False, description="HA-mode: cap history, force tool_choice=required on first call (set by routes)", exclude=True)
    user_message_id: str | None = Field(default=None, description="Frontend-generated UUID for the user message (used as trigger_message_id in turn logs)")
    assistant_message_id: str | None = Field(default=None, description="Frontend-generated UUID for the ASSISTANT reply row. Persisted as the assistant message id so the live streaming bubble and the reloaded history row share one id (single bubble). None → server mints one. Closes the EPIC TASK-217 assistant-identity gap.")
    # Durable inter-bot delivery correlation. These are server/MCP-generated,
    # optional for every ordinary chat caller, and deliberately ride the normal
    # chat path rather than creating a second execution mechanism.
    inter_bot_delivery_id: str | None = Field(default=None, description="Durable inter-bot delivery id (server-generated and claim-validated).")
    _internal_inter_bot_sender_id: str | None = PrivateAttr(default=None)
    # Dispatcher-stamped audit membership, never accepted from public JSON.
    _internal_inter_bot_delivery_ids: list[str] | None = PrivateAttr(default=None)
    # Others' messages sharing the user's turn; the model reads them, the user's message never holds them.
    _internal_batch_others: list[dict[str, Any]] | None = PrivateAttr(default=None)
    _internal_batch_carrier_id: str | None = PrivateAttr(default=None)  # the delivery they ride
    # Python-only authority: never accepted from public request JSON.
    _internal_approval_claim: tuple[str, str] | None = PrivateAttr(default=None)
    # Only the verified first-party web chat ingress stamps this proof.
    _inspection_web_admission: WebInspectionAdmission | None = PrivateAttr(default=None)
    inter_bot_turn_id: str | None = Field(default=None, description="Deterministic reserved turn id for a durable delivery.")
    inter_bot_bridge_request_id: str | None = Field(default=None, description="Deterministic bridge run id used to deduplicate transport retries.")
    inter_bot_claim_token: str | None = Field(default=None, description="Private dispatcher claim token; rejected unless it matches the durable delivery row.")
    inter_bot_timeout_seconds: float | None = Field(default=None, ge=1.0, le=86400.0, description="Request-local bridge inactivity timeout for a durable delivery.")
    inter_bot_session_policy: Literal["continue", "reset_retain_history", "reset_without_history"] | None = Field(
        default=None,
        description="Validated dispatcher-owned pre-delivery session policy.",
    )
    inter_bot_seed_session_id: str | None = Field(
        default=None,
        description="Dispatcher-resolved archived thread used only for retained-history reset seeding.",
    )
    inter_bot_reset_only: bool = Field(
        default=False,
        description="Server-stamped standalone reset: no model-visible follow-up task.",
    )
    inter_bot_typed_follow_up: bool = Field(
        default=False,
        description="Server-stamped typed /new with a separate model-visible task.",
    )
    # TASK-269: continuation-turn linkage.  Set when this turn is answering a
    # prior deferred AskUserQuestion.  parent_turn_id threads the chain (and
    # drives cross-tab resolution via turn_start{parent_turn_id}); when
    # answered_question_id is set, the new turn is recorded as the one that
    # carried the answer back to the agent.
    parent_turn_id: str | None = Field(default=None, description="TASK-269: the awaiting turn this continuation answers")
    answered_question_id: str | None = Field(default=None, description="TASK-269: tool_use_id of the question this continuation answers")
    continuation_payload: McpToolResultContinuation | None = Field(
        default=None,
        exclude=True,
        description="Server-owned persisted MCP result delivered on a continuation turn.",
    )
    call_handover_ticket: str | None = Field(default=None, description="TASK-4241: the signed ticket a live call carries to the bot it was moved to, sent with the caller's first words to that bot.")
    call_pickup_said: str | None = Field(default=None, description="TASK-4754: what the call itself said when that bot came on, sent with the ticket.")
    # Not excluded: a queued request must keep it. drop_server_fields clears a caller's.
    call_handover: CallHandover | None = Field(default=None, description="Server-owned: the opened ticket (set by the chat route, not by callers).")
    # TASK-214: animations + avatar visibility now flow on each request.
    # The avatar catalog is owned by the bawthub frontend; llm-bawt is stateless
    # w.r.t. animations. `avatar_visible` is currently informational (consumed
    # by the embedding classifier added in TASK-215).
    animations: list[ChatRequestAnimation] | None = Field(
        default=None,
        description="Available avatar animations the model can pick from when tts_mode=true. "
                    "When None or empty, no animation tool is injected. "
                    "Owned by bawthub frontend (Prisma).",
    )
    avatar_visible: bool | None = Field(
        default=None,
        description="Whether an avatar is currently being rendered on the client. "
                    "TASK-215 will gate animation work on this so we don't waste "
                    "compute when no one can see the animation.",
    )

    @field_validator("session_id")
    @classmethod
    def _trim_session_id(cls, value: str | None) -> str | None:
        # Every reader must look up the same id. A blank one stays an unknown
        # conversation, never "none selected".
        return value.strip() or value if value else value

    def drop_server_fields(self) -> None:
        """Clear what only server code may set. A route calls this on a caller's request."""
        self.client_system_context = None
        self.ha_mode = False
        self.continuation_payload = None
        self.call_handover = None

    def model_copy(self, *, update: dict[str, Any] | None = None, deep: bool = False):
        # A copy is a new ingress/execution object, not another admission read.
        # In particular, update= must never promote proof to a changed tuple.
        copied = super().model_copy(update=update, deep=deep)
        copied.__dict__.pop("_inspection_web_admission", None)
        copied._inspection_web_admission = None
        return copied


class ChatCompletionChoice(BaseModel):
    """OpenAI-compatible chat completion choice."""
    index: int
    message: ChatMessage
    finish_reason: str | None = "stop"


class UsageInfo(BaseModel):
    """Token usage information."""
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    """OpenAI-compatible chat completion response."""
    id: str = Field(default_factory=lambda: f"chatcmpl-{uuid.uuid4().hex[:12]}")
    object: str = "chat.completion"
    created: int = Field(default_factory=lambda: int(time.time()))
    model: str
    choices: list[ChatCompletionChoice]
    usage: UsageInfo | None = None


class ChatCompletionChunk(BaseModel):
    """OpenAI-compatible streaming chunk."""
    id: str
    object: str = "chat.completion.chunk"
    created: int
    model: str
    choices: list[dict]














# =============================================================================
# Model Definition CRUD Schemas
# =============================================================================













class PersonaResponse(BaseModel):
    """A switchable persona prompt (TASK-477). Global / shareable across bots."""

    id: int
    key: str
    title: str
    body: str
    updated_at: datetime | None = None
    created_at: datetime | None = None


class PersonaCreateRequest(BaseModel):
    """Create a new global persona."""

    title: str
    body: str


class PersonaUpdateRequest(BaseModel):
    """Edit an existing persona (creates a new version)."""

    title: str | None = None
    body: str | None = None




















class TurnLogListItem(BaseModel):
    """Summary row for one persisted turn log."""
    id: str
    # TASK-3887: "main", or "side" for a turn of the bot's side chat.
    lane: str = "main"
    created_at: datetime
    request_id: str | None = None
    path: str
    stream: bool = False
    model: str | None = None
    bot_id: str | None = None
    user_id: str | None = None
    status: str
    latency_ms: float | None = None
    user_prompt: str | None = None
    response_preview: str | None = None
    response_tail: str | None = None
    response_chars: int = 0
    response_preview_truncated: bool = False
    tool_call_count: int = 0
    error_text: str | None = None
    animation: str | None = None
    agent_session_key: str | None = None
    agent_request_id: str | None = None
    trigger_message_id: str | None = None
    trigger_author: dict[str, str | None] | None = None  # the trigger's author envelope, as in history; None when unknown
    trigger_hidden: bool = False  # trigger user message was hidden (ignored); chat must not resurrect it
    reply_hidden: bool = False  # the same for the reply (TASK-4223)
    session_id: str | None = None  # owned durable trigger session for active-target comparison
    private: bool = False  # the turn belongs to the private conversation session_id
    assistant_message_id: str | None = None
    # Per-turn token accounting from the upstream SDK (claude_code, etc.).
    # Shape: {input_tokens, cache_read_tokens, cache_creation_tokens,
    #         output_tokens, context_window, max_output_tokens, total_cost_usd}.
    # None when the upstream backend doesn't expose usage info.
    token_usage: dict[str, Any] | None = None
    # TASK-1501: the account quota reading cached when the turn ended; None if none.
    quota_snapshot: dict[str, Any] | None = None
    # TASK-5067: an agent's finished reply with no tool call recorded; None when unknown.
    no_tools_recorded: bool | None = None
    # TASK-269 turn lifecycle / continuation chain.
    end_reason: str | None = None
    question_id: str | None = None
    parent_turn_id: str | None = None
    # Wall-clock completion time. None = turn still in progress (the single
    # path-agnostic in-flight signal; supersedes the status="streaming" proxy).
    ended_at: datetime | None = None
    # Embedded question row (chat_pending_questions.row_to_dict) when this turn
    # ended with end_reason="question" — lets the UI render a QuestionMessage
    # straight from history hydration without a second fetch.
    question: dict[str, Any] | None = None
    # TASK-661: per-turn changed-file summary (same shape the live
    # turn_complete.changed_files event carries). None/omitted when the turn
    # changed no files. Lets the chat UI hydrate file links on refresh via the
    # existing turn-log backfill graft.
    changed_files: dict[str, Any] | None = None
    live_phase: dict[str, Any] | None = None  # TASK-1074: transient, in-flight rows only (upstream_status.LiveTurnPhases)
    # TASK-1243: sorted steer capabilities of an in-flight row's run; None once ended.
    steer_caps: list[str] | None = None
    # TASK-5042: the user's messages an in-flight run hasn't read yet (upstream_status.LiveTurnPhases).
    waiting_steers: list[dict[str, Any]] | None = None


class TurnLogListResponse(BaseModel):
    """Response for listing persisted turn logs."""
    turns: list[TurnLogListItem]
    total_count: int
    filters: dict[str, Any] = Field(default_factory=dict)


class TurnLogDetail(BaseModel):
    """Detailed persisted turn log."""
    id: str
    created_at: datetime
    request_id: str | None = None
    path: str
    stream: bool = False
    model: str | None = None
    bot_id: str | None = None
    user_id: str | None = None
    status: str
    latency_ms: float | None = None
    user_prompt: str | None = None
    request: Any | None = None
    response: str | None = None
    # TASK-360 (P4): partial/persisted model reasoning ("thinking") so a cold
    # reload mid-turn can recover already-produced reasoning.
    reasoning: str | None = None
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    # TASK-2110: per-LLM-response records (ordinal derived per host parent).
    responses: list[dict[str, Any]] = Field(default_factory=list)
    workers: list[dict[str, Any]] = Field(default_factory=list)  # TASK-2169
    # TASK-502: provider-bound bodies captured at proxy egress, per upstream
    # call. Empty for bots that bypass the proxy (native Anthropic).
    egress_requests: list[dict[str, Any]] = Field(default_factory=list)
    error_text: str | None = None
    animation: str | None = None
    agent_session_key: str | None = None
    agent_request_id: str | None = None
    token_usage: dict[str, Any] | None = None
    quota_snapshot: dict[str, Any] | None = None
    # TASK-5067: an agent's finished reply with no tool call recorded; None when unknown.
    no_tools_recorded: bool | None = None
    # TASK-269 turn lifecycle / continuation chain.
    end_reason: str | None = None
    question_id: str | None = None
    parent_turn_id: str | None = None
    question: dict[str, Any] | None = None
    # TASK-2921: lets a bell entry open the chat at this turn's messages.
    trigger_message_id: str | None = None
    assistant_message_id: str | None = None
    # Set for a private conversation's turn only.
    session_id: str | None = None
    private: bool = False


class RecentBotTurn(BaseModel):
    """Compact summary of the most recent turn for one bot.

    Returned by ``GET /v1/turn-logs/recent-by-bot``. Designed for dashboard
    "last activity per bot" views: enough information to render a tile
    (who, when, what was said, how many tools fired, did it succeed) without
    a follow-up fetch.
    """
    bot_id: str
    turn_id: str
    created_at: datetime
    model: str | None = None
    status: str
    latency_ms: float | None = None
    user_prompt_preview: str | None = None
    response_preview: str | None = None
    response_tail: str | None = None
    response_chars: int = 0
    response_preview_truncated: bool = False
    tool_call_count: int = 0
    token_usage: dict[str, Any] | None = None
    quota_snapshot: dict[str, Any] | None = None
    trigger_message_id: str | None = None


class RecentByBotsResponse(BaseModel):
    """Single response carrying one ``RecentBotTurn`` per bot.

    Sorted by ``created_at`` descending so the most recently active bot is
    first. Bots in the request's ``bot_ids`` filter that have no turn in the
    window are simply absent from ``turns`` — the caller can detect "no
    activity" by checking which slugs are missing.
    """
    turns: list[RecentBotTurn]


class ToolCallEvent(BaseModel):
    """Tool-call event linked to one trigger history message."""
    turn_id: str
    turn_ended_at: datetime | None = None
    created_at: datetime
    request_id: str | None = None
    model: str | None = None
    bot_id: str | None = None
    user_id: str | None = None
    message_id: str
    message_role: str = "user"
    message_timestamp: float | None = None
    tool_call_count: int = 0
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    # TASK-2110: per-LLM-response records (ordinal derived per host parent).
    responses: list[dict[str, Any]] = Field(default_factory=list)
    # TASK-2169: actual sub-agent workers (task identity, status, usage).
    workers: list[dict[str, Any]] = Field(default_factory=list)


class ToolCallEventsResponse(BaseModel):
    """Tool-call events for history annotation in UI/CLI."""
    events: list[ToolCallEvent]
    total_count: int
    filters: dict[str, Any] = Field(default_factory=dict)


class ServiceStatusResponse(BaseModel):
    """Service health and status."""
    status: str = "ok"
    version: str = SERVICE_VERSION
    healthy: bool = True
    uptime_seconds: float
    tasks_processed: int
    tasks_pending: int
    worker_running: bool = False
    models_loaded: list[str] = []
    current_model: str | None = None
    default_model: str | None = None
    default_bot: str | None = None
    available_models: list[str] = []
    # Health checks
    checks: dict[str, str] = Field(default_factory=dict)
    # Database / memory
    database_connected: bool = False
    database_host: str | None = None
    database_error: str | None = None
    messages_count: int = 0
    embeddings_available: bool = False
    # llm-bawt MCP server
    mcp_mode: str = "embedded"
    mcp_status: str = "up"
    mcp_url: str | None = None
    mcp_http_status: int | None = None


# =============================================================================
# Full System Status (mirrors core.status.SystemStatus)
# =============================================================================































# Memory Management Models




























class RawCompletionRequest(BaseModel):
    """Request for raw LLM completion without bot/memory overhead.

    Use this for utility tasks like memory consolidation, summarization, etc.
    """
    prompt: str
    system: str | None = None
    image_url: str | None = None  # Validated data URI from the media prompt-expansion route
    # Both fields are combined in order; utility completion validates every URI
    # and rejects more than 32 images or 20 MiB decoded total before querying.
    image_urls: list[str] = Field(default_factory=list)
    model: str | None = None  # Inherits global maintenance_model when omitted
    max_tokens: int = 500
    temperature: float = 0.7
    # Usage-rollup label for the calling feature (TASK-1538); no effect on the call.
    caller: str | None = Field(default=None, max_length=64, pattern=r"^[a-z0-9_.-]+$")
    # The bot whose text this is: the call is charged to it, and a model BawtHub
    # picked by itself must be one that may see its chats (TASK-4773).
    usage_bot_id: str | None = Field(default=None, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")


class RawCompletionResponse(BaseModel):
    """Response from raw LLM completion."""
    content: str
    model: str
    tokens: int | None = None
    elapsed_ms: float


# History Summarization Models












# Profile Attribute Models
class UserProfileAttribute(BaseModel):
    """A single profile attribute."""
    id: int | None = None
    owner_bot_id: str | None = None
    category: str
    key: str
    value: Any
    confidence: float = 1.0
    source: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class ProfileAttributeUpdateRequest(BaseModel):
    """Request payload for updating an existing profile attribute."""
    value: Any | None = None
    confidence: float | None = Field(default=None, ge=0.0, le=1.0)
    source: str | None = None


class ProfileAttributeUpsertRequest(BaseModel):
    """Request payload for creating/updating a profile attribute by identity."""

    entity_type: Literal["user", "bot"]
    entity_id: str
    category: str
    key: str
    value: Any
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    source: str = "explicit"


# Unified Profile Models
class ProfileDetail(BaseModel):
    """Generic profile detail with attributes for any entity type (user or bot)."""
    entity_type: str  # "user" or "bot"
    entity_id: str
    email: str | None = None
    is_service: bool = False
    display_name: str | None = None
    description: str | None = None
    color: str | None = None
    avatar: str | None = None
    avatar_render: str | None = None
    summary: str | None = None
    summary_updated_at: str | None = None
    attributes: list[UserProfileAttribute] = []
    created_at: str | None = None


class ProfileSummaryRegenerateRequest(BaseModel):
    entity_type: Literal["user", "bot"] = "user"
    entity_id: str = Field(min_length=1, max_length=100)


class ProfileSummaryRegenerated(BaseModel):
    entity_id: str
    summary: str
    summary_updated_at: datetime


class ProfileUpdateRequest(BaseModel):
    """Request payload for updating core profile fields."""
    is_service: StrictBool | None = None
    display_name: str | None = None
    description: str | None = None
    summary: str | None = None
    email: str | None = None
    color: str | None = None
    avatar: str | None = None


class ProfileListResponse(BaseModel):
    """Response for listing profiles of a given type."""
    profiles: list[ProfileDetail]
    total_count: int


class ProfileAttributeListResponse(BaseModel):
    """Response for listing profile attributes."""
    attributes: list[UserProfileAttribute]
    total_count: int
    filters: dict[str, Any] = Field(default_factory=dict)

# =============================================================================
# Runtime Settings Schemas
# =============================================================================

class RuntimeSettingItem(BaseModel):
    """Runtime setting key/value item."""
    key: str
    value: Any


class RuntimeSettingsResponse(BaseModel):
    """List runtime settings for a scope."""
    scope_type: str
    scope_id: str
    settings: list[RuntimeSettingItem]


class RuntimeSettingRecord(BaseModel):
    """One runtime setting row with scope metadata."""
    scope_type: str
    scope_id: str
    key: str
    value: Any
    updated_at: datetime | None = None


class RuntimeSettingsListResponse(BaseModel):
    """List runtime settings across scopes."""
    settings: list[RuntimeSettingRecord]
    total_count: int
    filters: dict[str, Any] = Field(default_factory=dict)


class RuntimeSettingUpsertRequest(BaseModel):
    """Upsert one runtime setting."""
    scope_type: Literal["global", "bot"]
    # 128 = runtime_settings.scope_id / key width (TASK-2204).
    scope_id: str | None = Field(default=None, max_length=128)
    key: str = Field(max_length=128)
    value: Any


class RuntimeSettingBatchItem(BaseModel):
    """One runtime setting upsert in a batch request."""
    scope_type: Literal["global", "bot"]
    # 128 = runtime_settings.scope_id / key width (TASK-2204).
    scope_id: str | None = Field(default=None, max_length=128)
    key: str = Field(max_length=128)
    value: Any


class RuntimeSettingBatchUpsertRequest(BaseModel):
    """Batch upsert runtime settings."""
    items: list[RuntimeSettingBatchItem]


class PromptTemplateResponse(BaseModel):
    """Resolved or exact prompt template payload."""

    key: str
    title: str
    category: str
    format: str = "plain_text"
    body: str
    scope_type: str
    scope_id: str
    source: str
    provenance: str | None = None
    default_version: str | None = None
    effective_version: str | None = None
    default_outdated: bool = False
    required_vars: list[str] = Field(default_factory=list)
    placeholders: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_at: datetime | None = None
    updated_by: str | None = None
    # A retired built-in prompt: read-only, superseded by ``replaced_by``.
    deprecated: bool = False
    replaced_by: str | None = None


class PromptTemplateListResponse(BaseModel):
    """Response for listing prompt templates.

    Returns the FULL body for every prompt. For agent-context-safe lookups
    (just names, scope, source) use PromptTemplateIndexResponse via
    `GET /v1/prompts/index` — that route omits body/placeholders/metadata.
    """

    prompts: list[PromptTemplateResponse]
    total_count: int
    filters: dict[str, Any] = Field(default_factory=dict)


class PromptTemplateSummary(BaseModel):
    """Lightweight prompt-template entry — names and locators, no body.

    Use this when an agent (or a UI) needs to enumerate available prompts to
    decide which one to fetch in full. `body_length` is the only signal about
    the body itself — useful for "is this empty" / "is this huge" decisions
    without paying the context cost of the actual text.
    """

    key: str
    title: str
    category: str
    format: str = "plain_text"
    scope_type: str
    scope_id: str
    source: str
    provenance: str | None = None
    default_version: str | None = None
    effective_version: str | None = None
    default_outdated: bool = False
    body_length: int = 0
    updated_at: datetime | None = None
    updated_by: str | None = None
    deprecated: bool = False
    replaced_by: str | None = None


class PromptTemplateIndexResponse(BaseModel):
    """Compact prompt listing — names and metadata only, no bodies.

    Same filters as PromptTemplateListResponse, but each entry is a
    PromptTemplateSummary. Safe for agents to enumerate without dragging
    every prompt body into their context window.
    """

    prompts: list[PromptTemplateSummary]
    total_count: int
    filters: dict[str, Any] = Field(default_factory=dict)


class PromptTemplateUpsertRequest(BaseModel):
    """Create or update one prompt template."""

    body: str
    title: str | None = None
    category: str | None = None
    format: str = "plain_text"
    scope_type: Literal["global", "bot"] = "global"
    scope_id: str | None = None
    required_vars: list[str] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    updated_by: str | None = None
    change_note: str | None = None
    # The body the edit began from; a newer stored one is a 409 `prompt_changed`.
    expected_body: str | None = None


class PromptTemplateValidateRequest(BaseModel):
    """Validate a candidate prompt body."""

    body: str | None = None
    required_vars: list[str] | None = None
    variables: dict[str, Any] = Field(default_factory=dict)


class PromptTemplateValidateResponse(BaseModel):
    """Validation result for a prompt template."""

    valid: bool
    required_vars: list[str] = Field(default_factory=list)
    placeholders: list[str] = Field(default_factory=list)
    missing_required: list[str] = Field(default_factory=list)
    unknown_placeholders: list[str] = Field(default_factory=list)
    rendered_preview: str | None = None
    errors: list[str] = Field(default_factory=list)


class PromptTemplateVersionResponse(BaseModel):
    """One stored prompt template version."""

    version: int
    body: str
    change_note: str | None = None
    created_by: str | None = None
    created_at: datetime


class PromptTemplateVersionsResponse(BaseModel):
    """Version history for a prompt key/scope."""

    key: str
    scope_type: str
    scope_id: str
    versions: list[PromptTemplateVersionResponse]
    total_count: int


class PromptTemplateSeedResponse(BaseModel):
    """Result of seeding built-in prompt templates into the DB."""

    created: int
    skipped: int
    total: int
    seeded_keys: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Avatar animation schemas
# ---------------------------------------------------------------------------
# TASK-214: the CRUD schemas (AvatarAnimationBase / Create / Update / Response)
# were used only by the deleted /v1/avatar/animations routes. The catalog now
# lives in bawthub Prisma. Per-request animation entries use the lighter
# ChatRequestAnimation defined near the top of this module.


# TASK-557: model/bot-catalog + history/memory schema domains were split
# into sibling modules. Re-imported here so `from ..schemas import X` is unchanged.
from .tasks import (  # noqa: E402,F401
    TaskSubmitRequest,
    TaskSubmitResponse,
    TaskStatusResponse,
    TaskListItem,
    TaskListResponse,
    ScheduledJobInfo,
    ScheduledJobsResponse,
    JobRunInfo,
    JobRunsResponse,
)
from .status import (  # noqa: E402,F401
    ServiceInfoSchema,
    MemoryInfoSchema,
    ModelStatusInfoSchema,
    DependencyInfoSchema,
    McpInfoSchema,
    BotSummarySchema,
    ConfigInfoSchema,
    SystemStatusResponse,
    HealthResponse,
)
from .models import (  # noqa: E402,F401
    ModelPricing,
    ModelInfo,
    ModelsResponse,
    ModelSwitchRequest,
    ModelSwitchResponse,
    ModelDetail,
)
from .history_memory import (  # noqa: E402,F401
    HistoryMessage,
    HistoryDream,
    HistoryResponse,
    HistorySearchAllMessage,
    HistorySearchAllResponse,
    HistoryClearResponse,
    MemoryStatsResponse,
    MemoryForgetRequest,
    MemoryForgetResponse,
    MemoryRestoreResponse,
    MessagePreview,
    MessagesPreviewResponse,
    SummarizableSession,
    SummarizePreviewResponse,
    SummarizeResponse,
    SummaryInfo,
    ListSummariesResponse,
    DeleteSummaryResponse,
)
from .bots import (  # noqa: E402,F401
    BotKind,
    BotInfo,
    BotsResponse,
    BotProfileResponse,
    BotProfileUpsertRequest,
    BotProfilePatchRequest,
    BotCreateRequest,
    BotProfileListResponse,
    BotTagUse,
    BotTagResponse,
    BotTagCatalogResponse,
    BotTagCreateRequest,
    BotTagPatchRequest,
    BotTagInstructionsRequest,
    BotTagAssignmentRemovedResponse,
)
