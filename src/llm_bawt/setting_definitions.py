"""Typed setting definitions with bot-type applicability (TASK-491/492).

The counterpart to ``DEFAULT_PROMPT_DEFINITIONS`` (bodies) for scalar/flag
settings. Every tunable declares its type, default, which bot_type(s) it applies
to, and where it is stored. This metadata is the single source of truth the
effective-config inspector and the frontend consume so they can render/mark only
the settings that actually apply to a given bot — killing the class of confusion
where an inert flag (e.g. ``include_summaries`` on an agent bot) is shown as if
it did something.

This registry does NOT itself resolve values — resolution stays in
``ConfigResolver``. It only declares the shape and applicability.
"""

from dataclasses import dataclass, field


# Storage backends a setting can live in.
STORAGE_RUNTIME_SETTING = "runtime_setting"        # runtime_settings table (scoped)
STORAGE_BOT_COLUMN = "bot_profiles_column"          # a first-class bot_profiles column
STORAGE_AGENT_BACKEND_CONFIG = "agent_backend_config"  # legacy JSON blob (being retired)
STORAGE_REQUEST_FLAG = "request_flag"               # per-turn request-only flag

BOT_TYPES_ALL = ("chat", "agent")

# The four canonical ``history_scope`` values: the full cross-product of the two
# independent carry-bits decoded by ``utils.history.scope_flags``. Anything that
# accepts a scope (e.g. a scheduled reset's continuity override) validates
# against this tuple rather than restating it.
HISTORY_SCOPES: tuple[str, ...] = ("inline+summaries", "inline", "summaries", "none")

# Tier-1 offline-summarization job parameters (TASK-602/610). ONE global-only
# dict; never bot-aware, never model-catalog policy. These are the canonical
# CODE defaults (fresh install / no DB row). TASK-614 later inserts the
# operator-intent dict from the migrated DB rows (which honors min=4, the value
# a key-mismatch bug had been silently ignoring); the resolver merges any stored
# dict OVER these per-key so a partial row can't drop a field.
SUMMARIZATION_JOB_DEFAULTS = {
    "session_gap_seconds": 3600,        # gap that splits history into sessions
    "min_messages_per_session": 2,      # min msgs for a session to be summarizable
    "protected_recent_turns": 3,        # recent turns the JOB never folds into a summary
    "trigger_tokens": 12000,            # recent raw kept verbatim before older folds
    "model": None,                      # None = inherit maintenance_model
}


# Tuning page topic groups (TASK-3195), in display order.
GROUP_CONVERSATION = "Conversation & memory"
GROUP_AGENTS = "Claude Code agents"
GROUP_MODELS = "Models"
GROUP_VOICE = "Voice"
GROUP_SYSTEM = "System & URLs"
SETTING_GROUPS: tuple[str, ...] = (
    GROUP_CONVERSATION, GROUP_AGENTS, GROUP_MODELS, GROUP_VOICE, GROUP_SYSTEM,
)


@dataclass(frozen=True)
class SettingDefinition:
    """One typed setting."""

    key: str
    type: str  # "bool" | "int" | "float" | "str" | "string_list" | "json"
    default: object
    applies_to: tuple[str, ...]  # bot types this setting affects
    storage: str
    label: str = ""
    help: str = ""
    # Legacy key names this setting replaced. Display-only provenance for the
    # config route; nothing migrates or reads these keys.
    legacy_keys: tuple[str, ...] = field(default_factory=tuple)
    # Optional frontend render hint. Blank = render by ``type``; "model" tells
    # the UI to render a model-alias picker (dropdown of /v1/models) instead of
    # a free-text box. Surfaced verbatim in /v1/config/schema (TASK-522).
    ui_widget: str = ""
    # Topic the Tuning page groups this setting under (TASK-3195): one of
    # SETTING_GROUPS. Every definition declares one.
    group: str = ""


# Canonical typed settings. Keyed by setting key.
SETTING_DEFINITIONS: dict[str, SettingDefinition] = {
    # API balances are not settings: see /v1/usage/{provider}/balance (TASK-1461).
    # --- session-memory continuity (TASK-492: unifies the two flags) ---------
    "session_memory_continuity": SettingDefinition(
        key="session_memory_continuity",
        type="bool",
        default=True,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Carry prior conversation into context",
        help=(
            "Coarse master gate — a MIRROR of history_scope (TASK-518): true iff "
            "history_scope != 'none' (i.e. at least one of inline history / "
            "summaries is on). Kept as its own key so legacy readers (bridge seed "
            "gate, migrations) need no change. UI writes it derived; history_scope "
            "is the real source of truth for what gets carried."
        ),
        legacy_keys=("include_summaries", "seed_summary_on_new_session"),
    ),
    # --- history scope: the two independent carry-bits (TASK-493/518) ---------
    # NOTE: modelled as a constrained str until the registry grows a real "enum"
    # type. It encodes TWO INDEPENDENT bits, substring-tested: include_history =
    # "inline" in scope, include_summaries = "summaries" in scope. The four
    # canonical values are the full cross-product; there is no coupling between
    # the two axes (see utils.history.scope_flags).
    "history_scope": SettingDefinition(
        key="history_scope",
        type="str",
        default="inline+summaries",
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="History scope",
        help=(
            "What prior context is carried, as two independent bits: "
            "'inline+summaries' (recent messages + rolling summaries), "
            "'inline' (recent messages only), "
            "'summaries' (dense summary-only, no raw messages), or "
            "'none' (carry nothing). Absorbs the legacy include_summaries flag."
        ),
        legacy_keys=("include_summaries",),
    ),
    # --- Tier-3 context-generation policy (TASK-602/611) ----------------------
    # Bot-aware sizing of the two independent history_scope buckets. Global +
    # per-bot override (lean agents vs. aware chat bots). These decide HOW BIG
    # each bucket is; history_scope decides WHICH buckets. Distinct from Tier-1
    # job params (summarization_job, global-only) and Tier-2 physical limits
    # (resolve_context_budget, model-aware). The allocation ladder that consumes
    # history_tokens is a separate task; this registers + resolves the settings.
    "history_tokens": SettingDefinition(
        key="history_tokens",
        type="int",
        default=12000,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Raw history token budget",
        help=(
            "Tokens of recent raw conversation to carry (the inline-history "
            "bucket). Bounded on purpose — NEVER 0=fill-the-window (the footgun "
            "TASK-602 exists to kill). A lean agent can set this small (raw-only "
            "recent window, summaries off via history_scope) while a chat bot "
            "carries more. Absorbs the positive-valued legacy max_context_tokens "
            "bot overrides; the old 0=auto total-budget meaning is gone (Tier-2 "
            "resolve_context_budget owns the total budget now)."
        ),
        legacy_keys=("max_context_tokens",),
    ),
    "history_max_age_hours": SettingDefinition(
        key="history_max_age_hours",
        type="int",
        default=0,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Raw history max age (hours)",
        help=(
            "Age bound on the raw inline-history bucket (TASK-647): messages "
            "older than this many hours are excluded from context regardless of "
            "the history_tokens budget. 0 = no age limit (default). Bounds raw "
            "history ONLY — summaries are unaffected (they carry their own "
            "temporal framing and are capped by summary_count). A stale-enough "
            "conversation therefore seeds summary-first instead of replaying "
            "day-old raw messages."
        ),
    ),
    "summary_count": SettingDefinition(
        key="summary_count",
        type="int",
        default=5,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Summaries in context",
        help=(
            "Max rolling summaries injected into the prompt. 0 = carry no "
            "summaries (a raw-only bot, same effect as history_scope without "
            "'summaries'). Absorbs the legacy summarization_max_in_context."
        ),
        legacy_keys=("summarization_max_in_context",),
    ),
    # TASK-3189: chat bots grow raw history to a compact threshold, then
    # summarize the oldest turns at turn end down to the target.
    "session_compact_threshold_pct": SettingDefinition(
        key="session_compact_threshold_pct",
        type="int",
        default=70,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Compact at (% of prompt budget)",
        help=(
            "Raw conversation grows unchanged until it reaches this share of "
            "the model's prompt budget; when a turn ends above it, the oldest "
            "turns are summarized right away. Needs a maintenance model; "
            "without one the bot keeps the fixed history_tokens window. "
            "0 = off (always the history_tokens window)."
        ),
    ),
    "session_compact_target_pct": SettingDefinition(
        key="session_compact_target_pct",
        type="int",
        default=40,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Compact down to (% of prompt budget)",
        help=(
            "After a compaction, this share of the prompt budget stays as raw "
            "conversation; the older turns become summaries."
        ),
    ),
    "seed_message_max_chars": SettingDefinition(
        key="seed_message_max_chars",
        type="int",
        default=3000,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Seed per-message char cap",
        help=(
            "Max characters any single message may occupy in a fresh-session "
            "continuity seed (TASK-785). Oversized messages (typically inter-bot "
            "task-report deliveries, 12-16k chars each) are truncated with a "
            "marker pointing at full chat history instead of being seeded "
            "verbatim. Applies to the SEED delivery only — inline chat context "
            "and rolling summaries are untouched. 0 = no cap (pre-785 behavior)."
        ),
    ),
    "compact_context": SettingDefinition(
        key="compact_context",
        type="bool",
        default=True,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Compact summary form",
        help=(
            "Use the shorter/compressed summary representation in the prompt to "
            "save tokens. Absorbs the legacy summarization_compact_context."
        ),
        legacy_keys=("summarization_compact_context",),
    ),
    # --- promoted from agent_backend_config JSON blob (TASK-491) --------------
    # (TASK-615) The standalone seed_summary_on_new_session setting is retired —
    # session_memory_continuity (above) is the canonical seed gate, and it
    # already carries seed_summary_on_new_session as a legacy_key for migration.
    "conversation_gap_hours": SettingDefinition(
        key="conversation_gap_hours",
        type="float",
        default=0.5,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Fresh-conversation gap (hours)",
        help=(
            "Chat bots only: when the previous message is older than this many "
            "hours, the prompt tells the bot how long it has been and to open a "
            "fresh conversation (chat.conversation_gap_note and "
            "chat.conversation_opener). 0 turns it off."
        ),
    ),
    "working_memory_enabled": SettingDefinition(
        key="working_memory_enabled",
        type="bool",
        default=False,
        applies_to=("agent", "chat"),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Working memory",
        help=(
            "Bot scope only (TASK-1281): enables the working_memory_* tools for "
            "this bot. A global value is refused, and true is refused for a "
            "protected bot or one that is neither on the claude-code backend nor a plain chat bot. "
            "See docs/WORKING_MEMORY.md."
        ),
    ),
    # TASK-1309: global only. llm_bawt.skills reads them with
    # resolve_global_runtime_setting, which ignores bot rows.
    "skills_skill_token_cap": SettingDefinition(
        key="skills_skill_token_cap",
        type="int",
        default=12000,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Injected skill token cap (per skill)",
        help=(
            "Global only: the largest SKILL.md body (estimated tokens) that may be "
            "injected into an agent bot's system prompt. A larger skill stays "
            "assigned but is skipped as over_cap."
        ),
    ),
    # TASK-1609: global only; read live by bot_tags.grants. No default: unset
    # means only a signed-in person can grant or revoke a grant tag.
    "ops_grant_manager_capability": SettingDefinition(
        key="ops_grant_manager_capability",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Grant manager capability",
        help=(
            "Global only: a role-tag capability. Bots holding a role with it may "
            "grant or revoke grant tags (such as approve_ops) on other bots, and "
            "bots_profile_patch refuses to add or remove those roles. Unset: only "
            "a signed-in person manages grants."
        ),
    ),
    # TASK-1818: global only; read live by mcp_server.bot_profile_tools. No
    # default: unset means no bot can switch another bot's model.
    "bots_model_switch_capability": SettingDefinition(
        key="bots_model_switch_capability",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Model switch capability",
        help=(
            "Global only: a role-tag capability. Bots holding a role with it may "
            "switch a bot's model (endpoint) with bots_profile_patch, and that tool "
            "refuses to add or remove those roles. Unset: only a signed-in person "
            "switches models, in the UI."
        ),
    ),
    # TASK-1798: global only; read live by ops.resume_sender. No default: unset
    # means a failed quiesce job's held bots are logged as unresumed, nobody told.
    "ops_resume_coordinator_capability": SettingDefinition(
        key="ops_resume_coordinator_capability",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Ops resume coordinator capability",
        help=(
            "Global only: a role-tag capability. When a quiesce ops job runs and "
            "fails, bots holding a role with it are told which bots it held, instead "
            "of those bots being told to resume. Unset: nobody is told; the app logs it."
        ),
    ),
    # TASK-1702: global only. The voice a bot speaks with when it has no own
    # bot_profiles.default_voice. No default: unset means bots without their
    # own voice have none, and voice shows as unavailable (never substituted).
    # Resolved in voice_resolution.resolve_bot_voice.
    "default_voice": SettingDefinition(
        key="default_voice",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: the per-bot voice is the bot_profiles column.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Default voice",
        help=(
            "Global only: the TTS voice id used by any bot that has no voice of "
            "its own. Unset: those bots have no voice."
        ),
        ui_widget="voice",
    ),
    "skills_total_token_cap": SettingDefinition(
        key="skills_total_token_cap",
        type="int",
        default=25000,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Injected skills token cap (per bot)",
        help=(
            "Global only: the most estimated tokens of injected skill bodies one "
            "agent bot carries. Skills are admitted in assignment order; a write "
            "that would push a skill over this cap is refused."
        ),
    ),
    # TASK-2700: which succeeded ops operations count as the event a WAITING
    # RELEASE or RESTART card waits on. fnmatch patterns over operation slugs.
    "task_chain_release_operations": SettingDefinition(
        key="task_chain_release_operations",
        type="string_list",
        default=["*.release-*"],
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Chain check: release operations",
        help=(
            "Global only: operation slug patterns (fnmatch). When an ops job of a "
            "matching operation succeeds, the owner of every card WAITING RELEASE is "
            "woken to check it. Empty: only POST /v1/task-chain/events fires releases."
        ),
    ),
    # TASK-2946: global only; read by remote_mail.identity. Unset: the first
    # label of the public origin's host, else "bawthub".
    "install_name": SettingDefinition(
        key="install_name",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Install name",
        help=(
            "Global only: this install's name in bot addresses on other connected "
            "installs (a bot here is reached as bot@name). Lowercase letters, digits, "
            "'-' and '_'. Unset: derived from the public origin."
        ),
    ),
    "task_chain_restart_operations": SettingDefinition(
        key="task_chain_restart_operations",
        type="string_list",
        default=["*.restart-*", "container.restart", "*.deploy-*-image"],
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Chain check: restart operations",
        help=(
            "Global only: operation slug patterns (fnmatch). When an ops job of a "
            "matching operation succeeds, the owner of every card WAITING RESTART is "
            "woken to check it. Empty: only POST /v1/task-chain/events fires restarts."
        ),
    ),
    "claude_code_disallowed_tools": SettingDefinition(
        key="claude_code_disallowed_tools",
        type="string_list",
        default=[
            "EnterPlanMode",
            "ExitPlanMode",
            "EnterWorktree",
            "ExitWorktree",
        ],
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Claude Code disabled SDK tools",
        help=(
            "Global Claude Code harness policy: tool names withheld from every "
            "Claude Agent SDK turn. Changes are delivered with the next command; "
            "proxy turns additionally disable WebSearch and WebFetch."
        ),
    ),
    "mcp_always_loaded_tools": SettingDefinition(
        key="mcp_always_loaded_tools",
        type="json",
        default={"default": [
            "bots_send_message", "context_recall", "ops_job_status", "ops_run",
            "schedule_wakeup", "tasks_associate_current", "tasks_board",
            "tasks_create", "tasks_get_context", "tasks_update",
            "working_memory_update",
        ]},
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Claude Code preloaded BawtHub tools",
        help=(
            "TASK-2972: BawtHub MCP tools whose schemas Claude Code loads up front "
            "instead of behind ToolSearch. {\"default\": [...], \"<tag>\": [...]}: "
            "a bot gets the union of its tags' lists, else default (max 20). "
            "Each edit resets the prompt cache once for every affected bot, so "
            "change it deliberately."
        ),
    ),
    "inbox_batch": SettingDefinition(
        key="inbox_batch",
        type="bool",
        default=False,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Batch idle inbox",
        help=(
            "TASK-1252: when this agent is idle, plain inter-bot messages queued "
            "behind the next one start a single turn together instead of one "
            "turn each. Waited, reset, scheduled and control messages still run alone."
        ),
    ),
    "agent_context_warning_percent": SettingDefinition(
        key="agent_context_warning_percent",
        type="int",
        default=75,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent context warning (%)",
        help="Resident prompt percentage that marks context health as warning.",
    ),
    "agent_context_critical_percent": SettingDefinition(
        key="agent_context_critical_percent",
        type="int",
        default=90,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent context critical (%)",
        help="Resident prompt percentage that triggers preventive maintenance before autonomous delivery.",
    ),
    "agent_context_critical_policy": SettingDefinition(
        key="agent_context_critical_policy",
        type="str",
        default="reset_retain_history",
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent critical-context action",
        help=(
            "Preventive action for a critical agent context before durable delivery. "
            "Capability-gated per backend; unsupported retained reset falls back to "
            "reset_without_history only when that backend supports it."
        ),
    ),
    "bot_send_wait_seconds": SettingDefinition(
        key="bot_send_wait_seconds",
        type="int",
        default=300,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Synchronous bot reply wait (s)",
        help=(
            "Global maximum wait for bots_send_message(wait_for_reply=true). "
            "Claude MCP calls receive 30 seconds of extra client-side headroom."
        ),
    ),
    "user_stop_queue_hold_seconds": SettingDefinition(
        key="user_stop_queue_hold_seconds",
        type="int",
        default=600,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Queue hold after Stop (s)",
        help=(
            "After a user Stop, the bot's queued deliveries wait this long (or until "
            "Resume / Cancel all) instead of starting the next turn. The user's own "
            "chat still runs. 0 disables the hold."
        ),
    ),
    "turn_terminal_protocol_enabled": SettingDefinition(
        key="turn_terminal_protocol_enabled",
        type="bool",
        default=False,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Durable terminal commit for new turns",
        help=(
            "Opt eligible new turns into fenced terminal recovery. Requires global "
            "terminal_recovery_mode=recover. Existing legacy rows stay legacy; "
            "reset/receipt-rewriting turns remain on their existing lifecycle."
        ),
    ),
    "terminal_recovery_mode": SettingDefinition(
        key="terminal_recovery_mode",
        type="str",
        default="report",
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Durable turn terminal recovery",
        help=(
            "report discovers expired protocol followers without writes; recover observes "
            "and projects bounded durable outcomes; off disables discovery. Unknown values "
            "report only. This does not enable new protocol admissions."
        ),
    ),
    "delivery_cancel_notice_mode": SettingDefinition(
        key="delivery_cancel_notice_mode",
        type="str",
        default="notify",
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Cancelled-delivery notices",
        help=(
            "When a bot's message to another bot is cancelled before it runs, tell the "
            "sending agent bot once. notify sends the notice; report only logs how many "
            "are pending; off does neither. An unknown value acts as report."
        ),
    ),
    "approver_fanout_mode": SettingDefinition(
        key="approver_fanout_mode",
        type="str",
        default="notify",
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Approver notices",
        help=(
            "When another bot's ops approval is pending, tell each bot that may decide "
            "it, and tell them when it is decided. notify sends the notices; report only "
            "logs how many are pending; off does neither. An unknown value acts as report."
        ),
    ),
    "timeout_seconds": SettingDefinition(
        key="timeout_seconds",
        type="int",
        default=None,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent turn timeout (s)",
        help="Agent bots only: max seconds for a single agent turn before timeout.",
        legacy_keys=("timeout_seconds",),
    ),
    # --- identity: keep in the blob/column, but typed so the UI knows it ------
    "session_key": SettingDefinition(
        key="session_key",
        type="str",
        default=None,
        applies_to=("agent",),
        storage=STORAGE_AGENT_BACKEND_CONFIG,
        group=GROUP_AGENTS,
        label="Session key",
        help="Agent bots only: stable session identity. Not a tunable — do not edit casually.",
        legacy_keys=("session_key",),
    ),
    # --- chat-only legacy flag (kept for compat; superseded by continuity) ----
    "include_summaries": SettingDefinition(
        key="include_summaries",
        type="bool",
        default=True,
        applies_to=("chat",),
        storage=STORAGE_REQUEST_FLAG,
        group=GROUP_CONVERSATION,
        label="Include summaries",
        help="Chat bots only: include summary rows when assembling history. "
             "Superseded by session_memory_continuity.",
        legacy_keys=("include_summaries",),
    ),
    # --- background-job models (TASK-522): global-only, data-driven ----------
    # System-wide model selection for the LLM-using background jobs
    # (summarization, profile maintenance). Resolved at GLOBAL scope
    # only — no per-bot override — via resolve_job_model(). Cascade at every call
    # site is JOB-SPECIFIC FIRST, then the shared maintenance_model fallback:
    #     <job>_model -> maintenance_model
    # so each job's own picker actually controls that job, and maintenance_model
    # is the single "default for all jobs" knob. It defaults to unset: a fresh
    # tenant's catalog has no fixed alias, and every caller treats None as its
    # designed fallback (heuristics / "unconfigured") instead of failing on a
    # missing model (TASK-2449). Set it in Settings to enable model-backed jobs.
    # These retire the env/config vars SUMMARIZATION_MODEL / EXTRACTION_MODEL /
    # MAINTENANCE_MODEL / PROFILE_MAINTENANCE_MODEL (option (a): keep the shared
    # maintenance knob).
    "maintenance_model": SettingDefinition(
        key="maintenance_model",
        type="str",
        default="",
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Default job model (all jobs)",
        help="Default model for every background job. Each job (summarization, "
             "profile maintenance) inherits this unless it has its "
             "own model set below. Background jobs need an API-key or local "
             "model; subscription logins can't run them. When unset, the first "
             "bot model that qualifies is filled in automatically; with none, "
             "summaries, titles and recall stay off and System health flags it.",
        legacy_keys=("MAINTENANCE_MODEL",),
        ui_widget="model",
    ),
    # summarization_model RETIRED (TASK-610): absorbed into summarization_job.model
    # (global Tier-1 dict). All consumers rerouted; had 0 DB rows. The generic
    # resolve_job_model() helper stays for the remaining job models.
    "extraction_model": SettingDefinition(
        key="extraction_model",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Summarization model",
        help="Model the history-summarization and profile jobs run. Unset = "
             "inherit the default job model (maintenance_model).",
        legacy_keys=("EXTRACTION_MODEL",),
        ui_widget="model",
    ),
    # TASK-2725: companion memory (third memory type) for chat bots.
    "companion_memory": SettingDefinition(
        key="companion_memory",
        type="bool",
        default=False,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Companion memory",
        help="Talk like a companion and recall significant moments and digests "
             "of past conversations on every turn.",
    ),
    # TASK-893: feed the user's approved guidance into this bot's prompt.
    # Dormant by default; enabling is a separate activation decision.
    "guidance_prompt_feed": SettingDefinition(
        key="guidance_prompt_feed",
        type="bool",
        default=False,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Approved guidance in prompt",
        help="Add the user's approved guidance (standing instructions and active "
             "preferences) to this bot's prompt. Protected bots never receive it.",
    ),
    "profile_maintenance_model": SettingDefinition(
        key="profile_maintenance_model",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Profile maintenance model",
        help="Model the profile-maintenance job runs. Unset = inherit the "
             "default job model (maintenance_model).",
        legacy_keys=("PROFILE_MAINTENANCE_MODEL",),
        ui_widget="model",
    ),
    # TASK-1704 slice B / TASK-1716: user-chosen backup for maintenance calls
    # whose provider hits a spending limit or is unreachable. Unset = no
    # backup (failures alert only).
    "maintenance_model_fallback": SettingDefinition(
        key="maintenance_model_fallback",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Backup job model (spending limit or unreachable)",
        help="Used when a background job's provider reports a spending limit "
             "or can't be reached; jobs return to the primary once it is "
             "available again. Rate limits and other errors never switch. While it is in "
             "use, maintenance data (memories, summaries, profile facts) is sent "
             "to this model's provider. Pick a model on a different provider. "
             "Unset = no backup; the failure only raises an alert.",
        ui_widget="model",
    ),
    "maintenance_reasoning_effort": SettingDefinition(
        key="maintenance_reasoning_effort",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Background job reasoning effort",
        help="Reasoning effort sent with background job calls (summaries, "
             "profiles) on models that accept one, e.g. none, low, "
             "medium, high. Unset = the provider's default. Other models "
             "ignore it.",
    ),
    "maintenance_fallback_cooldown_seconds": SettingDefinition(
        key="maintenance_fallback_cooldown_seconds",
        type="int",
        default=3600,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Backup job model cooldown (seconds)",
        help="How long jobs stay on the backup before one call retries the "
             "primary, when the provider gives no reset time of its own.",
    ),
    # --- subagent/small-fast model (TASK-546): proxy-compatible override -------
    # When the claude-code bridge routes through the Anthropic-compat proxy
    # (non-Anthropic providers like openai_chatgpt/zai/xai), Claude Code's
    # internal background Haiku calls and subagent model resolution send bare
    # Anthropic model IDs that the proxy rejects (400). This setting overrides
    # BOTH ANTHROPIC_SMALL_FAST_MODEL and CLAUDE_CODE_SUBAGENT_MODEL env vars
    # for proxy-routed turns, so background tasks and subagents use a
    # provider-qualified model the proxy accepts. Unset = inherit the bot's
    # main model (default_model) on proxy turns; ignored on Anthropic-direct
    # turns where the built-in Haiku path works natively.
    "subagent_model": SettingDefinition(
        key="subagent_model",
        type="str",
        default=None,
        applies_to=("agent",),
        storage=STORAGE_AGENT_BACKEND_CONFIG,
        group=GROUP_MODELS,
        label="Subagent / background model",
        help=(
            "Agent bots only: model used for Claude Code's internal subagents "
            "and background tasks (title generation, tool-use summaries, etc.) "
            "when running through the proxy. Unset = inherit the bot's main "
            "model. Must be a provider-qualified model the proxy accepts "
            "(e.g. openai_chatgpt/gpt-5.4-mini)."
        ),
        legacy_keys=("subagent_model",),
        ui_widget="model",
    ),
    # --- context window / output budget (TASK-602: retire env fallbacks) -------
    # These are resolved at GLOBAL scope via resolve_global_runtime_setting()
    # (global runtime_settings row -> this declared default), NEVER from a Config
    # BaseSettings env field. Same pattern resolve_job_model() used to retire the
    # SUMMARIZATION_MODEL / EXTRACTION_MODEL env vars.
    "model_context_window_default": SettingDefinition(
        key="model_context_window_default",
        type="int",
        default=128000,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Default model context window",
        help=(
            "Fallback context window (tokens) used ONLY when a model has no "
            "per-model window in the catalog (models.default_context_window / "
            "model_endpoints.context_window_override). The catalog is the source "
            "of truth for per-model windows; this global default just catches "
            "NULLs. Not a per-model or per-bot value — set the window on the "
            "model in the catalog instead."
        ),
    ),
    "agent_compact_threshold": SettingDefinition(
        key="agent_compact_threshold",
        type="int",
        default=200000,
        applies_to=(),  # GLOBAL-ONLY: per-model overrides live in the catalog
                        # (models.compact_threshold), not on bots.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent compact threshold",
        help=(
            "Claude Code auto-compact window (tokens) for agent bots, used when "
            "the model has no compact threshold in the catalog. Sent as "
            "CLAUDE_CODE_AUTO_COMPACT_WINDOW; the CLI floors it at 100k, caps it "
            "at the model's context window, and compacts a little before it "
            "(~33k early on Claude models, for the output reserve and buffer)."
        ),
    ),
    # Constrained str (no registry enum type yet): agent_bridge.prompt_cache
    # .PROMPT_CACHE_TTLS is the allowlist; anything else resolves to unset.
    "prompt_cache_ttl": SettingDefinition(
        key="prompt_cache_ttl",
        type="str",
        default=None,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Prompt cache TTL",
        help=(
            "Claude Code prompt-cache lifetime on the native Anthropic path: "
            "'5m' or '1h'. Sent as CLAUDE_CODE_PROMPT_CACHE_TTL. Bot override "
            "beats the global value; unset (or any other value) leaves the "
            "CLI default. Read every turn, so a change applies on the next turn."
        ),
    ),
    "default_bot": SettingDefinition(
        key="default_bot",
        type="str",
        default="",
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Default bot",
        help=(
            "Bot slug used when a request names no bot (TASK-2404). The "
            "LLM_BAWT_DEFAULT_BOT env value wins when set; first-run setup "
            "records the first bot here when neither is configured."
        ),
    ),
    "max_output_tokens": SettingDefinition(
        key="max_output_tokens",
        type="int",
        default=4096,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Max output tokens",
        help=(
            "Model output CAPABILITY — the max tokens the model may generate per "
            "reply, sent as the API request's output cap. Catalog per-model "
            "max_tokens overrides this global default. NOTE (TASK-609): this is "
            "no longer what the prompt budget subtracts — that is the separate "
            "'request_output_reserve' policy knob. Retires LLM_BAWT_MAX_OUTPUT_TOKENS."
        ),
        legacy_keys=("max_output_tokens",),
    ),
    "request_output_reserve": SettingDefinition(
        key="request_output_reserve",
        type="int",
        default=4096,
        applies_to=(),  # GLOBAL-ONLY (TASK-602 Tier 2): rendered in NO per-bot UI;
                        # bot overrides impossible. Resolved via
                        # resolve_global_runtime_setting(), which ignores bot rows.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Request output reserve",
        help=(
            "Tokens held back from the context window for the model's reply. "
            "prompt_budget = context_window - min(reserve, model max-output capability). "
            "Global-only infrastructure policy (Tier 2 is not bot-aware); distinct "
            "from max_output_tokens, which is the model's per-request output cap. "
            "Default 4096 preserves prior behavior (old max_output_tokens double-duty)."
        ),
    ),
    # TASK-3031: global only; read by /v1/llm/transcript-cleanup.
    "stt_cleanup_enabled": SettingDefinition(
        key="stt_cleanup_enabled",
        type="bool",
        default=True,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Clean up speech before sending",
        help=(
            "A fast model fixes mishearings, cut-off small words and grammar in "
            "each spoken message before it is sent. Off sends the raw transcript."
        ),
    ),
    "stt_cleanup_model": SettingDefinition(
        key="stt_cleanup_model",
        type="str",
        default=None,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Speech cleanup model",
        help=(
            "Catalog model for the speech cleanup pass. Empty uses the "
            "maintenance model. Pick a fast one: the caller waits for it."
        ),
    ),
    "question_answer_wait_seconds": SettingDefinition(
        key="question_answer_wait_seconds",
        type="int",
        default=60,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Question answer live wait (seconds)",
        help="Seconds to hold a Claude Code AskUserQuestion in the current turn. 0 disables the live wait and uses a continuation turn.",
    ),
    "summarization_job": SettingDefinition(
        key="summarization_job",
        type="json",
        default=SUMMARIZATION_JOB_DEFAULTS,
        applies_to=(),  # GLOBAL-ONLY (TASK-602 Tier 1): no per-bot override.
                        # Resolved via resolve_global_runtime_setting(); bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Summarization job parameters",
        help=(
            "Tier-1 offline-summarization job settings as ONE global dict: "
            "session_gap_seconds, min_messages_per_session, protected_recent_turns, "
            "trigger_tokens, and model (None = inherit maintenance_model). "
            "Global-only job scheduling policy — NOT bot-aware and NOT model-catalog "
            "physical limits (those are Tier-2 resolve_context_budget). Absorbs the "
            "legacy summarization_session_gap_seconds / summarization_min_messages / "
            "memory_protected_recent_turns / summarization_trigger_tokens / "
            "summarization_model keys."
        ),
        legacy_keys=(
            "summarization_session_gap_seconds",
            "summarization_min_messages_per_session",
            "summarization_min_messages",
            "memory_protected_recent_turns",
            "summarization_trigger_tokens",
            "summarization_model",
        ),
    ),
    # TASK-2195: global only; read by the playground trash purge.
    "playground_trash_days": SettingDefinition(
        key="playground_trash_days",
        type="int",
        default=30,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Playground trash retention (days)",
        help="A Playground artifact in Trash is deleted forever this many days after it was trashed.",
    ),
}


def definitions_for_bot_type(bot_type: str) -> list[SettingDefinition]:
    """Settings that apply to a given bot_type."""
    return [d for d in SETTING_DEFINITIONS.values() if bot_type in d.applies_to]


def applies_to_bot_type(key: str, bot_type: str) -> bool:
    """Whether a setting applies to a bot_type. Unknown keys default True (be
    permissive — an undeclared setting is not something we should hide)."""
    d = SETTING_DEFINITIONS.get(key)
    return True if d is None else (bot_type in d.applies_to)


def is_global_only_runtime_setting(key: str) -> bool:
    """Whether a runtime setting is read only from the global scope (TASK-2284).

    Declared with ``applies_to=()``: no bot type consumes a bot-scope row, so a
    stale bot row must not be reported (or resolved) as the effective value.
    Unknown keys are not global-only."""
    d = SETTING_DEFINITIONS.get(key)
    return d is not None and d.storage == STORAGE_RUNTIME_SETTING and not d.applies_to


def setting_default(key: str, fallback: object = None) -> object:
    """The registry-declared default for a setting key (TASK-611).

    The single source of truth for a setting's code-default, so consumers stop
    reading retired ``config.*`` env attributes as fallbacks. Returns ``fallback``
    only for an unregistered key.
    """
    d = SETTING_DEFINITIONS.get(key)
    return d.default if d is not None else fallback
