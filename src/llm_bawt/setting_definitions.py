"""Typed setting definitions with bot-type applicability (TASK-491/492).

The counterpart to ``DEFAULT_PROMPT_DEFINITIONS`` (bodies) for scalar/flag
settings. Every tunable declares its type, default, which bot_type(s) it applies
to, and where it is stored. This metadata is the single source of truth the
effective-config inspector and the frontend consume so they can render/mark only
the settings that actually apply to a given bot — killing the class of confusion
where an inert flag (e.g. ``include_summaries`` on an agent bot) is shown as if
it did something.

This registry does NOT itself resolve values: ``runtime_settings`` does, and takes
every default from here, so no caller supplies its own.
"""

from dataclasses import dataclass, field

from .calls.live_voices import DEFAULT_VOICE, VOICE_IDS

# Storage backends a setting can live in.
STORAGE_RUNTIME_SETTING = "runtime_setting"        # runtime_settings table (scoped)
STORAGE_BOT_COLUMN = "bot_profiles_column"          # a first-class bot_profiles column
STORAGE_AGENT_BACKEND_CONFIG = "agent_backend_config"  # legacy JSON blob (being retired)
STORAGE_REQUEST_FLAG = "request_flag"               # per-turn request-only flag

BOT_TYPES_ALL = ("chat", "agent")

#: A bot's own compact size, and the smallest one Claude Code accepts.
AGENT_COMPACT_SIZE = "agent_compact_size"
AGENT_COMPACT_SIZE_MIN = 100_000

#: Which model does a bot's background jobs.
JOB_MODEL_SOURCE = "job_model_source"
JOB_MODEL_SHARED, JOB_MODEL_OWN = "shared", "own"

# The four canonical ``history_scope`` values: the full cross-product of the two
# independent carry-bits decoded by ``memory.history.scope_flags``. Anything that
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


_FITS_TYPE = {
    "bool": lambda v: isinstance(v, bool),
    "int": lambda v: type(v) is int,
    "float": lambda v: type(v) in (int, float),
    "str": lambda v: isinstance(v, str),
    "string_list": lambda v: isinstance(v, list) and all(isinstance(x, str) for x in v),
    "json": lambda v: isinstance(v, (dict, list)),
}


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
    # SETTING_GROUPS. Blank keeps the setting off that page.
    group: str = ""
    # The only values a setting takes. Empty takes any of its type.
    choices: tuple[str, ...] = ()

    def accepts(self, value: object) -> bool:
        """Whether ``value`` may be stored. A bad one would fail every turn that reads it."""
        return _FITS_TYPE[self.type](value) and (not self.choices or value in self.choices)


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
            "Whether earlier conversation is carried into the prompt at all. Follows History scope."
        ),
        legacy_keys=("include_summaries", "seed_summary_on_new_session"),
    ),
    # --- history scope: the two independent carry-bits (TASK-493/518) ---------
    # NOTE: modelled as a constrained str until the registry grows a real "enum"
    # type. It encodes TWO INDEPENDENT bits, substring-tested: include_history =
    # "inline" in scope, include_summaries = "summaries" in scope. The four
    # canonical values are the full cross-product; there is no coupling between
    # the two axes (see memory.history.scope_flags).
    "history_scope": SettingDefinition(
        key="history_scope",
        type="str",
        default="inline+summaries",
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="History scope",
        help=(
            "What earlier conversation goes into the prompt: recent messages, summaries, both, or nothing."
        ),
        legacy_keys=("include_summaries",),
        choices=HISTORY_SCOPES,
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
            "How much recent conversation, in tokens, goes into the prompt word for word."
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
            "Leave out recent messages older than this many hours. 0 means no age limit."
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
            "How many conversation summaries go into the prompt. 0 means none."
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
            "When the conversation fills this share of the prompt, the oldest turns are summarized. 0 turns it off."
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
            "How much of the prompt stays as word-for-word conversation after a summary is made."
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
            "Longest a single earlier message can be when a new session starts; longer ones keep "
            "their start and end and lose the middle. 0 means no limit."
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
            "Use a shorter form of conversation summaries to save space in the prompt."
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
        applies_to=("agent", "chat"),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Fresh-conversation gap (hours)",
        help=(
            "After this many hours of quiet, the next message starts a new session. 0 turns it off. "
            "Agent bots only do this when the gap is set on the bot itself."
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
            "Give this bot a short to-do list it keeps between turns."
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
            "Largest skill, in tokens, that can be added to an agent's prompt; bigger ones are skipped."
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
            "Bots with this capability can grant or remove approval roles on other bots. Empty means only a person can."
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
            "Bots with this capability are told which bots to wake when a paused operation fails."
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
            "Voice used by any bot that doesn't have its own."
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
            "Most skill text, in tokens, one agent can carry in its prompt."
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
            "Operations that count as a release, waking cards that are waiting on one."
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
            "This install's name when its bots are reached from another install (bot@name)."
        ),
    ),
    "task_chain_restart_operations": SettingDefinition(
        key="task_chain_restart_operations",
        type="string_list",
        default=["*.restart-*", "*.recreate-*", "container.restart", "*.deploy-*-image"],
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_SYSTEM,
        label="Chain check: restart operations",
        help=(
            "Operations that count as a restart, waking cards that are waiting on one. "
            "A sequence counts by the operations it ran."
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
            "WebSearch",
        ],
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Claude Code disabled SDK tools",
        help=(
            "Built-in Claude Code tools that no agent may use."
        ),
    ),
    "claude_code_local_model_disallowed_tools": SettingDefinition(
        key="claude_code_local_model_disallowed_tools",
        type="string_list",
        default=[
            "Agent",
            "AskUserQuestion",
            "ListAgents",
            "ReportFindings",
            "ScheduleWakeup",
            "SendMessage",
            "Workflow",
        ],
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Claude Code tools left out for local models",
        help=(
            "Built-in Claude Code tools that bots on a local model (Ollama or llama.cpp) also go without, so their first reply starts sooner."
        ),
    ),
    "mcp_always_loaded_tools": SettingDefinition(
        key="mcp_always_loaded_tools",
        type="json",
        default={"default": [
            "bots_send_message", "call_action", "call_settings", "call_switch", "context_recall", "ops_job_status", "ops_run",
            "schedule_wakeup", "tasks_associate_current", "tasks_board",
            "tasks_create", "tasks_get_context", "tasks_update",
            "web_browse", "working_memory_update",
        ], "chat": [
            "avatar_animation", "call_action", "call_settings", "call_switch", "companion_memory_search", "companion_remember", "context_recall",
            "web_browse", "working_memory_create", "working_memory_list", "working_memory_update",
        ], "local_model": ["web_search"]},
        applies_to=(),  # GLOBAL-ONLY: a bot's own picks are own_ready_tools.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Tools always ready: shared lists",
        help=(
            "Tools bots have in every message instead of looking them up: \"chat\" for all chat bots, \"default\" for all Claude Code bots, and one list per tag that adds to them. Claude Code bots on a local model get only \"local_model\" and their own picks. Easier to edit on a bot's or tag's page."
        ),
    ),
    "own_ready_tools": SettingDefinition(
        key="own_ready_tools",
        type="json",
        default={"add": [], "off": []},
        applies_to=("agent", "chat"),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Tools always ready: this bot's changes",
        help=(
            "Tools added for this bot on top of the shared lists, and shared ones switched off for it. Easier to edit on the bot's page."
        ),
    ),
    "inbox_batch": SettingDefinition(
        key="inbox_batch",
        type="bool",
        default=True,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Batch idle inbox",
        help=(
            "When the agent is idle, handle several waiting messages from other bots in one turn."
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
        help="How full an agent's context can get before it shows a warning.",
    ),
    "agent_context_critical_percent": SettingDefinition(
        key="agent_context_critical_percent",
        type="int",
        default=90,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent context critical (%)",
        help="How full an agent's context can get before it is cleaned up before new work.",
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
            "What to do when an agent's context is critically full before new work arrives."
        ),
    ),
    # TASK-3279: a turn that ends close to the compact threshold starts the
    # next turn on a fresh session (the same path as a typed /new <message>).
    "agent_auto_new": SettingDefinition(
        key="agent_auto_new",
        type="bool",
        default=True,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Start fresh before compacting",
        help=(
            "When a turn ends close to the bot's compact size, the next message starts a new session with the usual recap instead."
        ),
    ),
    "agent_auto_new_percent": SettingDefinition(
        key="agent_auto_new_percent",
        type="int",
        default=80,
        applies_to=(),  # GLOBAL-ONLY; the per-bot switch is agent_auto_new.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Start fresh at (% of compact size)",
        help=(
            "How close to the bot's compact size a turn must end before the next message starts a new session. 0 turns it off."
        ),
    ),
    # TASK-3918: the expiry comes from the session's own cache record, so
    # prompt_cache_ttl is the only place a cache lifetime is set.
    "agent_auto_new_cache_expired": SettingDefinition(
        key="agent_auto_new_cache_expired",
        type="bool",
        default=False,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Start fresh when the prompt cache expires",
        help=(
            "When a Claude bot's prompt cache has expired, your next message starts a new session. The usual recap carries over, but finer detail from the old session doesn't. Messages from other bots, schedules and finished jobs keep the session."
        ),
    ),
    "agent_auto_new_cache_min_tokens": SettingDefinition(
        key="agent_auto_new_cache_min_tokens",
        type="int",
        default=100_000,
        applies_to=(),  # GLOBAL-ONLY; the per-bot switch is agent_auto_new_cache_expired.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Expired cache: only sessions over (tokens)",
        help=(
            "When the prompt cache expires, only sessions larger than this start fresh. Smaller ones carry on as they are. 0 means any size."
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
            "Longest a bot waits for another bot's reply when it asks to wait."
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
            "After you press Stop, how long the bot holds its queued messages before going on. 0 means no hold."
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
            "Whether a bot is told when a message it sent to another bot was cancelled."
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
            "Whether bots that can approve an operation are told when one is waiting and when it is decided."
        ),
    ),
    "timeout_seconds": SettingDefinition(
        key="timeout_seconds",
        type="int",
        default=600,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent turn timeout (s)",
        help=(
            "Longest an agent turn may go without any activity before it is stopped. "
            "Every event restarts it, so a busy turn can run much longer."
        ),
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
        help="Identifies the agent's session. Leave it alone unless you know why.",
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
        help="Older setting for including summaries; History scope replaces it.",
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
        help="Model used for background jobs such as summaries and titles. Needs an API key or local model.",
        legacy_keys=("MAINTENANCE_MODEL",),
        ui_widget="model",
    ),
    # TASK-4776: read per bot by service.jobs.job_model; a global row does nothing.
    JOB_MODEL_SOURCE: SettingDefinition(
        key=JOB_MODEL_SOURCE,
        type="str",
        default=JOB_MODEL_SHARED,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="Background jobs use",
        help="Which model does this bot's background jobs, such as summaries, titles and dictation cleanup: "
             "the shared job model or the bot's own.",
        choices=(JOB_MODEL_SHARED, JOB_MODEL_OWN),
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
        help="Model that writes conversation summaries. Empty uses the background job model.",
        legacy_keys=("EXTRACTION_MODEL",),
        ui_widget="model",
    ),
    # TASK-4089: what a chat bot remembers about each person.
    "companion_memory": SettingDefinition(
        key="companion_memory",
        type="bool",
        default=True,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Memory",
        help="Remember what matters about you. The bot goes over the day around 3 AM your time, if you "
             "talked. Bots on a subscription sign-in only remember what you ask them to.",
    ),
    "companion_style": SettingDefinition(
        key="companion_style",
        type="bool",
        default=False,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Companion style",
        help="Talk like someone who knows you: short, warm replies, and a check-in after something big.",
    ),
    # TASK-4061, TASK-4106: at most one dream a night.
    "dreams": SettingDefinition(
        key="dreams",
        type="bool",
        default=True,
        applies_to=("chat",),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_CONVERSATION,
        label="Dreams",
        help="Dream at night, after 2 AM your time, if you talked that day. The bot may bring it up. "
             "Bots on a subscription sign-in don't dream.",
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
        help="Add your approved standing instructions and preferences to this bot's prompt.",
    ),
    "profile_maintenance_model": SettingDefinition(
        key="profile_maintenance_model",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Profile summary model",
        help="Model that writes a profile's summary when you choose Rebuild profile. "
             "Empty uses the background job model.",
        legacy_keys=("PROFILE_MAINTENANCE_MODEL",),
        ui_widget="model",
    ),
    # TASK-4679: both are set on the Search settings page, so neither has a Tuning group.
    "web_search": SettingDefinition(
        key="web_search",
        type="json",
        default={"default_depth": "deep", "x_mode": "asked", "off": []},
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        label="Web search",
        help="How bots search the web: the usual depth, when X is asked, and which sources are switched off.",
    ),
    "web_search_model": SettingDefinition(
        key="web_search_model",
        type="str",
        default=None,
        applies_to=(),  # GLOBAL-ONLY
        storage=STORAGE_RUNTIME_SETTING,
        label="Web search sorting model",
        help="Model that reads search results and keeps the useful parts. Empty uses the background job model.",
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
        help="Model background jobs switch to when the main one is out of credit or unreachable. Best on another provider.",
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
        help="How hard background jobs think, on models that support it (for example low or high). "
             "Empty uses the least an OpenRouter model allows, and the provider's default elsewhere.",
    ),
    "maintenance_fallback_cooldown_seconds": SettingDefinition(
        key="maintenance_fallback_cooldown_seconds",
        type="int",
        default=3600,
        applies_to=(),  # GLOBAL-ONLY: read from the global scope; bot rows ignored.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_MODELS,
        label="Backup job model cooldown (seconds)",
        help="How long background jobs stay on the backup model before trying the main one again.",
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
            "Model an agent uses for its helpers and small background tasks. Empty uses its main model."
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
            "Context window used for a model that has none set in the model list."
        ),
    ),
    "agent_compact_threshold": SettingDefinition(
        key="agent_compact_threshold",
        type="int",
        default=200000,
        applies_to=(),  # GLOBAL-ONLY: a model's own value is in the catalog
                        # (models.compact_threshold), a bot's is agent_compact_size.
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_AGENTS,
        label="Agent compact size",
        help=(
            "How large an agent's context, in tokens, gets before it is compacted, when neither the bot nor its model sets a size."
        ),
    ),
    # Read by resolve_compact_threshold, bot scope only: unset follows the model,
    # which this registry's bot-then-global order can't express. No group, so the
    # Tuning page doesn't offer it as a global setting.
    AGENT_COMPACT_SIZE: SettingDefinition(
        key=AGENT_COMPACT_SIZE,
        type="int",
        default=None,
        applies_to=("agent",),
        storage=STORAGE_RUNTIME_SETTING,
        label="Compact size",
        help="How large this bot's context, in tokens, gets before it is compacted. Leave blank to use the model's setting. 0 means no BawtHub limit.",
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
            "How long Claude Code keeps the prompt cached: 5m or 1h."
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
            "Bot that answers when a request doesn't name one."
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
            "Longest reply, in tokens, a model may write, when the model list sets no limit. "
            "Models with a large context window get more, so thinking doesn't use it all up."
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
            "Tokens kept free in the context window for the model's reply."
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
            "Fix mishearings and grammar in each spoken message before it is sent."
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
            "Fast model that cleans up spoken messages. Empty uses the background job model."
        ),
    ),
    # TASK-3291: global only; read by /v1/llm/transcript-cleanup.
    "stt_cleanup_use_backup": SettingDefinition(
        key="stt_cleanup_use_backup",
        type="bool",
        default=False,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Clean up speech on the backup model",
        help=(
            "While the background model is down, clean up speech with its backup. Off sends "
            "your words as heard right away, since most backups are too slow for cleanup."
        ),
    ),
    # TASK-3252: global only; read by /v1/llm/speech-vocabulary.
    "stt_final_pass_enabled": SettingDefinition(
        key="stt_final_pass_enabled",
        type="bool",
        default=True,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Re-read speech with known names",
        help=(
            "When you stop talking, a second recognizer re-reads what you said using "
            "bot, model and your own names. Needs the GPU speech service; without it "
            "nothing changes."
        ),
    ),
    "stt_vocabulary": SettingDefinition(
        key="stt_vocabulary",
        type="str",
        default=None,
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Words speech recognition should know",
        help=(
            "Names and terms you say that get misheard, separated by commas "
            "(device names, apps, places). Bot and model names are added automatically."
        ),
    ),
    # TASK-4250: global only; a ceiling, applied by clients/agent_backend_client.
    "call_max_effort": SettingDefinition(
        key="call_max_effort",
        type="str",
        default="medium",
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Most thinking effort in a call",
        help=(
            "Agent bots answer what you say in a call with at most this much thinking, so "
            "they start talking sooner: low, medium, high, xhigh or max. A bot set lower "
            "stays lower. off always uses the bot's own effort."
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
        help="How long an agent's question waits for your answer within the same turn. 0 means it continues in a new turn.",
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
            "When and how background summaries of conversations are made."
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
        help="Days a Playground item stays in Trash before it is deleted for good.",
    ),
    # --- not on the Tuning page: no group -------------------------------------
    "temperature": SettingDefinition(
        key="temperature",
        type="float",
        default=0.8,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="Temperature",
        help="How varied replies are. 0 always picks the likeliest word.",
    ),
    "top_p": SettingDefinition(
        key="top_p",
        type="float",
        default=0.95,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="Top P",
        help="How much of the likeliest wording a reply may draw on. Lower is less random.",
    ),
    "history_reload_ttl_seconds": SettingDefinition(
        key="history_reload_ttl_seconds",
        type="float",
        default=2.0,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="History reload interval (seconds)",
        help="How long a bot's loaded history is reused before it is read again. 0 reads it for every message.",
    ),
    "bawthub_mcp_tool_allowlist": SettingDefinition(
        key="bawthub_mcp_tool_allowlist",
        type="string_list",
        default=None,  # unset offers every tool; an empty list offers none
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="BawtHub tools offered",
        help="The only BawtHub tools a chat bot is offered. Unset offers all of them; an empty list offers none.",
    ),
    # TASK-4751: read when a call starts, by the voice backend.
    "narrates_calls": SettingDefinition(
        key="narrates_calls",
        type="bool",
        default=False,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="Narrator on calls",
        help="On this bot's calls it writes its full reply and says a short version aloud while it works. OpenAI Narrator, when set, goes first.",
    ),
    # TASK-4751: read at each spoken message, by service/calls/narration.
    "narrator_model": SettingDefinition(
        key="narrator_model",
        type="str",
        default=None,  # unset: calls/narration.inherited_model picks
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        group=GROUP_VOICE,
        label="Narrator model",
        help="Fast model that writes the short version Narrator says aloud on calls. It is sent what the bot writes. Unset, Claude Haiku is used if an API key for it is connected. A private bot uses only a model chosen for that bot.",
        ui_widget="model",
    ),
    # TASK-4864: read at each spoken message, by calls/pronouns.
    "pronoun": SettingDefinition(
        key="pronoun",
        type="str",
        default=None,  # unset: by the bot's voice
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="He, she or they",
        help="What a narrator calls this bot on calls after its name. Unset, it goes by the bot's voice, or by name when the voice doesn't say.",
        choices=("she", "he", "they"),
    ),
    # TASK-4246: read when a call starts, by calls/live_voice and the voice backend.
    "live_voice_model": SettingDefinition(
        key="live_voice_model",
        type="str",
        default=None,  # unset: the bot answers its own calls
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="OpenAI Narrator model for calls",
        help="The live speech model that is OpenAI Narrator on this bot's calls: it tells the user the short version of the bot's replies. Unset, the bot answers itself.",
    ),
    "live_voice_name": SettingDefinition(
        key="live_voice_name",
        type="str",
        default=DEFAULT_VOICE,
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="OpenAI Narrator's voice",
        help="The voice OpenAI Narrator speaks with on this bot's calls. Kept while OpenAI Narrator is off.",
        choices=VOICE_IDS,
    ),
    "live_voice_answers": SettingDefinition(
        key="live_voice_answers",
        type="str",
        default="wait",
        applies_to=BOT_TYPES_ALL,
        storage=STORAGE_RUNTIME_SETTING,
        label="When OpenAI Narrator answers",
        help=(
            "wait: OpenAI Narrator leaves every question to the bot. answer: it answers what the conversation "
            "already says and leaves the rest to the bot."
        ),
        choices=("wait", "answer"),
    ),
    # Which role capability allows an action; see bot_tags.capabilities.
    "bots_house_assign_capability": SettingDefinition(
        key="bots_house_assign_capability",
        type="str",
        default="coordinate",
        applies_to=(),
        storage=STORAGE_RUNTIME_SETTING,
        label="House assignment capability",
        help="Bots with this role capability may assign or pin another bot's house.",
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
