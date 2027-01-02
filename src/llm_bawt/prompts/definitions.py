"""Built-in prompt-registry definitions: every default key, title and variables.

This module owns the catalog of built-in keys; ``registry`` owns the
store and resolver. A definition holds no text: the shipped body of every key is
``prompt_defaults/synced/<key>.txt`` and nothing else (TASK-3975). Callers read
live text through ``prompt_text`` or ``get_prompt_resolver()``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .definitions_notes import NOTE_PROMPTS
from .synced_defaults import load_manifest, shipped_body, shipped_keys, synced_body

COMPACT_SUMMARY_KEY = "agents.compaction_summary"

# TASK-2725: small companion modules, each added only when its condition holds
# this turn.
COMPANION_MODULE_TITLES = {
    "companion.user_upset": "Companion: User Upset",
    "companion.resumed": "Companion: Resumed",
    "companion.follow_up": "Companion: Follow Up",
}


@dataclass(frozen=True)
class PromptDefinition:
    """One built-in prompt definition."""

    key: str
    title: str
    category: str
    required_vars: tuple[str, ...] = ()
    format: str = "plain_text"
    metadata: dict[str, Any] = field(default_factory=dict)
    # Set on a retired prompt: the key that replaced it. Nothing renders a
    # deprecated key; its row and version history stay readable, and the
    # registry API refuses edits and resets so nobody tunes a dead prompt.
    replaced_by: str | None = None
    # This shipped fallback must be withdrawable without leaving a DB copy.
    code_only: bool = False

    @property
    def deprecated(self) -> bool:
        return self.replaced_by is not None

    def default_body(self) -> str:
        """The shipped text: ``prompt_defaults/synced/<key>.txt``, its only copy."""
        return shipped_body(self.key)


DEFAULT_PROMPT_DEFINITIONS: dict[str, PromptDefinition] = {
    "history.summarization.single": PromptDefinition(
        key="history.summarization.single",
        title="History Summarization",
        category="summarization",
        required_vars=("messages",),
    ),
    "history.summarization.batch": PromptDefinition(
        key="history.summarization.batch",
        title="History Summarization Batch",
        category="summarization",
        required_vars=("sessions_blob",),
    ),
    # System instructions for the background jobs (TASK-1721).
    "history.summarization.system": PromptDefinition(
        key="history.summarization.system",
        title="History Summarization System",
        category="summarization",
    ),
    "history.summarization.batch.system": PromptDefinition(
        key="history.summarization.batch.system",
        title="History Summarization Batch System",
        category="summarization",
    ),
    "profile.consolidation": PromptDefinition(
        key="profile.consolidation",
        title="Profile Consolidation",
        category="profile",
        required_vars=("attributes",),
        format="json_instruction",
    ),
    "chat.tts_output_instructions": PromptDefinition(
        key="chat.tts_output_instructions",
        title="TTS Output Instructions",
        category="chat",
        required_vars=(),
    ),
    "chat.conversation_gap_note": PromptDefinition(
        key="chat.conversation_gap_note",
        title="Conversation Gap Note",
        category="chat",
        required_vars=("gap",),
        metadata={
            "notes": (
                "Chat bots only. Added to the system prompt when the previous "
                "message is older than the conversation_gap_hours setting. {gap} "
                "is the real time apart, e.g. '45 minutes'. {working_memory} is "
                "the bot's working-memory list, empty when working memory is off. "
                "Empty body disables it."
            ),
        },
    ),
    "chat.working_memory_guidance": PromptDefinition(
        key="chat.working_memory_guidance",
        title="Working Memory Guidance (chat)",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Chat bots with working_memory_enabled only: how to maintain the "
                "list. The list itself rides the conversation gap note."
            ),
        },
    ),
    "chat.persona_change_marker": PromptDefinition(
        key="chat.persona_change_marker",
        title="Persona Change Marker",
        category="chat",
        required_vars=("persona", "persona_prompt"),
        metadata={
            "notes": (
                "Added once to the open conversation when a bot's persona is "
                "switched on or changed, so it sits after the history it overrides. "
                "{persona} is the persona's title, {persona_prompt} its text."
            ),
        },
    ),
    "chat.persona_off_marker": PromptDefinition(
        key="chat.persona_off_marker",
        title="Persona Off Marker",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Added once to the open conversation when a bot's persona is "
                "turned off."
            ),
        },
    ),
    "chat.conversation_opener": PromptDefinition(
        key="chat.conversation_opener",
        title="Conversation Opener",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Chat bots only. Follows the conversation gap note to shape how "
                "the bot opens a fresh conversation (icebreakers, follow-ups). "
                "Supports per-bot overrides."
            ),
        },
    ),
    "chat.system_prompt_refine_instruction": PromptDefinition(
        key="chat.system_prompt_refine_instruction",
        title="Refine System Prompt Instruction",
        category="chat",
        required_vars=(),
    ),
    "chat.scoped_commit": PromptDefinition(
        key="chat.scoped_commit",
        title="Scoped Commit Request",
        category="chat",
        required_vars=("scope",),
        metadata={
            "notes": (
                "Sent when the Commit action is used on a completed changed-files "
                "summary. BawtHub supplies {scope} from that turn's repository and "
                "file summary; llm-bawt validates and renders the final request."
            ),
        },
    ),
    "agents.task_copy_policy": PromptDefinition(
        key="agents.task_copy_policy",
        title="Task Copy — Review and Closure Policy",
        category="agents",
        required_vars=("task_id",),
        metadata={
            "notes": (
                "Appended to the 'Updating this task' section when a task is copied "
                "for an agent in BawtHub. {task_id} is the task's short ID."
            ),
        },
    ),
    "chat.global_recall_guidance": PromptDefinition(
        key="chat.global_recall_guidance",
        title="Global Recall / Cross-Bot Memory Guidance",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Injected into the system prompt of every memory-enabled bot "
                "(gate: requires_memory; a chat bot also needs the "
                "context_recall tool this turn). Override "
                "it per bot to change recall/cross-bot guidance. "
                "TASK-490: migrated out of a hardcoded Python constant."
            ),
        },
    ),
    "companion.base": PromptDefinition(
        key="companion.base",
        title="Companion Behaviour",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Added to chat bots whose Companion style setting is on. "
                "Override per bot to tune how a companion talks."
            ),
        },
    ),
    "chat.dream_guidance": PromptDefinition(
        key="chat.dream_guidance",
        title="Dreams: In The Conversation",
        category="dreams",
        metadata={"notes": "Added to a chat bot's prompt once it has had a dream with this user."},
    ),
    "chat.dream_tool": PromptDefinition(
        key="chat.dream_tool",
        title="Dreams: The Tool",
        category="dreams",
        metadata={"notes": "Added to a chat bot's prompt when it has the dreams tool, whether or not it has dreamed yet."},
    ),
    "chat.selfie_guidance": PromptDefinition(
        key="chat.selfie_guidance",
        title="Selfies",
        category="chat",
        metadata={"notes": "Added to a chat bot's prompt when it has a portrait and can make images."},
    ),
    "chat.no_portrait_guidance": PromptDefinition(
        key="chat.no_portrait_guidance",
        title="Selfies: No Portrait Yet",
        category="chat",
        metadata={"notes": "Added to a chat bot's prompt when it has no portrait. {bot_slug} fills the profile link."},
    ),
    "chat.no_image_provider_guidance": PromptDefinition(
        key="chat.no_image_provider_guidance",
        title="Selfies: No Image Provider Yet",
        category="chat",
        metadata={"notes": "Added to a chat bot's prompt when no image provider is connected."},
    ),
    "dreams.write": PromptDefinition(
        key="dreams.write", title="Dreams: Write The Dream", category="dreams",
        required_vars=("shape", "ending", "lately"),
        metadata={"notes": "Sent after the bot's personality and its recent conversation. Says how dreams go, "
                           "never what to dream about."},
    ),
    "dreams.lately": PromptDefinition(
        key="dreams.lately", title="Dreams: The Last Few", category="dreams",
        required_vars=("dreams",),
        metadata={"notes": "Fills {lately} once the bot has dreamed, so the next one is different."},
    ),
    "dreams.gist": PromptDefinition(
        key="dreams.gist", title="Dreams: One-Line Version", category="dreams",
        required_vars=("dream",),
        metadata={"notes": "Used in place of the whole dream when older dreams no longer fit in the prompt."},
    ),
    "dreams.ending_frightening": PromptDefinition(
        key="dreams.ending_frightening", title="Dreams: Frightening Ending", category="dreams",
        required_vars=("fear",),
        metadata={"notes": "Used for about one dream in four."},
    ),
    **{
        f"dreams.{key}": PromptDefinition(
            key=f"dreams.{key}", title=f"Dreams: {title}", category="dreams",
            metadata={"notes": "One per line. Each dream draws one at random."},
        )
        for key, title in (("shapes", "Shapes"), ("endings", "Calm Endings"), ("fears", "Fears"))
    },
    "companion.memory_tools": PromptDefinition(
        key="companion.memory_tools",
        title="Memory: Tools",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Follows companion.memory_guidance, only on turns where the bot has "
                "the memory tools."
            ),
        },
    ),
    "companion.memory_guidance": PromptDefinition(
        key="companion.memory_guidance",
        title="Memory: How It Works",
        category="chat",
        metadata={"notes": "Added to chat bots whose Memory setting is on."},
    ),
    "companion.nightly_update": PromptDefinition(
        key="companion.nightly_update",
        title="Memory: Nightly Update",
        category="memory",
        required_vars=("user", "today", "known", "conversation"),
        metadata={"notes": "Asks a chat bot, on its own model, to go over a day and update what it "
                           "remembers. Code reads the JSON reply, so keep its shape."},
    ),
    "chat.response_style.tldr": PromptDefinition(
        key="chat.response_style.tldr",
        title="Response Style — TL;DR",
        category="chat",
        required_vars=(),
        metadata={"notes": "Stamped on the user message when 'tldr' keyword fires. TASK-490."},
    ),
    "chat.response_style.eli5": PromptDefinition(
        key="chat.response_style.eli5",
        title="Response Style — ELI5",
        category="chat",
        required_vars=(),
        metadata={"notes": "Stamped on the user message when 'eli5' keyword fires. TASK-490."},
    ),
    "chat.response_style.deep_dive": PromptDefinition(
        key="chat.response_style.deep_dive",
        title="Response Style — Deep Dive",
        category="chat",
        required_vars=(),
        metadata={"notes": "Stamped on the user message when 'deep dive' keyword fires. TASK-490."},
    ),
    "chat.agent_voice_prefix": PromptDefinition(
        key="chat.agent_voice_prefix",
        title="Agent Voice-Mode User Message Prefix",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Prepended to user messages sent to agent backends "
                "(Claude Code, Codex) ONLY when tts_mode=true. "
                "Text-mode turns are passed through untouched. Exists because "
                "agent SDKs lock the system prompt at session start and ignore "
                "it on resume — so the existing chat.tts_output_instructions "
                "that ride along in the system prompt never reach the agent "
                "if the session started in text mode. This per-turn prefix is "
                "the reliable signal. Leave body empty to disable."
            ),
        },
    ),
    "chat.assistant_mode_prefix": PromptDefinition(
        key="chat.assistant_mode_prefix",
        title="Phone Assistant Per-Turn Prefix",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Stamped on the outbound user message (never stored) for turns "
                "sent from the phone's side-key assistant (assistant_mode=true), "
                "for chatbots and agents. Replaces chat.agent_voice_prefix on "
                "those turns. The assistant reopens the mic only when the spoken "
                "reply ends with a question mark. TASK-2984."
            ),
        },
    ),
    "chat.call_pickup": PromptDefinition(
        key="chat.call_pickup",
        title="Call Moved Here: Spoken Pickup",
        category="chat",
        metadata={"notes": (
            "Said by the call itself the moment it is moved to the bot, so word it about the "
            "bot, never as the bot. It isn't kept in the chat; the bot is told of it in "
            "chat.call_handover. {bot} is the bot's name and may be left out. TASK-4754."
        )},
    ),
    "chat.call_pickup_busy": PromptDefinition(
        key="chat.call_pickup_busy",
        title="Call Moved Here: Spoken Pickup, Bot Busy",
        category="chat",
        metadata={"notes": (
            "Spoken instead of chat.call_pickup when the bot is in the middle of a turn. "
            "{bot} is the bot's name and may be left out. TASK-4754."
        )},
    ),
    "chat.call_handover": PromptDefinition(
        key="chat.call_handover",
        title="Call Moved Here: Note From the Last Bot",
        category="chat",
        required_vars=("from_bot", "pickup", "note"),
        metadata={"notes": (
            "Added to the outbound copy (never stored) of the caller's first words to a "
            "bot the user asked for during a call. Never used when either bot is private. "
            "{pickup} is what the call said when the bot came on. TASK-4241."
        )},
    ),
    "chat.agent_user_prefix": PromptDefinition(
        key="chat.agent_user_prefix",
        title="Agent Per-Turn User Message Prefix",
        category="chat",
        required_vars=(),
        metadata={
            "notes": (
                "Prepended to EVERY user message sent to agent backends "
                "(Claude Code, Codex) when the request flag "
                "inject_user_prefix=true. Independent of tts_mode and of "
                "chat.agent_voice_prefix — if both are active, they stack. "
                "Exists for the same reason agent_voice_prefix does (agent "
                "SDKs lock the system prompt at session start and ignore "
                "later edits) but isn't gated on voice mode, so it's the "
                "right place for any always-on per-turn directive (voice "
                "guidance, identity reminder, output-format constraints "
                "that must survive session resume). The toggle lives in "
                "the chat composer's unified popup. Leave body empty to "
                "disable even when the flag is on."
            ),
        },
    ),
    COMPACT_SUMMARY_KEY: PromptDefinition(
        key=COMPACT_SUMMARY_KEY,
        title="Agent Compaction Summary Guidance",
        category="agent_execution",
        required_vars=(),
        metadata={"notes": (
            "Default guidance for bare /compact and automatic Claude CLI compaction. "
            "Explicit user instructions always bypass it. Changes take effect on the "
            "next compaction without resetting the session; this is a soft target, "
            "not a hard output cap. The bridge fetches this global prompt at each use."
        )},
    ),
    "agents.mcp_tool_context_template": PromptDefinition(
        key="agents.mcp_tool_context_template",
        title="Agent MCP Tool Context Block",
        category="agent_execution",
        required_vars=("bot_slug", "user_id"),
        metadata={
            "notes": (
                "Appended to the system prompt by the claude-code BRIDGE process "
                "(gated on MCP servers being configured). Tells the agent its "
                "bot_id for bawthub MCP calls. Requires {bot_slug}. The bridge "
                "cannot import llm_bawt, so it fetches this via GET /v1/prompts/"
                "{key} with a byte-identical local fallback. TASK-490."
            ),
        },
    ),
    "agents.runtime_context_template": PromptDefinition(
        key="agents.runtime_context_template",
        title="Agent Runtime-Context Model Block",
        category="agent_execution",
        required_vars=("model",),
        metadata={
            "notes": (
                "Injected app-side by the claude-code agent backend (prepended "
                "to the system prompt) so the agent has a ground-truth model id. "
                "Requires {model}. TASK-490: migrated out of a hardcoded literal."
            ),
        },
    ),
    "agents.installation_context_template": PromptDefinition(
        key="agents.installation_context_template",
        title="Agent Installation Block",
        category="agent_execution",
        required_vars=("origin",),
        metadata={
            "notes": (
                "Appended app-side to every composed agent prompt when the "
                "deployment's public UI origin is a valid http(s) origin. "
                "Requires {origin}. TASK-2523."
            ),
        },
    ),
    "agents.own_host_hint": PromptDefinition(
        key="agents.own_host_hint",
        title="Agent Own-Host Hint",
        category="agent_execution",
        required_vars=("alias",),
        metadata={
            "notes": (
                "Appended to composed agent prompts when the installer's own host "
                "(host.docker.internal) is verified in Host access. Requires {alias}, "
                "the managed SSH alias. TASK-2895."
            ),
        },
    ),
    "agents.inspection_hint": PromptDefinition(
        key="agents.inspection_hint",
        title="Agent Bot-Inspection Hint",
        category="agent_execution",
        required_vars=(),
        metadata={
            "notes": (
                "Added under the installation block only when owner-authorized "
                "bot inspection is configured (the inspect_bawthub_tasks tool "
                "is registered). TASK-2523."
            ),
        },
    ),
    "agents.install_notes": PromptDefinition(
        key="agents.install_notes",
        title="Agent Install Notes",
        category="install",
        required_vars=(),
        metadata={
            "notes": (
                "Install-specific agent rules (people, hosts, protected systems), "
                "appended after the agent global prompt wherever that prompt is "
                "injected. Empty by default and never exported by the prompt sync. "
                "TASK-2127."
            ),
        },
    ),
    "agents.global_prompt": PromptDefinition(
        key="agents.global_prompt",
        title="Agent Global System Prompt",
        category="agent_execution",
        required_vars=(),
        metadata={
            "notes": (
                "Shared system-prompt block for AGENT backends (Claude Code, "
                "Codex), added to the cacheable "
                "system-prompt prefix (agent-only; chat bots never see it). "
                "Default body steers planning away from harness plan mode and "
                "toward the BawtHub task system for observability. Supports "
                "per-bot overrides via scope_type=bot; leave body empty to "
                "inject nothing."
            ),
        },
    ),
    "agents.session_seed_briefing": PromptDefinition(
        key="agents.session_seed_briefing",
        title="Agent Session Seed Briefing",
        category="agent_execution",
        required_vars=(),
        metadata={
            "notes": (
                "Header of the briefing turn that opens a fresh agent session "
                "(/new, reset, backend switch, cold start) with app-selected "
                "history. The bridge renders the seed transcript beneath it. "
                "Claude Code writes it into a synthetic transcript; Codex "
                "injects it as a thread item. Resolved per bot at dispatch. "
                "TASK-1579."
            ),
        },
    ),
    "agents.turn_cutoff_notice": PromptDefinition(
        key="agents.turn_cutoff_notice",
        title="Agent Turn Cut-off Notice",
        category="agent_execution",
        required_vars=("cause", "ended_at"),
        metadata={
            "notes": (
                "Prefixed to the first agent turn after the system cut off the "
                "previous turn in the same session: a bridge restart (host "
                "shutdown) or the app's inactivity watchdog. A killed tool call "
                "reaches the agent as the SDK's user-rejection text, so this must "
                "say nobody rejected anything and the bot should resume. {cause} "
                "is the cut-off cause, {ended_at} its UTC time. A body that is "
                "blank or no longer renders falls back to this default. Resolved "
                "per bot at dispatch. TASK-1738."
            ),
        },
    ),
    "agents.model_switch_notice": PromptDefinition(
        key="agents.model_switch_notice",
        title="Agent Model Switch Notice",
        category="agent_execution",
        required_vars=("model",),
        metadata={
            "notes": (
                "Appended once to the first agent turn after the bot's model "
                "changed while its SDK session was kept: the harness ignores a "
                "new system prompt on resume, so the pinned <runtime-context> "
                "model is stale until the next session boundary. {model} is the "
                "current model id. Resolved per bot at dispatch. TASK-1956."
            ),
        },
    ),
    "agents.side_chat_notice": PromptDefinition(
        key="agents.side_chat_notice",
        title="Agent Side Chat Notice",
        category="agent_execution",
        metadata={
            "notes": (
                "Prefixed once to the first message of a side chat, which starts "
                "from a copy of the main conversation while main keeps running. "
                "Model-only: never shown in the chat. TASK-3887."
            ),
        },
    ),
    "agents.assigned_cards": PromptDefinition(
        key="agents.assigned_cards",
        title="Agent Assigned Cards",
        category="agent_execution",
        required_vars=("cards", "fleet"),
        metadata={
            "notes": (
                "Appended to every eligible agent turn's user message (never the pinned "
                "system prompt), built from the live board. {cards} is one line per "
                "card (ID, status with WAITING kind, title), IN_PROGRESS first, capped. "
                "{fleet} is empty, or for coordinators a leading newline and one fleet "
                "line. Resolved per bot at dispatch. TASK-2432."
            ),
        },
    ),
    "agents.computer_locked_notice": PromptDefinition(
        key="agents.computer_locked_notice",
        title="Agent Computer Access Off Notice",
        category="agent_execution",
        required_vars=("folder",),
        metadata={
            "notes": (
                "Prefixed to every agent turn while computer access is off, the state a "
                "new install starts in. It only explains: the bot runs in its workspace, "
                "which can't reach the computer, whatever this says. {folder} is where "
                "its project files are. TASK-4073, TASK-4939."
            ),
        },
    ),
    "agents.computer_locked_answer_notice": PromptDefinition(
        key="agents.computer_locked_answer_notice",
        title="Local Chat Computer Access Off Notice",
        category="agent_execution",
    ),
    "agents.computer_unlocked_notice": PromptDefinition(
        key="agents.computer_unlocked_notice",
        title="Agent Computer Access Back On Notice",
        category="agent_execution",
        required_vars=("folder",),
        metadata={
            "notes": (
                "Prefixed to a chat's first agent turn after computer access is turned "
                "on, because the chat still holds the notices that it was off. Repeats "
                "until one turn ends normally. {folder} is where the bot's files from "
                "its workspace are. TASK-4632, TASK-4939."
            ),
        },
    ),
    "agents.computer_access_granted": PromptDefinition(
        key="agents.computer_access_granted",
        title="Agent Computer Access Granted",
        category="agent_execution",
        metadata={
            "notes": (
                "Sent to each bot that asked for computer access when a person turns it "
                "on, as a turn of its own. TASK-4520."
            ),
        },
    ),
    "agents.page_handoff_over": PromptDefinition(
        key="agents.page_handoff_over",
        title="Agent Page Handoff Over",
        category="agent_execution",
        metadata={
            "notes": (
                "Sent to a bot that let the user answer a site's human check in chat "
                "(web_browse handoff) when that is over. One line of JSON follows: "
                "the site and how it ended. TASK-4620."
            ),
        },
    ),
    "agents.room_freeze_notice": PromptDefinition(
        key="agents.room_freeze_notice",
        title="Agent In-the-Room Freeze Notice",
        category="agent_execution",
        metadata={
            "notes": (
                "Prefixed to every agent turn while an operator freeze with "
                "admit_user (\"in the room\") covers the bot: only the user's own "
                "chat reaches bots, other work queues until thaw. Per turn, not "
                "in the system prompt, because agent prompts are pinned per "
                "session. A blank body falls back to this default. TASK-1692."
            ),
        },
    ),
    "agents.scheduled_run_notice": PromptDefinition(
        key="agents.scheduled_run_notice",
        title="Scheduled Run Main-Session Notice",
        category="agent_execution",
        required_vars=("runs", "remaining"),
        metadata={"notes": "Bounded completed dedicated-run receipts appended to the next main SDK user message, never the pinned system prompt. TASK-1994."},
    ),
    "agents.session_seed_ack": PromptDefinition(
        key="agents.session_seed_ack",
        title="Agent Session Seed Acknowledgement",
        category="agent_execution",
        required_vars=(),
        metadata={
            "notes": (
                "Synthetic assistant reply that follows the session seed "
                "briefing, so the seeded history ends on an assistant turn. "
                "Resolved per bot at dispatch. TASK-1579."
            ),
        },
    ),
    "agents.tag_context": PromptDefinition(
        key="agents.tag_context",
        title="Agent Bot Tags and Roster",
        category="agent_execution",
        required_vars=(),
        metadata={
            "notes": (
                "Bot-tag section for AGENT backends (TASK-1249). Optional variables: "
                "{own_tag_instructions} (instructions of this bot's role tags, or "
                "their descriptions), {bot_roster} (visible agent bots: tags, "
                "provider) and {tag_catalog} (role tags: name, "
                "description, capabilities). Literal braces must be doubled. The "
                "product default ships a body; an empty override injects nothing. "
                "Supports per-bot "
                "overrides via scope_type=bot."
            ),
        },
    ),
    "agents.task_spec": PromptDefinition(
        key="agents.task_spec",
        title="Agent Task Spec (Planning Mode)",
        category="agent_execution",
        required_vars=("task_context",),
    ),
    "agents.task_execution": PromptDefinition(
        key="agents.task_execution",
        title="Agent Task Execution",
        category="agent_execution",
        required_vars=("task_context",),
    ),
    "agents.project_plan": PromptDefinition(
        key="agents.project_plan",
        title="Agent Project Plan",
        category="agent_execution",
        required_vars=(
            "project_name",
            "project_details",
            "project_context",
            "tasks_url",
            "project_url",
            "project_id",
        ),
    ),
    "agents.review": PromptDefinition(
        key="agents.review",
        title="Agent Review Dispatch",
        category="agent_execution",
        required_vars=(
            "task_context",
            "review_comment",
            "previous_response",
        ),
    ),
    "agents.docs": PromptDefinition(
        key="agents.docs",
        title="Agent Task System Reference Doc",
        category="agent_execution",
        required_vars=("origin", "task_section"),
    ),
    "recall.synthesis.system": PromptDefinition(
        key="recall.synthesis.system",
        title="Context Recall Evidence Selector",
        category="agent_execution",
        metadata={"notes": (
            "System prompt for the context_recall MCP tool's isolated synthesis call "
            "(global maintenance_model). The question + evidence JSON is the separate "
            "user prompt; body is used verbatim (never .format()-ed). Must keep the "
            "JSON findings contract — quotes are re-grounded against source bytes "
            "and ungrounded ones dropped. Bot-scoped overrides supported."
        )},
    ),
    "search.deep_plan.system": PromptDefinition(
        key="search.deep_plan.system",
        title="Deep Web Search: Plan Searches",
        category="agent_execution",
        metadata={"notes": (
            "System prompt for the first model step of a deep web_search. The user prompt is "
            "JSON {question, today, sources, only_from_the_past?}; used verbatim. Must keep the JSON "
            "searches contract. At most 4,000 characters. When it fails, only the question "
            "itself is searched."
        )},
    ),
    "search.deep_sort.system": PromptDefinition(
        key="search.deep_sort.system",
        title="Deep Web Search: Pick The Answers",
        category="agent_execution",
        metadata={"notes": (
            "System prompt for the second model step of a deep web_search, which reads the "
            "opened pages. The user prompt is JSON with untrusted_sources; used verbatim. Must "
            "keep the JSON findings contract: quotes are found again in the page by code and "
            "the others dropped. At most 4,000 characters."
        )},
    ),
    "voice.stt_cleanup.system": PromptDefinition(
        key="voice.stt_cleanup.system",
        title="Speech Transcript Cleanup",
        category="agent_execution",
        metadata={"notes": (
            "System prompt for /v1/llm/transcript-cleanup (TASK-3031): one fast "
            "utility call per spoken message before it is sent. The user prompt is "
            "JSON {names, recent, transcript}; the reply must be only the corrected "
            "transcript. Replies much longer than the transcript are discarded."
        )},
    ),
    "inter_bot.reply_channel.waited": PromptDefinition(
        key="inter_bot.reply_channel.waited",
        title="Inter-Bot Reply Channel: Waited",
        category="agent_execution",
        metadata={"notes": (
            "Appended to a bot-authored delivery sent with wait_for_reply=true. Tells "
            "the recipient its final response is returned to the sender's tool call, "
            "so it should not send a redundant callback. Resolved per delivery; "
            "target-bot overrides supported."
        )},
    ),
    "inter_bot.reply_channel.async": PromptDefinition(
        key="inter_bot.reply_channel.async",
        title="Inter-Bot Reply Channel: Async",
        category="agent_execution",
        required_vars=("sender_bot_id",),
        metadata={"notes": (
            "Appended to a bot-authored async (default, fire-and-forget) delivery. "
            "Tells the recipient its final response is NOT returned to the sender, so "
            "any requested answer must be sent back with bots_send_message. "
            "{sender_bot_id} is substituted by plain replacement (never .format()). "
            "Resolved per delivery; target-bot overrides supported."
        )},
    ),
    "inter_bot.reply_channel.waited_no_return": PromptDefinition(
        key="inter_bot.reply_channel.waited_no_return",
        title="Inter-Bot Reply Channel: Waited, Sender Unreachable",
        category="agent_execution",
        metadata={"notes": (
            "Replaces the waited note when the sender is an inactive bot (such as "
            "the external outside-agent bot, TASK-1362), which cannot receive bot "
            "messages. Same contract minus the separate follow-up. An async "
            "delivery from an inactive sender gets no note. Resolved per "
            "delivery; target-bot overrides supported."
        )},
    ),
    "inter_bot.restart_retry.continue": PromptDefinition(
        key="inter_bot.restart_retry.continue",
        title="Inter-Bot Restart Retry: Continue",
        category="agent_execution",
        metadata={"notes": (
            "Body of the system-created restart-retry delivery (TASK-1231B) that "
            "resumes a turn killed by its bridge host shutting down. It is prefixed "
            "to the original request, so it must tell the bot to check what it "
            "already completed and not repeat side effects. Used verbatim; a blank "
            "body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "approvals.approved_guidance": PromptDefinition(
        key="approvals.approved_guidance",
        title="Approved Tool Continuation",
        category="agent_execution",
        required_vars=("tool_name", "shown"),
        metadata={"notes": "Re-issues a user-approved tool call with its complete arguments; bot overrides supported."},
    ),
    "approvals.denied_guidance": PromptDefinition(
        key="approvals.denied_guidance",
        title="Denied Tool Continuation",
        category="agent_execution",
        required_vars=("tool_name", "shown"),
        metadata={"notes": "Continues without a user-denied tool call; bot overrides supported."},
    ),
    "approvals.responded_guidance": PromptDefinition(
        key="approvals.responded_guidance",
        title="Responded Tool Continuation",
        category="agent_execution",
        required_vars=("tool_name", "shown", "message"),
        metadata={"notes": "Delivers a user's guidance instead of running the tool; bot overrides supported."},
    ),
    "approvals.no_response_guidance": PromptDefinition(
        key="approvals.no_response_guidance",
        title="Reviewed Tool Continuation (No Response)",
        category="agent_execution",
        required_vars=("tool_name",),
        metadata={"notes": "Continues without the tool when a review supplies no further guidance; bot overrides supported."},
    ),
    "approvals.mcp_result_guidance": PromptDefinition(
        key="approvals.mcp_result_guidance",
        title="MCP Result Continuation Guidance",
        category="agent_execution",
        metadata={"notes": (
            "Instructions after a server-executed MCP tool result. The app frames the "
            "result as protocol data, so editing this text cannot change tool-result "
            "classification. Resolved at each continuation; bot overrides supported."
        )},
    ),
    "approvals.continuation_reset_guidance": PromptDefinition(
        key="approvals.continuation_reset_guidance",
        title="Approval Continuation After /new",
        category="agent_execution",
        metadata={"notes": (
            "Instructions when an approval continuation follows the user's /new "
            "reset. Versioned MCP-result frames retain classification after edits. "
            "Resolved at each redirected continuation; bot overrides supported."
        )},
    ),
    "approvals.approver_request": PromptDefinition(
        key="approvals.approver_request",
        title="Approver Notice: Approval Requested",
        category="agent_execution",
        required_vars=("request_id", "requested_by", "operation", "title", "risk_level",
                       "severity", "args"),
        metadata={"notes": (
            "Body of the system delivery (TASK-1661) that tells a bot holding the "
            "approve_ops grant that another bot's ops_run approval is pending. "
            "{args} are the operation's arguments with x-sensitive values masked. "
            "It must name ops_approvals_get and ops_approval_resolve and say "
            "someone else may decide first. Approver-bot overrides supported."
        )},
    ),
    "approvals.approver_resolved": PromptDefinition(
        key="approvals.approver_resolved",
        title="Approver Notice: Approval Decided",
        category="agent_execution",
        required_vars=("request_id", "requested_by", "operation", "status", "resolved_by"),
        metadata={"notes": (
            "Steer-only follow-up (TASK-1661) telling an approver bot that a request "
            "it was notified about has been decided by someone else. {resolved_by} "
            "is a bot slug or \"a person\"; the resolver's reason is never included. "
            "Approver-bot overrides supported."
        )},
    ),
    "deliveries.failure_notice": PromptDefinition(
        key="deliveries.failure_notice",
        title="Delegated Delivery Failure Notice",
        category="agent_execution",
        required_vars=("worker_bot_id", "task_id", "delivery_id",
                       "failed_turn_id", "turn_status",
                       "error_code", "existing_retry_delivery_id"),
        metadata={"notes": (
            "System-authored failure callback to the verified initiating durable session. "
            "Error category is allowlisted; provider text/tool arguments are never included. "
            "Warn that effects may persist and never authorize replay or restart. "
            "Blank/unavailable rendering rolls back production for a later leader sweep."
        )},
    ),
    "deliveries.cancel_notice": PromptDefinition(
        key="deliveries.cancel_notice",
        title="Cancelled Delivery Notice",
        category="agent_execution",
        required_vars=("delivery_id", "target_bot_id", "task_id", "reason", "excerpt"),
        metadata={"notes": (
            "Body of the system delivery (TASK-1327) that tells an agent bot a "
            "message it sent to another bot was cancelled before it ran: by the "
            "user's Stop, the queue hold's Cancel all, the cancel API or recovery. "
            "{reason} is the recorded cancel reason and {excerpt} the message's "
            "first 200 characters. It must say the message will not be delivered "
            "and that a user-stopped message is not to be resent automatically. "
            "A blank body or one that no longer renders leaves the delivery "
            "unstamped for retry. Sender-bot overrides supported."
        )},
    ),
    "deliveries.stopped_after_start_notice": PromptDefinition(
        key="deliveries.stopped_after_start_notice",
        title="Stopped Started Delivery Notice",
        category="agent_execution",
        required_vars=("delivery_id", "target_bot_id", "task_id", "reason", "excerpt"),
        metadata={"notes": (
            "Notifies a sender that the user's Stop ended a delivery after its "
            "target actually began running. Never say no work was done or that "
            "the message was cancelled before delivery; partial effects are possible. "
            "Do not resend automatically. Sender-bot overrides supported."
        )},
    ),
    "ops.blocked_notification": PromptDefinition(
        key="ops.blocked_notification",
        title="Ops Preflight Blocked Notice",
        category="agent_execution",
        metadata={"notes": (
            "Instructions after the fixed OPS_BLOCKED header and dynamic job JSON. "
            "The approved job is still queued, not completed; no action was submitted "
            "by this preflight attempt. Do not re-issue ops_run or submit another job. "
            "Used verbatim; blank/unavailable text falls back to the product default. "
            "Target-bot overrides supported."
        )},
    ),
    "ops.quiesce_receipt": PromptDefinition(
        key="ops.quiesce_receipt",
        title="Ops Quiesce Receipt",
        category="agent_execution",
        metadata={"notes": (
            "Prefix of the system delivery (TASK-1233 e) that brings a direct "
            "quiesce ops job's terminal receipt to the caller it held: that caller "
            "was told to end its turn, so this new turn is how it learns the "
            "outcome. The receipt JSON is appended. It must say the operation "
            "already ran or failed and is not to be re-run. Used verbatim; a blank "
            "body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "ops.quiesce_resume": PromptDefinition(
        key="ops.quiesce_resume",
        title="Ops Quiesce Resume",
        category="agent_execution",
        metadata={"notes": (
            "TASK-1798: prefix of the system delivery sent once per bot whose turn a "
            "quiesce ops job held, after the job ended and its target is up (it "
            "succeeded, or never ran). JSON with the job id, operation, state and the "
            "bot's own ops_quiesce_ack note is appended. It must tell the bot to pick "
            "its work up again and not to re-run the operation. Used verbatim; a blank "
            "body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "houses.move_in_continue": PromptDefinition(
        key="houses.move_in_continue",
        title="House Move: Carry On",
        category="agent_execution",
        metadata={"notes": (
            "TASK-3935: the system delivery that starts a bot's next turn inside the house "
            "it just moved into. {house} is replaced with the house id. It must tell the bot "
            "to carry on its work and not to move again. A blank body falls back to the "
            "seed. Target-bot overrides supported."
        )},
    ),
    "schedule.wakeup_failed": PromptDefinition(
        key="schedule.wakeup_failed",
        title="Wake-up Failed Notice",
        category="agent_execution",
        metadata={"notes": (
            "TASK-2436: prefix of the system delivery sent to the target, creator "
            "and task owner bots when a bot-created wake-up ends failed or unknown. "
            "JSON with the state, error, schedule, task, occurrence and a prompt "
            "excerpt is appended. It must say the wake-up was not retried and tell "
            "the bot to resume or reschedule work the prompt still carries. Used "
            "verbatim; a blank body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "schedule.wakeup_skipped": PromptDefinition(
        key="schedule.wakeup_skipped",
        title="Wake-up Skipped Notice",
        category="agent_execution",
        metadata={"notes": (
            "TASK-2294: prefix of the system delivery sent to a bot when a one-time "
            "task-tagged wake-up it scheduled is skipped because the task completed, "
            "was archived, was finished or was handed off. JSON with the reason, "
            "task, occurrence and the original prompt is appended. It must tell the "
            "bot to finish any work the prompt still carries or reschedule it. Used "
            "verbatim; a blank body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "ops.quiesce_resume_blocked": PromptDefinition(
        key="ops.quiesce_resume_blocked",
        title="Ops Quiesce Resume Blocked (coordinator notice)",
        category="agent_execution",
        metadata={"notes": (
            "TASK-1798: prefix of the system delivery sent to each coordinator bot "
            "(runtime setting ops_resume_coordinator_capability) instead of resuming "
            "held bots, when a quiesce ops job ran and did not succeed. JSON with the "
            "job, its error and the held bots with their notes is appended. It must "
            "ask for a health check and a manual resume, never a re-run. Used "
            "verbatim; a blank body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "tasks.chain_break_owner": PromptDefinition(
        key="tasks.chain_break_owner",
        title="Chain Check: Owner Notice",
        category="agent_execution",
        metadata={"notes": (
            "TASK-2700: prefix of the system delivery sent to a card's owner when a turn "
            "ends and the card (IN_PROGRESS or WAITING) has no next event. JSON with the "
            "card, its status and what is missing is appended. The steps live in the "
            "agent-system skill's Card checks section, added here only for a bot whose "
            "conversation lacks it (TASK-4936). One line asking for the next "
            "step now, a next event, or a status naming who acts. Used verbatim; a blank "
            "body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "tasks.chain_break_escalation": PromptDefinition(
        key="tasks.chain_break_escalation",
        title="Chain Check: Coordinator Escalation",
        category="agent_execution",
        metadata={"notes": (
            "TASK-2700: prefix of the system delivery sent to one bot holding the "
            "coordinate capability when a card is still chainless after its owner was "
            "woken and the owner's turn ended. JSON with the card, owner and what is "
            "missing is appended. Used verbatim; a blank body falls back to the seed. "
            "Target-bot overrides supported."
        )},
    ),
    "tasks.chain_event_wake": PromptDefinition(
        key="tasks.chain_event_wake",
        title="Chain Check: Waiting Event Fired",
        category="agent_execution",
        metadata={"notes": (
            "TASK-2700: prefix of the system delivery sent to the owner of each card "
            "WAITING RELEASE or RESTART when a matching event fires (a succeeded "
            "operation listed in task_chain_release_operations or "
            "task_chain_restart_operations, or POST /v1/task-chain/events). JSON with "
            "the event and the card is appended. Used verbatim; a blank body falls back "
            "to the seed. Target-bot overrides supported."
        )},
    ),
    "tasks.review_notice": PromptDefinition(
        key="tasks.review_notice",
        title="Card Ready for Its Coordinator",
        category="agent_execution",
        metadata={"notes": (
            "TASK-4685: prefix of the system delivery sent to a card's coordinator each time "
            "the card enters REVIEW, and once when a bot finishes work a person asked another "
            "bot for without a REVIEW. JSON with the card, its result and reviews is appended, "
            "plus asked_by, asked_bot and answer when a person is waiting. The steps live in the "
            "agent-system skill's Card checks section, added here only for a bot whose "
            "conversation lacks it (TASK-4936). One line asking for the "
            "card to be closed, sent back or passed to the user, and for the person's result to "
            "reach the chat they asked in. Used verbatim; a blank body falls back to the seed. "
            "Target-bot overrides supported."
        )},
    ),
    "tasks.handoff_result": PromptDefinition(
        key="tasks.handoff_result",
        title="Handed-Off Card Finished",
        category="agent_execution",
        metadata={"notes": (
            "TASK-4466: prefix of the system delivery sent to the bot that assigned a card "
            "to another bot because a person asked it to, once that bot finishes the card "
            "without reporting back. Only for an install with no usable coordinator; otherwise "
            "tasks.review_notice goes to one (TASK-4685). JSON with the card and the finished "
            "answer is appended, after the agent-system skill's Card checks steps when the bot's "
            "conversation lacks them (TASK-4936). "
            "It must ask for the result itself in the assigner's own chat. Used verbatim; a "
            "blank body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "ops.quiesce_request": PromptDefinition(
        key="ops.quiesce_request",
        title="Ops Quiesce Request (control steer)",
        category="agent_execution",
        metadata={"notes": (
            "The control steer (TASK-1233 B3) the app's quiesce control pump sends into "
            "each running turn a quiesce ops job holds, at the next tool boundary "
            "(priority next: running tools are never killed). It must ask the bot to "
            "reach a safe stopping point and end its turn, not start new work or poll, "
            "and may invite an ops_quiesce_ack. TASK-2121: it carries the user's verbatim "
            "definition of a \"finished\" ack (no resume; note required), identical to the "
            "ops_quiesce_ack status description. Sent once per held run, from system. "
            "Used verbatim; a blank body falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "ops.quiesce_interrupt_frame": PromptDefinition(
        key="ops.quiesce_interrupt_frame",
        title="Ops Quiesce Interrupt Frame (escalated control steer)",
        category="agent_execution",
        required_vars=("messages",),
        metadata={"notes": (
            "TASK-1748: the replacement query when a quiesce request sat queued behind a "
            "long-running tool and the app interrupted that tool. {messages} is replaced by "
            "the ops.quiesce_request text. It must tell the bot the interruption came from "
            "the system (not a user rejection) and to end its turn now, never to continue "
            "the task. A body without {messages} falls back to the seed. Target-bot "
            "overrides supported."
        )},
    ),
    "ops.quiesce_end_turn.new_turn": PromptDefinition(
        key="ops.quiesce_end_turn.new_turn",
        title="Ops Quiesce End Turn (receipt as a new turn)",
        category="agent_execution",
        metadata={"notes": (
            "caller_instruction.message on ops_run / ops_job_status (TASK-1233) when a "
            "quiesce job holds its own caller and the terminal receipt will arrive as a "
            "new turn (approved job, or a direct job with a receipt callback). It must "
            "tell the bot to end its turn and not poll. Used verbatim; a blank body "
            "falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "ops.quiesce_end_turn.no_receipt": PromptDefinition(
        key="ops.quiesce_end_turn.no_receipt",
        title="Ops Quiesce End Turn (no receipt pushed)",
        category="agent_execution",
        metadata={"notes": (
            "caller_instruction.message (TASK-1233) when a direct quiesce job holds a "
            "caller that had no session to bind a receipt callback to. It must tell the "
            "bot to end its turn and must not promise a receipt, callback or new turn; "
            "the bot checks ops_job_status in a later turn. Used verbatim; a blank body "
            "falls back to the seed. Target-bot overrides supported."
        )},
    ),
    "chat.steer.next_aside": PromptDefinition(
        key="chat.steer.next_aside",
        title="Mid-turn Message (next tool boundary)",
        category="agent_execution",
        required_vars=("message",),
        metadata={"notes": (
            "Frames a priority=next steer (TASK-1300): a user or bot message delivered "
            "into a running claude-code turn at its next tool boundary, without "
            "interrupting it. {message} is the message text. It must say the running "
            "work was not interrupted and ask the bot to continue the task. A body "
            "that is blank or no longer renders {message} falls back to this prompt's "
            "default body; if that can't render either, the steer is refused. Not used for system control steers. Target-bot overrides supported."
        )},
    ),
    "chat.steer.next_aside_spoken": PromptDefinition(
        key="chat.steer.next_aside_spoken",
        title="Mid-turn Message Spoken on a Call",
        category="agent_execution",
        required_vars=("message",),
        metadata={"notes": (
            "Used instead of chat.steer.next_aside when the user said the message on a live "
            "call: they hear nothing until the bot writes, so it must ask for an answer before "
            "more work. {message} is what they said. Same fallback rules. TASK-4754."
        )},
    ),
    "chat.steer.interrupt_replacement": PromptDefinition(
        key="chat.steer.interrupt_replacement",
        title="Mid-turn Interruption (replacement query)",
        category="agent_execution",
        required_vars=("messages",),
        metadata={"notes": (
            "The query that replaces an interrupted claude-code turn (TASK-1300): a "
            "priority=now steer, or 'Interrupt now' on held messages. {messages} is "
            "every interrupting message in send order, each attributed to its sender "
            "and separated by a blank line. It must ask the bot to continue the "
            "interrupted task unless a message says to stop. A body that is blank or "
            "no longer renders {messages} falls back to this prompt's default body; if "
            "that can't render either, the interrupt is refused. Target-bot overrides "
            "supported."
        )},
    ),
    "agents.working_memory.section": PromptDefinition(
        key="agents.working_memory.section",
        title="Working Memory: Section",
        category="agent_execution",
        required_vars=("items",),
        metadata={"notes": (
            "System-prompt section listing a bot's open working-memory items "
            "(TASK-1281, docs/WORKING_MEMORY.md 8.1). Rendered only for opted-in "
            "claude-code bots in a pinned session, and frozen into the session's pinned "
            "prompt until its next boundary. {items} is one JSON line per item, filled by "
            "plain replacement; a body without {items} falls back to this default. "
            "Bot overrides supported."
        )},
    ),
    "agents.working_memory.section_empty": PromptDefinition(
        key="agents.working_memory.section_empty",
        title="Working Memory: Empty Section",
        category="agent_execution",
        metadata={"notes": (
            "Working-memory section used when the bot has no open items (TASK-1281, 8.1). "
            "Bot overrides supported."
        )},
    ),
    "agents.working_memory.section_unavailable": PromptDefinition(
        key="agents.working_memory.section_unavailable",
        title="Working Memory: Unavailable Section",
        category="agent_execution",
        metadata={"notes": (
            "Working-memory section used when storage failed at render time (TASK-1281, "
            "8.1). It must say the list could not be loaded, never that it is empty. "
            "Bot overrides supported."
        )},
    ),
    "agents.working_memory.notice": PromptDefinition(
        key="agents.working_memory.notice",
        title="Working Memory: Change Notice",
        category="agent_execution",
        metadata={"notes": (
            "One line appended to the outbound user message of the next started turn "
            "after working memory changed outside this session (TASK-1281, 9). Never "
            "stored in chat history. No item content. Bot overrides supported."
        )},
    ),
    "agents.working_memory.scheduled_note": PromptDefinition(
        key="agents.working_memory.scheduled_note",
        title="Working Memory: Scheduled Turn Note",
        category="agent_execution",
        metadata={"notes": (
            "Added to the outbound message of a scheduler turn for an opted-in bot "
            "(TASK-1281): scheduled automation should not act on working memory. "
            "An instruction, not an execution ban. Bot overrides supported."
        )},
    ),
    "agents.injected_skills.preamble": PromptDefinition(
        key="agents.injected_skills.preamble",
        title="Injected Skills: Preamble",
        category="agent_execution",
        metadata={"notes": (
            "Heading of the injected-skills section (TASK-1309), shown above the "
            "skill bodies assigned to an agent bot in 'inject' mode. The section "
            "is omitted when the bot has no injected skills. Bot overrides supported."
        )},
    ),
    "agents.injected_skills.entry": PromptDefinition(
        key="agents.injected_skills.entry",
        title="Injected Skills: Entry",
        category="agent_execution",
        required_vars=("ref", "base_dir", "body"),
        metadata={"notes": (
            "One injected skill (TASK-1309). Variables: {ref} (skill name), "
            "{base_dir} (directory its relative paths resolve against) and {body} "
            "(SKILL.md without frontmatter; required, or the section is dropped). "
            "Filled by plain substitution, so other braces are literal. Bot "
            "overrides supported."
        )},
    ),
    **{
        key: PromptDefinition(
            key=key,
            title=f"Setup: Starter Personality ({key.rsplit('.', 1)[-1].title()})",
            category="setup",
            required_vars=("name",),
            metadata={"notes": (
                "Personality of a starter bot whose live text describes other bots, which a new "
                "install doesn't have (TASK-4080). Written into the Setup catalog by the product "
                "sync, by the bot's main role ('assistant' without one). {name} is the bot's name. "
                "Never mention other bots by name or assume any exist."
            )},
        )
        for key in shipped_keys("setup.persona.")
    },
    "setup.first_agent_prompt": PromptDefinition(
        key="setup.first_agent_prompt",
        title="Setup: First Agent Prompt",
        category="setup",
        metadata={"notes": (
            "Starting system prompt the setup wizard offers for the tenant's first "
            "bot, a claude-code agent (TASK-1293/1297). Served by GET /v1/setup/first-bot "
            "as default_system_prompt; the operator can edit it before creating the bot, "
            "and the bot then owns its own copy. Keep it owner-neutral."
        )},
    ),
    "agents.live_voice_notice": PromptDefinition(
        key="agents.live_voice_notice",
        title="Said by OpenAI Narrator on a Call",
        category="agents",
        required_vars=("lines",),
        metadata={"notes": (
            "Added to an agent's next turn with what Narrator said on a call, which its "
            "own transcript never saw (TASK-4246)."
        )},
    ),
    "chat.live_voice": PromptDefinition(
        key="chat.live_voice",
        title="OpenAI Narrator on Calls",
        category="chat",
        required_vars=("bot_name", "answering"),
        metadata={"notes": (
            "Instructions for Narrator, the live speech model on calls with a bot whose "
            "live_voice_model setting names one (TASK-4246, TASK-4696). Read when a call starts. "
            "{answering} is chat.live_voice_waits or chat.live_voice_answers, by the bot's setting."
        )},
    ),
    "calls.narrator": PromptDefinition(
        key="calls.narrator",
        title="Narrator: What to Say While a Bot Works",
        category="calls",
        required_vars=("bot_name",),
        metadata={"notes": (
            "Instructions for the small text model that turns a running turn into short spoken lines "
            "(TASK-4752, llm_bawt/narrator). Kept byte-stable so it stays cached; what is new comes in each message."
        )},
    ),
    "agents.call_screen_notice": PromptDefinition(
        key="agents.call_screen_notice",
        title="Opened by the Call Itself",
        category="agents",
        required_vars=("lines",),
        metadata={"notes": (
            "Added to an agent's next turn with what the call showed the user by itself, which the "
            "agent's own transcript never saw (TASK-4746)."
        )},
    ),
    "calls.screen": PromptDefinition(
        key="calls.screen",
        title="On a Call: What They Want to See",
        category="calls",
        required_vars=("bot_name",),
        metadata={"notes": (
            "Instructions for the small text model that picks what a caller asked to see, by number "
            "(TASK-4746, llm_bawt/calls/screen.py). The code takes only the answers named here."
        )},
    ),
    "calls.screen_opened": PromptDefinition(
        key="calls.screen_opened",
        title="On a Call, Said Aloud: It Opened",
        category="calls",
        metadata={"notes": "Spoken word for word when the app showed it (TASK-4746)."},
    ),
    "calls.screen_back": PromptDefinition(
        key="calls.screen_back",
        title="On a Call, Said Aloud: Went Back",
        category="calls",
        metadata={"notes": "Spoken word for word when the app went back a page (TASK-4746)."},
    ),
    "calls.screen_closed": PromptDefinition(
        key="calls.screen_closed",
        title="On a Call, Said Aloud: Closing a Popup",
        category="calls",
        metadata={"notes": "Spoken word for word when the app closed the topmost popup, which may ask about unsaved edits first (TASK-4746)."},
    ),
    "calls.screen_link": PromptDefinition(
        key="calls.screen_link",
        title="On a Call, Said Aloud: Only the Link",
        category="calls",
        metadata={"notes": "Spoken word for word when the device on the call can't be moved; the link is added to the line in the chat (TASK-4746)."},
    ),
    "calls.screen_unsure": PromptDefinition(
        key="calls.screen_unsure",
        title="On a Call, Said Aloud: No Confirmation",
        category="calls",
        metadata={"notes": "Spoken word for word when the app took the request but never confirmed it (TASK-4746)."},
    ),
    "calls.screen_missing": PromptDefinition(
        key="calls.screen_missing",
        title="On a Call, Said Aloud: No Such Page",
        category="calls",
        metadata={"notes": "Spoken word for word when the app has no such page (TASK-4746)."},
    ),
    "calls.screen_nothing": PromptDefinition(
        key="calls.screen_nothing",
        title="On a Call, Said Aloud: Nothing Changed",
        category="calls",
        metadata={"notes": "Spoken word for word when there was nothing to close or go back to (TASK-4746)."},
    ),
    "calls.screen_which": PromptDefinition(
        key="calls.screen_which",
        title="On a Call, Said Aloud: Which One?",
        category="calls",
        required_vars=("first", "second"),
        metadata={"notes": "Spoken word for word when two things fit equally well (TASK-4746)."},
    ),
    "chat.live_voice_waits": PromptDefinition(
        key="chat.live_voice_waits",
        title="OpenAI Narrator: Wait for the Bot",
        category="chat",
        required_vars=("bot_name",),
        metadata={"notes": "Part of chat.live_voice when live_voice_answers is \"wait\" (TASK-4696)."},
    ),
    "chat.live_voice_answers": PromptDefinition(
        key="chat.live_voice_answers",
        title="OpenAI Narrator: Answer When It Can",
        category="chat",
        required_vars=("bot_name",),
        metadata={"notes": "Part of chat.live_voice when live_voice_answers is \"answer\" (TASK-4696)."},
    ),
    "chat.live_voice_pronoun": PromptDefinition(
        key="chat.live_voice_pronoun",
        title="OpenAI Narrator: He, She or They",
        category="chat",
        required_vars=("bot_name", "pronoun"),
        metadata={"notes": (
            "Follows the answering part of chat.live_voice. {pronoun} is she, he or they, by the "
            "bot's own chosen voice (TASK-4742)."
        )},
    ),
    "chat.narrated_prefix": PromptDefinition(
        key="chat.narrated_prefix",
        title="Turn on a Call a Narrator Speaks On",
        category="chat",
        required_vars=(),
        metadata={"notes": (
            "In place of the voice-mode rules when either narrator tells the user the reply: the bot writes "
            "in full (TASK-4696, TASK-4751). On an agent's user message, or in a chat bot's system prompt."
        )},
    ),
    "chat.live_voice_call_starts": PromptDefinition(
        key="chat.live_voice_call_starts",
        title="OpenAI Narrator: The Call Starts",
        category="chat",
        required_vars=(),
        metadata={"notes": (
            "Follows the earlier chat a live voice is given when a call starts, so it doesn't open "
            "the call by finishing the last reply (TASK-4326). In the instructions it had no effect."
        )},
    ),
    "reports.request": PromptDefinition(
        key="reports.request",
        title="Daily Report Request",
        category="reports",
        required_vars=("cadence", "topic", "date", "stories", "max_items", "span", "facts"),
        metadata={"notes": (
            "The message a bot gets when its user's report is due; its reply in the chat is the report "
            "(TASK-4786). stories tells it to call topic_report, or holds the stories for a model that can't "
            "call tools. facts is when the next one comes, and the first hello (setup.first_hello) or an offer. "
            "The chat folds the message to one line from its [heading]."
        )},
    ),
    "reports.topic_names": PromptDefinition(
        key="reports.topic_names",
        title="Names to Look For in a Typed Topic",
        category="reports",
        required_vars=("topic",),
        metadata={"notes": (
            "One tool-less call on the reporting bot's own model, or the one for background jobs when the bot's "
            "can't be called on its own, when a typed topic's own words find few stories and the bot gave no "
            "names itself (TASK-4588, TASK-4908). Each line is a part of the topic and its names (TASK-4724). The app searches "
            "the news for a name of each part in turn; one that finds nothing is ignored."
        )},
    ),
    "setup.first_week": PromptDefinition(
        key="setup.first_week",
        title="Setup: First Week",
        category="setup",
        required_vars=("facts", "tour"),
        metadata={"notes": (
            "Added to the coordinator's system prompt for seven days after setup (TASK-4073). "
            "facts is what the installer's own check recorded. tour is setup.tour, or setup.tour_small."
        )},
    ),
    "setup.tour": PromptDefinition(
        key="setup.tour",
        title="Setup: Tour",
        category="setup",
        required_vars=("voice", "offer"),
        metadata={"notes": (
            "The tour of BawtHub, done as one real job (TASK-4916). Part of setup.first_week, and follows a message "
            "that asks for the tour (/tour, \"show me around\") for any bot after that. voice says whether calls work "
            "here. offer is the free-model offer for the end of the first week's tour, or empty."
        )},
    ),
    "setup.tour_small": PromptDefinition(
        key="setup.tour_small",
        title="Setup: Tour on a Very Small Model",
        category="setup",
        required_vars=("voice",),
        metadata={"notes": (
            "In place of setup.tour for a bot on a very small local model, which can't be relied on to do a job "
            "(TASK-4916), or on a local one with under 64K of context, which has no room for one (TASK-5044). "
            "It is never offered."
        )},
    ),
    "setup.phone_note": PromptDefinition(
        key="setup.phone_note",
        title="Setup: Phone Note for a Local Model",
        category="setup",
        required_vars=("reply",),
        metadata={"notes": (
            "Follows a message that mentions a phone, in the first week, when the coordinator runs on a local model "
            "(TASK-4727). A small one ignores the same guidance in setup.first_week and makes up an app and an address."
        )},
    ),
    "setup.phone_followup": PromptDefinition(
        key="setup.phone_followup",
        title="Setup: Phone Follow-up for a Local Model",
        category="setup",
        metadata={"notes": (
            "In place of setup.phone_note when the bot's last reply sent them to the Phone app page (TASK-4727). "
            "Its lines repeat what that page says, so change them together."
        )},
    ),
    "setup.companion_prompt": PromptDefinition(
        key="setup.companion_prompt",
        title="Setup: A Companion's Starting Prompt",
        category="setup",
        required_vars=("name", "about"),
        metadata={"notes": (
            "The system prompt of a companion made in setup. about is what the person typed under "
            "\"What are they like?\". How a companion talks is companion.base; on a plan sign-in, where that "
            "isn't added to each chat, it is saved below this text."
        )},
    ),
    "setup.companion_hello": PromptDefinition(
        key="setup.companion_hello",
        title="Setup: A Companion's First Hello",
        category="setup",
        metadata={"notes": "Asks a companion made in setup for its first message, in place of setup.first_hello."},
    ),
    "setup.first_hello": PromptDefinition(
        key="setup.first_hello",
        title="Setup: First Hello",
        category="setup",
        required_vars=("then",),
        metadata={"notes": (
            "Asks the coordinator for its first message (TASK-4786): inside the first report's request, or by "
            "itself when setup picked no report. then is what follows the hello. "
            "The tour it offers is setup.tour."
        )},
    ),
    "setup.first_hello_small": PromptDefinition(
        key="setup.first_hello_small",
        title="Setup: First Hello on a Very Small Model",
        category="setup",
        required_vars=("then",),
        metadata={"notes": (
            "In place of setup.first_hello inside the first report's request, for a bot on a very small local "
            "model. It offers no tour (TASK-4916). then is what follows the hello. BawtHub itself ends the reply "
            "with how to change the model, and writes the whole hello when no report comes with it (TASK-5158)."
        )},
    ),
    "media.prompt_expansion.video": PromptDefinition(
        key="media.prompt_expansion.video",
        title="Video Prompt Expansion",
        category="media",
        required_vars=("prompt", "duration", "aspect_ratio"),
        metadata={
            "notes": (
                "The Media menu's magic button (TASK-958) sends this to the global "
                "maintenance_model to turn a short idea into a detailed "
                "text-to-video prompt. {prompt} is the user's text, {duration} "
                "the clip seconds, {aspect_ratio} e.g. 16:9."
            ),
        },
    ),
    "bots.write_prompt": PromptDefinition(
        key="bots.write_prompt",
        title="Write a Bot's Prompt",
        category="bots",
        required_vars=("name", "description"),
        metadata={"notes": (
            "TASK-3861: \"Write the prompt for me\" on the New Bot form sends this to the global "
            "maintenance_model. {description} is what the user typed, {name} the bot's name "
            "or \"not chosen yet\"."
        )},
    ),
    "bots.change_prompt": PromptDefinition(
        key="bots.change_prompt",
        title="Change a Bot's Prompt",
        category="bots",
        required_vars=("prompt", "change"),
        metadata={"notes": (
            "TASK-3861: \"Refine\" beside a bot's prompt sends this to the global maintenance_model. "
            "{prompt} is the current system prompt, {change} what the user asked for."
        )},
    ),
    "sessions.title.generate": PromptDefinition(
        key="sessions.title.generate",
        title="Generated Chat Title",
        category="sessions",
        required_vars=("message",),
        metadata={
            "notes": (
                "TASK-2064: sent to the global maintenance_model after a chat's "
                "first user message to name the chat (about 8 words). {message} "
                "is that message, cut to 2000 characters. Stored only when the "
                "chat has no user-given or schedule name."
            ),
        },
    ),
    "bug_reports.sort": PromptDefinition(
        key="bug_reports.sort",
        title="Bug Report Sorting",
        category="system",
        required_vars=("bugs", "report"),
        metadata={"notes": (
            "TASK-4919: sent to the global maintenance_model for each bug report this install collects. "
            "{report} is a stranger's text and {bugs} the earlier bugs, numbered. Only a listed number, "
            "\"new\" or \"junk\" is accepted as the answer; the call has no tools."
        )},
    ),
    "refine.system_guard": PromptDefinition(
        key="refine.system_guard",
        title="Text Refinement System Guard",
        category="refine",
    ),
    "refine.default_instruction": PromptDefinition(
        key="refine.default_instruction",
        title="Text Refinement Default Instruction",
        category="refine",
    ),
    "refine.user_frame": PromptDefinition(
        key="refine.user_frame",
        title="Text Refinement User Framing",
        category="refine",
        required_vars=("instruction", "text_json"),
        metadata={"notes": "Target text is encoded as a JSON string and inserted only after one-pass variable rendering."},
    ),
    # TASK-2725 step 6: condition-triggered companion modules.
    **{
        key: PromptDefinition(
            key=key, title=title, category="chat",
            metadata={"notes": "Companion module added to a companion bot's turn only "
                               "when its condition holds (TASK-2725). Override per bot."},
        )
        for key, title in COMPANION_MODULE_TITLES.items()
    },
    **{
        key: PromptDefinition(key=key, title=title, category=category,
                              required_vars=required,
                              metadata={"notes": f"{notes} One text for every bot; a per-bot version is not used."})
        for key, (title, category, required, notes) in NOTE_PROMPTS.items()
    },
}


def _register_synced_definitions() -> None:
    """Add manifest-only synced prompts (no Python definition) as built-ins."""
    for key, entry in load_manifest().items():
        if key in DEFAULT_PROMPT_DEFINITIONS or synced_body(key) is None:
            continue
        DEFAULT_PROMPT_DEFINITIONS[key] = PromptDefinition(
            key=key,
            title=str(entry.get("title") or key),
            category=str(entry.get("category") or "custom"),
            required_vars=tuple(str(v) for v in entry.get("required_vars") or ()),
            format=str(entry.get("format") or "plain_text"),
            metadata=dict(entry.get("metadata") or {}),
            code_only=entry.get("code_only") is True,
        )


_register_synced_definitions()
