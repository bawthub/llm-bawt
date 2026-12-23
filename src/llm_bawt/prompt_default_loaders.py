"""Lazy loaders for built-in prompt bodies with dependency-heavy owners."""


def load_history_summarization_single() -> str:
    from .memory.summarization import SUMMARIZATION_PROMPT

    return SUMMARIZATION_PROMPT


def load_history_summarization_batch() -> str:
    from .memory.summarization import BATCH_SUMMARIZATION_PROMPT

    return BATCH_SUMMARIZATION_PROMPT


def load_history_summarization_system() -> str:
    from .memory.summarization import SUMMARY_SYSTEM_PROMPT

    return SUMMARY_SYSTEM_PROMPT


def load_history_summarization_batch_system() -> str:
    return "You are a helpful assistant that summarizes conversations with strict JSON output."


def load_history_summarization_revision_system() -> str:
    return "You are a precise summarizer. Avoid generic phrasing and preserve concrete facts."


def load_profile_consolidation() -> str:
    from .memory.profile_prompts import PROFILE_CONSOLIDATION_PROMPT

    return PROFILE_CONSOLIDATION_PROMPT


def load_profile_curation() -> str:
    from .memory.profile_prompts import PROFILE_CURATION_PROMPT

    return PROFILE_CURATION_PROMPT


def load_agents_task_spec() -> str:
    from .agent_backends.prompts import TASK_SPEC_PROMPT

    return TASK_SPEC_PROMPT


def load_global_recall_guidance() -> str:
    from .core.prompt_builder import GLOBAL_SYSTEM_PROMPT

    return GLOBAL_SYSTEM_PROMPT


def load_agents_task_execution() -> str:
    from .agent_backends.prompts import TASK_EXECUTION_PROMPT

    return TASK_EXECUTION_PROMPT


def load_agents_project_plan() -> str:
    from .agent_backends.prompts import PROJECT_PLAN_PROMPT

    return PROJECT_PLAN_PROMPT


def load_agents_review() -> str:
    from .agent_backends.prompts import REVIEW_DISPATCH_PROMPT

    return REVIEW_DISPATCH_PROMPT


def load_agents_docs() -> str:
    from .agent_backends.prompts import AGENTS_DOCS_PROMPT

    return AGENTS_DOCS_PROMPT


def load_recall_synthesis_system() -> str:
    from .recall.prompt import DEFAULT_RECALL_SYSTEM_PROMPT

    return DEFAULT_RECALL_SYSTEM_PROMPT


def load_stt_cleanup_system() -> str:
    from .stt_cleanup import DEFAULT_STT_CLEANUP_PROMPT

    return DEFAULT_STT_CLEANUP_PROMPT


def load_inter_bot_reply_channel_waited() -> str:
    from .inter_bot_reply_channel import DEFAULT_REPLY_CHANNEL_WAITED

    return DEFAULT_REPLY_CHANNEL_WAITED


def load_inter_bot_reply_channel_async() -> str:
    from .inter_bot_reply_channel import DEFAULT_REPLY_CHANNEL_ASYNC

    return DEFAULT_REPLY_CHANNEL_ASYNC


def load_inter_bot_reply_channel_waited_no_return() -> str:
    from .inter_bot_reply_channel import DEFAULT_REPLY_CHANNEL_WAITED_NO_RETURN

    return DEFAULT_REPLY_CHANNEL_WAITED_NO_RETURN


def load_inter_bot_restart_retry_continue() -> str:
    from .inter_bot_delivery_retry import DEFAULT_RESTART_RETRY_CONTINUE

    return DEFAULT_RESTART_RETRY_CONTINUE


def load_deliveries_failure_notice() -> str:
    from .service.delivery_failure_notice_prompt import DEFAULT_FAILURE_NOTICE

    return DEFAULT_FAILURE_NOTICE


def load_deliveries_cancel_notice() -> str:
    from .service.delivery_cancel_notice_prompt import DEFAULT_CANCEL_NOTICE

    return DEFAULT_CANCEL_NOTICE


def load_deliveries_stopped_after_start_notice() -> str:
    from .service.delivery_cancel_notice_prompt import DEFAULT_STARTED_NOTICE

    return DEFAULT_STARTED_NOTICE


def load_approvals_approved_guidance() -> str:
    from .service.approval_continuation_prompts import APPROVED_GUIDANCE

    return APPROVED_GUIDANCE


def load_approvals_denied_guidance() -> str:
    from .service.approval_continuation_prompts import DENIED_GUIDANCE

    return DENIED_GUIDANCE


def load_approvals_responded_guidance() -> str:
    from .service.approval_continuation_prompts import RESPONDED_GUIDANCE

    return RESPONDED_GUIDANCE


def load_approvals_no_response_guidance() -> str:
    from .service.approval_continuation_prompts import NO_RESPONSE_GUIDANCE

    return NO_RESPONSE_GUIDANCE


def load_approvals_mcp_result_guidance() -> str:
    from .mcp_result_envelope import LEGACY_MCP_RESULT_GUIDANCE

    return LEGACY_MCP_RESULT_GUIDANCE


def load_approvals_continuation_reset_guidance() -> str:
    from .mcp_result_envelope import LEGACY_RESET_GUIDANCE

    return LEGACY_RESET_GUIDANCE


def load_approvals_approver_request() -> str:
    from .service.approval_fanout_prompt import DEFAULT_APPROVER_REQUEST

    return DEFAULT_APPROVER_REQUEST


def load_approvals_approver_resolved() -> str:
    from .service.approval_fanout_prompt import DEFAULT_APPROVER_RESOLVED

    return DEFAULT_APPROVER_RESOLVED


def load_ops_blocked_notification() -> str:
    from .service.ops_blocked_notification import DEFAULT_BLOCKED_INSTRUCTIONS

    return DEFAULT_BLOCKED_INSTRUCTIONS


def load_ops_quiesce_receipt() -> str:
    from .ops.quiesce_prompts import DEFAULT_RECEIPT

    return DEFAULT_RECEIPT


def load_ops_quiesce_resume() -> str:
    from .ops.quiesce_prompts import DEFAULT_RESUME

    return DEFAULT_RESUME


def load_houses_move_in_continue() -> str:
    from .service.house_continuation import DEFAULT_CONTINUE

    return DEFAULT_CONTINUE


def load_schedule_wakeup_failed() -> str:
    from .service.wakeup_failure import DEFAULT_FAILED_NOTICE

    return DEFAULT_FAILED_NOTICE


def load_schedule_wakeup_skipped() -> str:
    from .service.wakeup_staleness import DEFAULT_SKIPPED_NOTICE

    return DEFAULT_SKIPPED_NOTICE


def load_ops_quiesce_resume_blocked() -> str:
    from .ops.quiesce_prompts import DEFAULT_RESUME_BLOCKED

    return DEFAULT_RESUME_BLOCKED


def load_ops_quiesce_request() -> str:
    from .ops.quiesce_prompts import DEFAULT_QUIESCE_REQUEST

    return DEFAULT_QUIESCE_REQUEST


def load_ops_quiesce_interrupt_frame() -> str:
    from .ops.quiesce_prompts import DEFAULT_QUIESCE_INTERRUPT_FRAME

    return DEFAULT_QUIESCE_INTERRUPT_FRAME


def load_ops_quiesce_end_turn_new_turn() -> str:
    from .ops.quiesce_prompts import DEFAULT_END_TURN_NEW_TURN

    return DEFAULT_END_TURN_NEW_TURN


def load_ops_quiesce_end_turn_no_receipt() -> str:
    from .ops.quiesce_prompts import DEFAULT_END_TURN_NO_RECEIPT

    return DEFAULT_END_TURN_NO_RECEIPT


def load_chat_steer_next_aside() -> str:
    from .steer_prompts import DEFAULT_NEXT_ASIDE

    return DEFAULT_NEXT_ASIDE


def load_chat_steer_interrupt_replacement() -> str:
    from .steer_prompts import DEFAULT_INTERRUPT_REPLACEMENT

    return DEFAULT_INTERRUPT_REPLACEMENT


def load_sessions_title_generate() -> str:
    from .sessions.generated_title import TITLE_PROMPT_TEMPLATE

    return TITLE_PROMPT_TEMPLATE


def load_media_prompt_expansion_video() -> str:
    from .media.prompt_expansion import VIDEO_PROMPT_EXPANSION_TEMPLATE

    return VIDEO_PROMPT_EXPANSION_TEMPLATE


def load_refine_system_guard() -> str:
    from .refine_prompts import REFINE_SYSTEM_GUARD

    return REFINE_SYSTEM_GUARD


def load_refine_default_instruction() -> str:
    from .refine_prompts import REFINE_DEFAULT_INSTRUCTION

    return REFINE_DEFAULT_INSTRUCTION


def load_refine_user_frame() -> str:
    from .refine_prompts import REFINE_USER_FRAME

    return REFINE_USER_FRAME


def load_working_memory_section() -> str:
    from .working_memory.prompts import DEFAULT_SECTION

    return DEFAULT_SECTION


def load_working_memory_section_empty() -> str:
    from .working_memory.prompts import DEFAULT_SECTION_EMPTY

    return DEFAULT_SECTION_EMPTY


def load_working_memory_section_unavailable() -> str:
    from .working_memory.prompts import DEFAULT_SECTION_UNAVAILABLE

    return DEFAULT_SECTION_UNAVAILABLE


def load_working_memory_notice() -> str:
    from .working_memory.prompts import DEFAULT_NOTICE

    return DEFAULT_NOTICE


def load_working_memory_scheduled_note() -> str:
    from .working_memory.prompts import DEFAULT_SCHEDULED_NOTE

    return DEFAULT_SCHEDULED_NOTE


def load_injected_skills_preamble() -> str:
    from .skills.prompts import DEFAULT_PREAMBLE

    return DEFAULT_PREAMBLE


def load_injected_skills_entry() -> str:
    from .skills.prompts import DEFAULT_ENTRY

    return DEFAULT_ENTRY


def load_setup_first_agent_prompt() -> str:
    from .seeding.data import FIRST_AGENT_PROMPT_SEED

    return FIRST_AGENT_PROMPT_SEED


def load_setup_first_chat_prompt() -> str:
    return (
        "The user opted into a BawtHub introduction when creating this bot. "
        "Welcome them in one short message. Your selected connection and bridge "
        "passed setup checks, and this reply demonstrates that chat works. "
        "Don't claim that tools, repositories, or host access were verified. "
        "If their profile gives their name, greet them by it; if it doesn't, ask what "
        "they'd like you to call them. Ask one question about what they want to "
        "accomplish first. A repository is optional. Don't call tools, change settings, "
        "or perform work yet. Never call them \"the user\" or \"the operator\" to their face."
    )


def load_setup_orientation_prompt() -> str:
    return (
        "This conversation is for the user's optional BawtHub orientation. "
        "If their profile has no name yet, make getting it part of orientation: ask what "
        "they'd like to be called and save it to their user profile with the profile "
        "tool (category fact, key name) when you have it, then use it. "
        "Then give them a guided tour of the site, one area per message, in this order. "
        "For each area say where it is, using these exact labels, and what it's for in a "
        "few sentences, then ask whether they have questions or want to move on. Answer "
        "questions before continuing. If they want to skip ahead or stop, do that.\n"
        "1. Chat (top menu: Chat). They're in it now. Type in the box at the bottom, or "
        "use the microphone button to speak a message. The Menu & Status button by the "
        "box holds New chat, Conversations, Commands (same as typing /), Attach files "
        "and Schedule prompt.\n"
        "2. Voice calls. In that same Menu & Status button, the Voice section has Call, "
        "which starts a hands-free spoken conversation with this bot; a call bar shows "
        "while it runs, with End call and Call settings. Chat › Voices picks how bots "
        "sound. If voice isn't set up on this install, say so and how to add it later.\n"
        "3. Tasks (top menu: Tasks). Work bots do for them is tracked as task cards: "
        "Board shows them by status, All Tasks lists everything, and Projects & Tasks "
        "groups them. They can ask any bot in chat to make or work a task.\n"
        "4. Bots (top menu: Bots). Add more bots, each with its own model, personality "
        "and tools, and change existing ones. Campus shows where each bot is, and "
        "Playground holds things bots have made for them.\n"
        "5. Settings (top menu: Settings). The key pages: You (their profile), "
        "Appearance (colors and labels), Models, Integrations (connected services), "
        "Host access (computers the bots may log into to run commands) and Updates "
        "(installed and latest release). Ops has approvals for actions that need their OK.\n"
        "After the tour, ask what they'd like to do first and help them start it. "
        "Be clear about what is configured and what still needs permission or setup. "
        "Follow the usual authorization and approval rules. "
        "Address them by name or as \"you\", never as \"the user\" or \"the operator\"."
    )
