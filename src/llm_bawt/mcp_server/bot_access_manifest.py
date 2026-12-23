"""Explicit protected-data tool classifications; catalog tests enforce coverage."""

BOT_TARGET_TOOLS = frozenset({
    "messages_add", "messages_get", "messages_get_by_id",
    "messages_get_for_summary", "messages_preview_recent", "messages_preview_since_minutes",
    "messages_preview_ignored", "messages_ignore_recent", "messages_ignore_since_minutes",
    "messages_ignore_by_id", "messages_forget", "messages_restore_ignored", "messages_mark_recalled",
    "messages_clear", "messages_remove_last_partial", "messages_truncate_to_heard", "context_get_recent",
    "system_stats", "sessions_get", "sessions_close",
    "sessions_get_active", "sessions_get_or_create_active", "sessions_rotate",
    "self_tail", "self_system_prompt", "self_model", "agent_context_health",
})
AGGREGATE_TOOLS = frozenset({
    "messages_search_all", "sessions_list",
})
SPECIAL_TOOLS = frozenset({"profile"})
# Existing self-namespace capabilities/backend/protected gates remain authoritative.
SELF_NAMESPACE_TOOLS = frozenset({
    "working_memory_list", "working_memory_create", "working_memory_update", "context_recall",
    "self_house",  # TASK-2118: signed caller only, no bot argument
    "companion_memory_search",  # TASK-2808: signed caller only, gated by companion_memory
    "companion_remember",  # TASK-2873: signed caller only, gated by companion_memory
})
# These are explicitly outside this history boundary (not inferred by a prefix).
NON_HISTORY_TOOLS = frozenset({
    "tasks_list", "tasks_board", "tasks_search_semantic", "tasks_get", "tasks_reviews_list",
    "tasks_reviews_add", "tasks_reviews_resolve_finding", "tasks_associate_current",
    "tasks_update", "tasks_delete",
    "tasks_add_dependency", "tasks_remove_dependency",
    "tasks_create", "tasks_get_context", "steps_update", "steps_delete", "steps_add", "steps_set",
    "steps_reorder",
    "projects_list", "projects_get", "projects_create", "projects_update", "projects_get_context",
    "projects_delete", "activity_get", "initiative_state", "ops_list_operations", "ops_run",
    "ops_job_status", "ops_job_cancel", "ops_quiesce_ack", "ops_catalog_edit", "media_lookup", "media_add", "media_queue", "media_history",
    "media_pipeline_status", "media_library_stats", "generate_image", "attachment_get", "pdf_convert", "speech_generate",
    "home_audio_devices", "home_audio_enqueue", "home_audio_status", "home_audio_cancel",
    "notify_user", "notifications_list", "schedule_wakeup", "playground_send", "ui_navigate",
    "computer_use",  # TASK-3790: the caller's own user, while they have it switched on
    "playground_read",  # TASK-3948: the caller's own user; hides private bots' items itself
    "home_look_at",  # TASK-3335: coordinators only; the caller's own user
    "avatar_preset",  # TASK-3460: the caller's own user and avatar
    "x_search", "x_counts", "web_search", "bots_list_available",
    "email_search", "email_read", "email_draft", "email_send",
    "youtube_channel", "youtube_videos", "youtube_upload", "youtube_update_video",
    "youtube_comments", "youtube_analytics", "youtube_delete_video",
    "monitors_list", "monitors_upsert", "monitors_mute", "monitors_test",
    "ops_approvals_list", "ops_approvals_get", "ops_approval_resolve", "ops_approval_withdraw", "browser_check_session",
    "usage_utility_rollup",  # TASK-1538: aggregate counts, no bot or content
    "inspect_bawthub_tasks",  # signed owner/bot turn and current frontend grant; no target argument
    "host_access_list",  # installation inventory; handler requires a signed turn
    "secret_request",  # TASK-2942: returns a name and dates, never a value; signed turn
    "secret_show",  # TASK-3871: the same; the value goes only to the user's browser
})
# ops_approvals_* (TASK-1609) read and decide approval cards, not history; the
# route hides private requesters' and other users' cards itself.
PARTICIPANT_TOOLS = frozenset({"bots_delivery_get", "bots_deliveries_list"})
# The user's 2026-10-23 ruling: do not add private-target delivery/reset mutation
# locks. Discovery filtering for availability/router candidates is a follow-up.
UNSCOPED_MUTATION_TOOLS = frozenset({
    "bots_send_message", "agent_context_reset", "agent_context_compact",
    "bots_delivery_cancel", "bots_profile_patch", "bots_grant_set",
})
# bots_profile_patch (TASK-1521) resolves the policy itself and refuses private
# and unknown targets alike, for every caller, owner included. bots_grant_set
# (TASK-1609) does the same in bot_tags.grants.authorize_bot_actor.
# TASK-1323: resolves BotAccess per call and narrows its own scope. Outside
# the guard on purpose: an excluded bot filter must not answer access_denied.
SCOPED_RETRIEVAL_TOOLS = frozenset({"messages_find", "messages_context", "tool_calls"})
# TASK-2874: the app's own MemoryClient calls these over MCP with its signed
# service principal (summary expansion, recall marking, partial cleanup,
# session creation, owner clear/forget). Bots never see or call them; the
# catalog hides them from listings and refuses non-service callers.
APP_INTERNAL_TOOLS = frozenset({
    "messages_get_for_summary", "messages_mark_recalled", "messages_remove_last_partial",
    "sessions_get_or_create_active", "messages_clear", "messages_forget",
    "messages_truncate_to_heard",
})
GUARDED_TOOLS = BOT_TARGET_TOOLS | AGGREGATE_TOOLS | SPECIAL_TOOLS | PARTICIPANT_TOOLS
CLASSIFIED_TOOLS = (GUARDED_TOOLS | SELF_NAMESPACE_TOOLS | NON_HISTORY_TOOLS
                    | UNSCOPED_MUTATION_TOOLS | SCOPED_RETRIEVAL_TOOLS)
