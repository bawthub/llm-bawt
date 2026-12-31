"""The one list of what belongs to a bot: the purge, its preview and bot creation all read it.

``DELETED`` is also the purge's DELETE order, so a row comes before the rows it
refers to or is found through. A table added here is previewed, purged and
checked when a new bot takes the name.

Update the scope version when predicates or retention semantics change. Counts
are row counts (including overlapping retained subsets), never a summable total.
"""
from __future__ import annotations

from dataclasses import dataclass

SCOPE_VERSION = "bot-purge/14"


@dataclass(frozen=True)
class InventorySpec:
    key: str
    table: str
    columns: tuple[str, ...]
    predicate: str
    disposition: str
    reason: str
    dependencies: tuple[tuple[str, tuple[str, ...]], ...] = ()

    def present(self, tables) -> bool:
        """Whether every table this entry reads exists."""
        return {self.table, *(table for table, _ in self.dependencies)} <= set(tables)


def owned(table, column="bot_id", *, disposition="deleted", reason=None):
    return InventorySpec(table, table, (column,), f'{column}=:slug', disposition,
                         reason or "Selected by the existing standalone purge if its guards and transaction succeed.")


def scoped(table, *, disposition="deleted", reason=None):
    return InventorySpec(table, table, ("scope_type", "scope_id"),
                         "scope_type='bot' AND scope_id=:slug", disposition,
                         reason or "Only the exact bot scope is selected; user/global scopes are retained.")


_JOB_DEP = (("scheduled_jobs", ("id", "bot_id")),)
_JOB_PREDICATE = "job_id IN (SELECT id FROM scheduled_jobs WHERE bot_id=:slug)"

DELETED = (
    *(InventorySpec(t, t, ("bot_id",), "bot_id=:storage", "deleted",
                    "Storage-key selection, conditional on observed raw-identity attribution.")
      for t in ("messages", "forgotten_messages")),
    owned("sessions"), scoped("runtime_settings"),
    *(InventorySpec(t, t, ("entity_type", "entity_id"),
                    "CAST(entity_type AS TEXT) IN ('BOT','bot') AND entity_id=:slug", "deleted",
                    "Bot-typed entity rows only; same-ID USER/user rows are retained.")
      for t in ("entity_profile_attributes", "entity_profiles")),
    InventorySpec("private_user_facts", "entity_profile_attributes", ("owner_bot_id",), "owner_bot_id=:slug", "deleted",
                  "Facts this bot learned about a person and kept private to itself; shared facts are retained."),
    *(InventorySpec(t, t, ("job_id",), _JOB_PREDICATE, "deleted",
                    "Ownership follows the exact bot's scheduled job, not the child's bot_id or status.", _JOB_DEP)
      for t in ("prompt_occurrences", "prompt_schedules", "job_runs")),
    owned("scheduled_jobs"), scoped("prompt_template_versions"), scoped("prompt_templates"),
    InventorySpec("tool_call_result_payloads", "tool_call_result_payloads", ("tool_call_record_id",),
                  "tool_call_record_id IN (SELECT id FROM tool_call_records WHERE bot_id=:slug)", "deleted",
                  "Legacy payloads selected through owned tool records, not shared content-addressed blobs.",
                  (("tool_call_records", ("id", "bot_id")),)),
    InventorySpec("turn_egress_requests", "turn_egress_requests", ("turn_id",),
                  "turn_id IN (SELECT id FROM turn_logs WHERE bot_id=:slug)", "deleted",
                  "Captured provider request bodies of this bot's turns.", (("turn_logs", ("id", "bot_id")),)),
    owned("tool_call_records"), owned("llm_response_records"), owned("worker_lifecycle_records"), owned("turn_logs"),
    owned("session_resumption_receipts"), owned("companion_person_digests"), owned("companion_moments"),
    owned("companion_moment_cursors"), owned("companion_memory_updates"),
    owned("companion_memory_pauses"), owned("companion_memory_deleted"), owned("bot_dreams"),
    owned("topic_watches", reason="The daily report; its reports and told stories cascade with it."),
    InventorySpec("studio_private_pictures", "media_generations", ("private_bot_id", "asset_id"),
                  "private_bot_id=:slug AND asset_id IS NOT NULL", "deleted",
                  "Studio's entries for this private bot's pictures; what the user made in Studio stays."),
    owned("companion_digests", reason="Digests an older release wrote after a rollback; the table is normally absent."),
    # Content provenance (TASK-3307): the bot's turn records, the lineage
    # edges touching them, and its tool-write decisions.
    InventorySpec("agent_content_lineage", "agent_content_lineage", ("source_id", "target_id"),
                  "source_id IN (SELECT id FROM agent_content_turns WHERE bot_id=:slug) "
                  "OR target_id IN (SELECT id FROM agent_content_turns WHERE bot_id=:slug)", "deleted",
                  "Edges touching this bot's provenance turns.",
                  (("agent_content_turns", ("id", "bot_id")),)),
    owned("agent_content_turns"), owned("agent_content_write_decisions"),
    owned("chat_pending_questions"), owned("computer_access_requests"),
    owned("key_add_requests"),
    owned("bot_workspaces", reason="Its folder and homes in the bots' workspace go with this name."),
    owned("bug_report_drafts", reason="Reports this bot wrote about BawtHub; one that was sent stays with the people it went to."),
    # Spoken-reply audio rows (TASK-3321); their media assets lose their last
    # reference and the media GC collects them after its grace period.
    owned("response_audio"),
)

# A database without one of these can't be purged; the other tables are optional.
REQUIRED = frozenset({
    "messages", "forgotten_messages", "runtime_settings", "entity_profile_attributes",
    "entity_profiles", "prompt_template_versions", "prompt_templates", "tool_call_records", "turn_logs",
})

_RETAINED_REASON = "Not deleted by the existing standalone purge; operational records can survive."
RETAINED = (
    InventorySpec("memory_ownership_activations", "memory_ownership_activations", ("bot_id",),
                  "bot_id=:storage", "retained",
                  "Ownership cutover/receipt survives purge and profile deletion; identity reuse must not disable isolation."),
    owned("bot_profiles", "slug", disposition="retained", reason="Standalone purge retains the definition; session FK pointers may be nulled."),
    owned("bot_portraits", disposition="retained", reason="The portrait is part of the profile, so it stays while the profile does."),
    owned("bot_profile_tags", "bot_slug", disposition="retained", reason="Assignments outlive profiles, including protection/reuse metadata."),
    owned("bot_profile_changes", "bot_slug", disposition="retained", reason="Historical profile-change audit is retained."),
    InventorySpec("shared_job_runs", "job_runs", ("job_id", "bot_id"),
                  "bot_id=:slug AND NOT EXISTS (SELECT 1 FROM scheduled_jobs j WHERE j.id=job_runs.job_id AND j.bot_id=:slug)",
                  "retained", "Shared/other-job provenance is retained, including RUNNING markers; not cancellation proof.", _JOB_DEP),
    InventorySpec("inter_bot_deliveries", "inter_bot_deliveries", ("sender_bot_id", "target_bot_id"),
                  "sender_bot_id=:slug OR target_bot_id=:slug", "retained",
                  "Cross-bot receipts/replay/provenance are retained; no transport cancellation is performed."),
    InventorySpec("nonterminal_deliveries", "inter_bot_deliveries", ("sender_bot_id", "target_bot_id", "status"),
                  "(sender_bot_id=:slug OR target_bot_id=:slug) AND (status IS NULL OR status NOT IN ('DELIVERED','FAILED','CANCELLED'))",
                  "retained", "Overlapping operational subset, not a drain or producer-fence check."),
    owned("new_session_event_outbox", disposition="retained", reason="Published AND pending session-event records are untouched."),
    InventorySpec("pending_session_events", "new_session_event_outbox", ("bot_id", "published_at"),
                  "bot_id=:slug AND published_at IS NULL", "retained",
                  "Overlapping operational subset; existing purge does not acknowledge or drain it."),
    *(owned(t, disposition="retained", reason=_RETAINED_REASON) for t in (
        "turn_changed_files", "tool_approval_requests",
        "working_memory_namespaces", "working_memory_items", "working_memory_changes",
        "working_memory_task_suppressions", "message_route_eligibility", "talk_reply_subscriptions",
        "recall_evidence_ledgers", "notify_log", "ops_resume_notices", "system_events",
        "task_chain_checks", "task_chain_breaks",
        "bot_admin_calls", "commit_authoring_turns", "gate_escalations", "gate_members",
        "guidance_run_receipts", "history_read_cursors", "message_author_backfill_audit",
        "tool_approval_decisions", "utility_usage",
    )),
    owned("approval_approver_fanout", "approver_bot_id", disposition="retained", reason=_RETAINED_REASON),
    owned("bot_slug_aliases", "bot_slug", disposition="retained", reason="An operator's alias refuses the purge; IDs from earlier renames are released with the profile."),
    InventorySpec("bot_renames", "bot_renames", ("old_slug", "new_slug"), "old_slug=:slug OR new_slug=:slug",
                  "retained", "The record of its renames goes only with the profile."),
    owned("playground_artifacts", "sender_bot_id", disposition="retained", reason="Items the bot sent stay in the user's Playground."),
    InventorySpec("playground_revised_items", "playground_artifacts", ("revised_by_bot_id",), "revised_by_bot_id=:slug",
                  "retained", "Items the bot last revised stay in the user's Playground."),
    owned("playground_versions", "author_bot_id", disposition="retained", reason="Earlier versions stay with their Playground item."),
    owned("skill_managed_bots", "bot_slug", disposition="retained", reason=_RETAINED_REASON),
    InventorySpec("schedule_references", "prompt_schedules", ("creator_bot_id", "task_owner_bot_id"),
                  "creator_bot_id=:slug OR task_owner_bot_id=:slug", "retained",
                  "Other bots' schedules this bot created or is linked to; its own schedules are deleted above."),
    InventorySpec("system_event_actor", "system_events", ("actor_id", "actor_type"),
                  "actor_id=:slug AND CAST(actor_type AS TEXT) IN ('bot','BOT','agent')", "retained", _RETAINED_REASON),
    InventorySpec("working_memory_change_actor", "working_memory_changes", ("actor_id", "actor_kind"),
                  "actor_id=:slug AND actor_kind='bot'", "retained", _RETAINED_REASON),
    scoped("skill_assignments", disposition="retained", reason=_RETAINED_REASON),
    scoped("mcp_server_grants", disposition="retained", reason=_RETAINED_REASON),
    owned("message_routes", "selected_bot_id", disposition="retained", reason="Routing receipts are retained; other actor references are not exhaustively counted."),
    owned("ops_jobs", "caller_bot_id", disposition="retained", reason="Operational jobs/provenance are retained, not cancelled."),
    InventorySpec("profile_session_pointer_effects", "bot_profiles", ("last_session_id",),
                  "last_session_id IN (SELECT id FROM sessions WHERE bot_id=:slug)", "retained",
                  "Retained profiles (possibly another bot) can have last_session_id SET NULL by installed FKs.",
                  (("sessions", ("id", "bot_id")),)),
    InventorySpec("tool_turn_pointer_effects", "tool_call_records", ("bot_id", "turn_id"),
                  "(bot_id IS NULL OR bot_id!=:slug) AND turn_id IN (SELECT id FROM turn_logs WHERE bot_id=:slug)", "retained",
                  "Retained tool records can have turn_id SET NULL by installed FKs.",
                  (("turn_logs", ("id", "bot_id")),)),
)

# Leftovers of an earlier bot that a new one with its name must not inherit.
BLOCKS_REUSE = (*DELETED, *(spec for spec in RETAINED if spec.key in {
    "memory_ownership_activations", "working_memory_namespaces", "inter_bot_deliveries"}))

# The combined delete removes the definition and every tag assignment (privacy
# tags included: the data they protected is deleted in the same transaction).
PROFILE_DELETED = {
    "bot_profiles": "The profile itself is deleted in the same transaction as its data.",
    "bot_portraits": "The portrait is deleted with the profile.",
    "bot_slug_aliases": "IDs the bot had before a rename are released.",
    "bot_renames": "The record of its renames is deleted with the profile.",
    "bot_profile_tags": "All tag assignments, including private/no-global-search, are deleted with the data they protected.",
}

# These stores are untouched, but this connection cannot establish exhaustive
# ownership/exclusive bytes or cross-store counts. Unknown never means zero.
UNKNOWN = {
    "bawthub_associations": "External database task/session/turn associations are untouched and not inspected.",
    "object_storage_and_media": "Media and attachments are untouched; their exclusive ownership/physical bytes are unknown. Stored large tool results no other record uses are deleted.",
    "redis_and_bridge_state": "Redis, agent session/run keys, providers and bridge-local files are not inspected or drained.",
    "backups": "Backup copies and historical exports are untouched and not inspected.",
    "indirect_and_unmapped_references": "Indirect approval/gate/audit/working-memory references and future stores are not exhaustively inventoried; no complete erasure claim.",
    "writer_and_fk_readiness": "No writer fence, active-work drain, FK-catalog proof or future execution/atomicity guarantee is provided.",
}

# Raw identities, including profile-less owners, not partition bot_id values.
OWNER_SOURCES = (
    ("bot_profiles", ("slug",), "slug", "1=1"),
    ("bot_profile_tags", ("bot_slug",), "bot_slug", "1=1"),
    ("runtime_settings", ("scope_type", "scope_id"), "scope_id", "scope_type='bot'"),
    ("sessions", ("bot_id",), "bot_id", "1=1"),
    ("entity_profiles", ("entity_type", "entity_id"), "entity_id", "CAST(entity_type AS TEXT) IN ('BOT','bot')"),
)
