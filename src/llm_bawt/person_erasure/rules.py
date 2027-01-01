"""What belongs to a person, by table: the one list "Delete my account" reads (TASK-4766).

Three kinds of row name a person:

* their own data, which is deleted (every table with a ``user_id`` or
  ``owner_user_id`` column, unless it is listed below);
* rows found through their chats, turns and schedules (``LINKED``);
* records that explain changes to the server (``KEPT``): the row stays, and the
  person's id and every free-text field on it is replaced.

Columns are read from the live schema, so a new table with a person column is
deleted from without an edit here. A column that only looks like one is listed in
``NOT_A_PERSON``; the schema test fails on a look-alike nobody has classified.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

# Replaces a deleted person's id on the records that stay.
GONE = "deleted-user"

OWNER_COLUMNS = ("user_id", "owner_user_id")
# An id that names a person only when its type column says so.
TYPED_COLUMNS = {
    "entity_id": "entity_type",
    "scope_id": "scope_type",
    "author_entity_id": "author_entity_type",
}

_SESSIONS = "SELECT id FROM sessions WHERE user_id = :user"
_TURNS = "SELECT id FROM turn_logs WHERE user_id = :user"
_CALLS = f"SELECT id FROM tool_call_records WHERE user_id = :user OR turn_id IN ({_TURNS})"
# Deleted with its stored result, after the commit (``erase.py``).
_NOT_STORED = "result_blob_key IS NULL"
_PROVENANCE = "SELECT id FROM agent_content_turns WHERE user_id = :user"


@dataclass(frozen=True)
class Linked:
    """Rows found through the person's own rows, so they go first, in this order."""

    table: str
    predicate: str
    needs: tuple[str, ...]


# ``:jobs`` holds the ids of the person's schedules, read before any row goes.
LINKED = (
    Linked("tool_call_result_payloads", f"tool_call_record_id IN ({_CALLS})", ("tool_call_records", "turn_logs")),
    Linked("turn_egress_requests", f"turn_id IN ({_TURNS})", ("turn_logs",)),
    Linked("agent_content_lineage", f"source_id IN ({_PROVENANCE}) OR target_id IN ({_PROVENANCE})",
           ("agent_content_turns",)),
    Linked("inter_bot_deliveries", f"turn_id IN ({_TURNS}) OR sender_turn_id IN ({_TURNS})", ("turn_logs",)),
    Linked("messages", f"session_id IN ({_SESSIONS})", ("sessions",)),
    Linked("forgotten_messages", f"session_id IN ({_SESSIONS})", ("sessions",)),
    Linked("prompt_occurrences", "job_id = ANY(:jobs)", ()),
    Linked("prompt_schedules", "job_id = ANY(:jobs)", ()),
    Linked("job_runs", "job_id = ANY(:jobs)", ()),
    Linked("scheduled_jobs", "id = ANY(:jobs)", ()),
    # What a bot said on their speakers; the person is inside the request.
    Linked("home_audio_jobs", "CAST(payload AS jsonb)->>'user_id' = :user", ()),
    # What their bots learned they prefer.
    *(Linked(table, "key = 'guidance.preferences.' || :user", ())
      for table in ("prompt_templates", "prompt_template_versions")),
    Linked("tool_call_records", f"(user_id = :user OR turn_id IN ({_TURNS})) AND {_NOT_STORED}", ("turn_logs",)),
    *(Linked(table, f"turn_id IN ({_TURNS})", ("turn_logs",))
      for table in ("llm_response_records", "worker_lifecycle_records", "turn_changed_files")),
)
# Other rows are found through these, so they go after everything else.
LAST = ("sessions", "turn_logs")

_ME = ":gone"


def _names(column: str) -> str:
    """Whether an audit column names the person. They hold more than the bare id:
    ``user:alex``, ``alex:outside:<why>``, ``<bot>:alex-request``, ``<bot> (Alex agreed)``.
    ``bot:alex`` is a bot, and ``alex-b`` and ``alex@example.com`` are other people."""
    user = r"regexp_replace(CAST(:user AS text), '([^A-Za-z0-9_])', '\\\1', 'g')"
    return (f"({column} ~* ('(?<![a-z0-9_@.-])' || {user} || '(-request)?(?![a-z0-9_@-]|[.][a-z0-9])') "
            f"AND {column} NOT LIKE 'bot:%')")


def _any(*columns: str) -> str:
    return " OR ".join(_names(c) for c in columns)


def _actor(*columns: str) -> dict[str, str]:
    return {c: f"CASE WHEN {_names(c)} THEN :gone ELSE {c} END" for c in columns}


def _by(table: str, *columns: str, where: str = "", **changes: str) -> Kept:
    """A record that only says who made it or changed it."""
    return Kept(table, " OR ".join(filter(None, (_any(*columns), where))), {**_actor(*columns), **changes}, columns)


def _quoted(column: str) -> str:
    """The person's id inside stored JSON text, as a whole string value."""
    return f"replace({column}, to_json(CAST(:user AS text))::text, to_json(CAST(:gone AS text))::text)"


@dataclass(frozen=True)
class Kept:
    """A record that stays without the person: which rows, and what each column becomes."""

    table: str
    predicate: str
    changes: dict[str, str]
    # Every person column of the table that ``changes`` or ``predicate`` accounts for.
    columns: tuple[str, ...]


# Who signed in to a shared tool, or ran a check. By key: a bot can have the same name.
_SETTING = "'\"{key}\": ' || to_json(CAST({who} AS text))::text"
_IN_SETTING = {k: _SETTING.format(key=k, who=":user") for k in ("owner", "user_id")}
_SNAPSHOT = "position(to_json(CAST(:user AS text))::text IN snapshot_json) > 0"
# Their own change goes blank; somebody else's only loses their name. What is in use today is
# a setting of the server, in a table of its own, and stays.
_HISTORY = f"CASE WHEN {_names('actor')} THEN '{{}}' ELSE {_quoted('snapshot_json')} END"

KEPT = (
    Kept("tool_approval_requests", f"user_id = :user OR {_any('resolved_by')}", {
        **_actor("user_id", "resolved_by"),
        "tool_arguments_json": "'{}'", "grant_key": "''", "subject": "''", "prompt": "''", "resolution_message": "''",
        "caller_context_json": "NULL", "result_json": "NULL", "operations_snapshot_json": "NULL",
        "execution_error": "NULL", "continuation_last_error": "NULL", "grant_error": "NULL", "session_key": "NULL",
    }, ("user_id", "resolved_by")),
    Kept("tool_approval_decisions", "user_id = :user",
         {"user_id": _ME, "subject": "''", "policy_snapshot_json": "NULL", "session_key": "NULL"}, ("user_id",)),
    Kept("ops_jobs", f"caller_user_id = :user OR {_any('caller_actor')}", {
        **_actor("caller_user_id", "caller_actor"),
        "args_json": "'{}'", "display_args_json": "'{}'", "idempotency_key": ":gone || ':' || id",
        **{c: "NULL" for c in ("output_tail", "error_text", "request_payload_json", "invocation_snapshot_json",
                               "receipt_callback_json", "progress_json", "sequence_json", "caller_session_key")},
    }, ("caller_user_id", "caller_actor")),
    Kept("bot_admin_calls", "user_id = :user",
         {"user_id": _ME, "path": "CASE WHEN position(:user IN path) > 0 THEN '' ELSE path END"}, ("user_id",)),
    Kept("system_events", "actor_id = :user AND actor_type = 'user' AND user_id IS DISTINCT FROM :user",
         {"actor_id": _ME, "summary": "'Changed by someone whose account is deleted'", "payload": "'{}'",
          "event_key": ":gone || ':' || id"}, ("actor_id",)),
    _by("tool_approval_policies", "created_by", "updated_by"),
    _by("tool_approval_policy_revisions", "actor", where=_SNAPSHOT, snapshot_json=_HISTORY),
    _by("ops_operations", "created_by", "updated_by"),
    _by("ops_operation_revisions", "actor", where=_SNAPSHOT, snapshot_json=_HISTORY),
    _by("ops_catalog_proposals", "decided_by"),
    _by("ops_host_access", "created_by", label=":gone || ' ' || id"),
    _by("ops_helper_pcs", "created_by", name=":gone || ' ' || id"),
    _by("bot_profile_changes", "changed_by", change_note="NULL", changes="'{}'"),
    _by("bot_profile_tags", "assigned_by"),
    _by("bot_renames", "requested_by"),
    _by("computer_access", "changed_by"),
    _by("prompt_templates", "updated_by"),
    _by("prompt_template_versions", "created_by", change_note="NULL", body="''"),
    # Whoever this names is told when the server needs signing in again; nobody named means everyone is.
    Kept("mcp_servers", _any("updated_by"), {"updated_by": "NULL"}, ("updated_by",)),
    _by("mcp_server_grants", "updated_by"),
    _by("skill_assignments", "updated_by"),
    _by("skill_sources", "updated_by"),
    _by("bawthub_auth_secrets", "asked_by", "added_by"),
    _by("memory_ownership_activations", "owner_user_id", "actor_id"),
    _by("gate_escalations", "actor", subject="''"),
    _by("system_gates", "owner_id", reason="NULL"),
    _by("gpu_handoff_resolved_video_jobs", "reviewed_by"),
    Kept("runtime_settings", "scope_type <> 'user' AND ("
         + " OR ".join(f"position({named} IN value_json) > 0" for named in _IN_SETTING.values()) + ")",
         {"value_json": "replace(replace(value_json, {owner}, {owner_gone}), {user_id}, {user_id_gone})".format(
             **_IN_SETTING, owner_gone=_SETTING.format(key="owner", who=":gone"),
             user_id_gone=_SETTING.format(key="user_id", who=":gone"))}, ()),
    # Somebody else's file that they uploaded too.
    Kept("media_assets", "shared_by -> CAST(:user AS text) IS NOT NULL",
         {"shared_by": "NULLIF(shared_by - CAST(:user AS text), '{}')"}, ("shared_by",)),
    Kept("gpu_handoff_state", "offer_user = :user", {"offer_user": "NULL"}, ("offer_user",)),
)

# Look-alikes that never hold a person's id, or that go with a row deleted above.
NOT_A_PERSON = frozenset({
    # Bots.
    "entity_profile_attributes.owner_bot_id", "inter_bot_deliveries.sender_bot_id",
    "guidance_proposals.proposed_by", "ops_catalog_proposals.proposed_by", "playground_artifacts.sender_bot_id",
    "playground_versions.author_bot_id", "prompt_schedules.task_owner_bot_id",
    # Worker leases, ids of other rows, flags and settings.
    "gpu_handoff_resolved_video_jobs.owner_generation", "gpu_handoff_state.owner", "home_audio_lane.owner",
    "inter_bot_deliveries.claim_owner", "inter_bot_deliveries.sender_turn_id", "inter_bot_deliveries.user_message_id",
    "ops_operations.quiesce_scope_json", "ops_operations.run_as_user", "ops_host_access.login_user",
    "system_gates.admit_user", "system_gates.allow_actors", "system_gates.owner_kind", "system_gates.scope",
    "task_chain_breaks.owner_delivery_id", "tool_approval_policies.backend_scope",
    "tool_approval_requests.continuation_owner", "turn_logs.follower_owner", "turn_changed_files.identity_status",
    "message_routes.scope", "turn_logs.fallback_digest_claimed_by",
    # Only ever "person", "user", "bot" or "model".
    "bugs.junk_by", "companion_moments.retired_by",
    # Another install, not a person.
    "bug_reports.sender",
    # On rows deleted whole because another column names the person.
    "companion_moments.user_edited", "guidance_proposals.decided_by", "message_routes.actor_entity_id",
    "message_routes.actor_entity_type", "prompt_occurrences.user_alert", "prompt_schedules.for_user",
    "turn_logs.user_prompt", "working_memory_changes.actor_id", "working_memory_changes.actor_kind",
    "system_events.actor_type",
})
LOOKALIKE = re.compile(
    r"(^|_)(user|owner|entity|author|actor|person|sender|scope|account_holder)(_|$)"
    r"|_by$")


def kept_columns() -> set[str]:
    return {f"{rule.table}.{column}" for rule in KEPT for column in rule.columns}


def deleted_predicates(table: str, columns: set[str]) -> dict[str, str]:
    """``{column: predicate}`` for the rows of ``table`` that are the person's own."""
    out = {}
    for column in sorted(columns):
        name = f"{table}.{column}"
        if name in NOT_A_PERSON or name in kept_columns():
            continue
        if column in OWNER_COLUMNS:
            out[column] = f'"{column}" = :user'
        elif column in TYPED_COLUMNS and TYPED_COLUMNS[column] in columns:
            out[column] = (f'"{column}" = :user AND CAST("{TYPED_COLUMNS[column]}" AS TEXT) IN (\'user\', \'USER\')')
    return out


def unclassified(schema: dict[str, set[str]]) -> list[str]:
    """Columns that look like a person and that no rule covers."""
    kept, types = kept_columns(), set(TYPED_COLUMNS.values())
    missing = []
    for table, columns in schema.items():
        mine = deleted_predicates(table, columns)
        for column in columns:
            name = f"{table}.{column}"
            if not LOOKALIKE.search(column) or column in mine or column in types or name in kept | NOT_A_PERSON:
                continue
            missing.append(name)
    return sorted(missing)
