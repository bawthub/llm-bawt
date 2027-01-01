# Schema migrations (Alembic)

Status: **the migrations own every shared table (TASK-3977).** The newest file in
`versions/` is the head.
`0001_baseline` performs no DDL. `0002_ops_store` owns the ops store family
(`ops_operations`, `ops_jobs`, `ops_operation_revisions`, `ops_bell_outbox`,
`ops_release_runs`, `ops_release_events`, `quiesce_run_sightings`, `ops_host_access`).
`0003_working_memory` owns the working memory family (`working_memory_namespaces`,
`working_memory_items`, `working_memory_task_suppressions`,
`working_memory_task_purge_audit`, `working_memory_changes`); it has no data transitions.
`0004_gates` owns the gate family (`system_gates`, `gate_members`, `gate_escalations`,
`ops_resume_notices`) and drops the retired `gate_members` control-pump columns
where they still exist.
`0005_playground`, `0007_playground_revisions` and `0013_playground_versions` to
`0015_playground_approved` own `playground_artifacts`, `playground_retired_blobs` and
`playground_versions`; they have no data transitions.
`0006_utility_usage` and `0016_utility_usage_cost` own `utility_usage`.
`0009_drop_gate_custody_columns` drops the retired gate-custody and spawn-hold
`ops_jobs` columns and the gate-attempt index (TASK-2879).
`0010_drop_old_memory` removes the retired long-term memory system's tables, jobs,
settings, prompts and extraction-only columns (TASK-2875).
`0018_schema_contracts` adds the one-row-per-family version table the ops reconciler
reads (see "Changing an ops or gate table").
`0019_media_asset_last_used` adds `media_assets.last_used_at` to databases that already have the table.
`0020_turn_logs` owns the turn log family (`turn_logs`, `tool_call_records`,
`tool_call_result_payloads`, `llm_response_records`, `worker_lifecycle_records`,
`turn_changed_files`, `turn_diff_payloads`, `turn_egress_requests`, `session_resumption_receipts`).
`0021_sessions` owns `sessions` and `new_session_event_outbox`. Where the index that
allows one active session per bot and person is missing or broken, it archives all but
the newest active session of each pair and builds the index.
`0022_messages` owns `messages`, `forgotten_messages`, `memory_ownership_activations`, the
`vector` and `pg_trgm` extensions, and the stored search column with its functions, trigger
and index. Where message search is missing or broken, it re-indexes every message.
`0023_companion_memory` owns `companion_moments`. It drops `companion_digests`, whose digests mixed people.
It also made `companion_moment_cursors` and `companion_person_digests`, which nothing uses since v0.1.226. v0.1.222 creates that table again after a rollback. Moments from then are given to the person who was talking.
`0024_approvals` owns `tool_approval_policies`, `tool_approval_policy_revisions`,
`tool_approval_requests`, `tool_approval_decisions` and `approval_approver_fanout`. Where the
check on pending MCP requests is missing, it closes the ones nothing could carry out, then adds it.
`0025_media` owns `media_assets`, `media_generations`, `response_audio`, `gpu_handoff_state`,
`gpu_handoff_plans`, `gpu_handoff_video_jobs`, `gpu_handoff_resolved_video_jobs` and
`gpu_video_calibrations`; it has no data transitions.
`0026_profiles` owns `entity_profiles`, `entity_profile_attributes` and `runtime_settings`, and
adds the "System" author that scheduled actions are shown under.
`0027_bots` owns the bot tables, `0028_model_catalog` the model catalog and the bots' link to it, and
`0029_deliveries` the messages between bots and their events.
`0030_recreate_operation_names` renames the `reconcile-*-config` operations to `recreate-*`
and deletes the retired service plan operation; it changes no tables.
`0031_drop_task_chain_holds` drops `task_chain_holds`, which only the removed host test queue used.
`0032_bot_dreams` adds `bot_dreams`, the dreams companion bots have while the user is away.
`0033_scheduler` owns `scheduled_jobs`, `job_runs`, `prompt_schedules` and `prompt_occurrences`. When it
adds `creator_bot_id` it fills in who set the older wake-ups, and it clears the next run time that paused
schedules of early releases kept. A new `JobType` needs a revision that adds its label,
and a release that doesn't know the type can't read any job while such a row exists, so its rows may only be
seeded one release after the type ships.
`0034_turn_side_tables` owns the small tables a turn uses beside its messages: `message_routes`,
`message_route_eligibility`, `bridge_run_accepts`, `chat_pending_questions`, `talk_reply_subscriptions`,
`recall_evidence_ledgers`, `history_read_cursors`, `guidance_proposals` and `guidance_run_receipts`.
`0035_ops_catalog_proposals` owns the table of the same name.
`0037_small_stores` owns the event, content provenance, prompt, app secret, phone notice and home audio tables.
`0038_api_balances` owns `api_balances` and `api_balance_ledger`. An install from before the ledger gets it
filled from its turn logs, and a balance kept in the `anthropic_api_balance_anchor` setting moves over.
`0039_remaining_stores` owns the chain check, commit receipt, bot admin call, skill, MCP server, install mail and vault import tables.
`0040_drop_dreams_job` deletes the scheduled job dreams had before v0.1.223, which v0.1.222 could not read.
`0041_reminder_for_user` adds `prompt_schedules.for_user` and `prompt_occurrences.user_alert`.
`0042_first_run` owns `computer_access`, `topic_watches`, `topic_reports` and `topic_stories`.
`0043_bot_portraits` adds `bot_portraits`, the picture a bot makes selfies from, and `media_assets.private_bot_id`.
`0044_finish_drops` retries the index and column drops `0020` and `0037` skip while their table is busy, and
clears quota fallbacks whose endpoint is gone.
`0045_memory_update` owns `companion_memory_updates`, one row per stretch of conversation a bot's nightly memory
update went over, and the columns on `companion_moments` that keep the user's edits, old wordings and retirements.
It also gives every scope that had `companion_memory` on the new `companion_style` setting.
`0046_studio_links` lets a `media_generations` row point at a picture a bot made, and links the ones made before.
`0047_missed_dismissed` adds `prompt_occurrences.missed_dismissed_at`.
`0048_gate_stopped_user` owns `user_stop_hold_owners`, whose turn a queue hold is from.
`0050_media_models` owns `media_models`, the picture and video models in the library and each kind's default.
`0053_drop_release_runs` does nothing any more; `ops_release_runs` and `ops_release_events` are unused and stay until a later release.
`0054_memory_leftovers` deletes the profile maintenance job with its runs, prompt and interval setting.
`0055_any_report_topic` widens the topic columns of `topic_watches` and `topic_reports`, so a report can be about typed words.
`0056_open_tools_index` adds the index on tool calls still open, which the startup recovery check looks for.
`0057_unshown_stories` adds `topic_stories.unshown`, the stories a report had no room for.
`0058_going_back` puts right a database that ran 0053 and 0054 before they shipped.
`0059_one_claude_size` moves bots off the "1M" twin of a plain Claude model and keeps their compact size.
`0061_api_balance_credits` adds `api_balances.credits`, the grants behind one API balance and when each ends.
`0062_bot_renames` owns `bot_renames`, the queue of bot ID changes, and adds `bot_slug_aliases.renamed_from`.
`0063_key_add_requests` owns the table of the same name.
`0064_turn_usage_summary` adds `turn_logs.usage_summary`, the few numbers usage reports read, and the trigger that fills it.
`0065_told_replies` adds `tells_message_id` to `messages` and `forgotten_messages`: which reply a line Narrator said on a call tells.
`0066_portrait_undo` adds `previous_image` and `previous_sha256` to `bot_portraits`: the portrait a new one replaced, for undo.
`0067_version_check_off` changes one `scheduled_jobs` row, no schema: the daily agent tool version check goes off unless it names a bot to give the upgrade to.
`0068_usage_summary_switch` adds `route_switch` to the fields `turn_usage_summary()` keeps: a turn's split between two accounts.
`0069_lines_not_by_the_bot` changes stored authors, no schema: old reset and compact receipts and failure notes are BawtHub's and what OpenAI's voice said on a call is its own, where that is certain.
`0070_report_turns` adds `attempt`, `delivery_id`, `turn_id`, `sources` and `gathered` to `topic_reports`, allows `failed` there, and drops `topic_watches.claimed_until`: a report is the bot's own turn.
`0071_joined_messages` adds `joined_message_ids` to `messages` and `forgotten_messages`: the user's later messages that were added to one still waiting.
`0072_secret_purpose` adds `purpose`, `asked_by` and `added_by` to `bawthub_auth_secrets`: what a bot secret is for and who it came from.
`0073_playground_approvers` adds `approval_log` to `playground_artifacts`: who approved each revision, and when.
`0074_playground_saves` owns the table of the same name: what a Playground page saves for itself, one row per page.
`0075_drop_test_run_pin` drops `ops_jobs.test_run_pin_json`, which nothing reads since v0.1.232. `0008_test_run_pin`, which added it, does nothing any more.
`0076_bot_workspaces` owns `bot_workspaces`, the name each bot's files go by in the bots' workspace, and `deleted_workspaces`, the names whose files are to be deleted. Bots that existed before it keep their ID as the name.
`0077_no_tools_recorded` adds `turn_logs.no_tools_recorded`: true on an agent's finished reply that has no recorded tool call.
Older turns keep NULL, which reports unpack from the full record.
`0078_bug_reports` adds `bugs` and `bug_reports`: reports people sent about BawtHub, on the install that reviews them.
`0079_bug_report_drafts` adds `bug_report_drafts`: reports a bot here wrote, waiting for its user to send or refuse, and what became of the sent ones.
`0080_media_asset_shared` adds `media_assets.shared_by`: everyone besides the owner who uploaded the same bytes, and when they last did.
`0081_helper_pcs` adds `ops_helper_pcs`: other computers that take test runs, what each may run, and what the ops service last saw of them.

`0082_drop_idle_context_reset` deletes the idle context reset job with its runs and the three `agent_context_*` settings. Where that job was on, it turns on "Start fresh when the prompt cache expires".
Nothing creates or alters a shared table at runtime, with two exceptions. The app creates each bot's message
partitions when that bot first writes. And `skills/store.py` swaps the mode check on a `skill_assignments` table
v0.1.87 made, together with its rows, because converting them needs the skill catalog and the bot list.
Stores still write the rows they ship once per process, guarded by `utils/schema.SchemaBootstrapGuard`.

## Startup behavior

The app, its MCP server and the ops service upgrade the database before they use it,
under the runtime schema advisory lock; whichever starts later finds the work done. The revision is recorded in `schema_revision`:

- **No revision:** a fresh database, or an install built by an older release's runtime
  code. Every revision runs from `0001_baseline` up. Each must be a no-op where its
  tables already exist.
- **Known revision:** upgraded to head.
  The ops store's current-revision repair still runs every start.
- **Newer** (numbered past this source's head): the process logs a warning and runs on
  the database as it is. This is an install rolled back to its previous release, or an
  older ops image. **So a migration must leave the previous release working:** add
  first, and drop only what the previous release no longer reads or writes.
- **Invalid** (empty table, several rows, an unrecognizable revision): everything
  refuses rather than guess.

A failed upgrade rolls back together with the lock, and the process does not serve.
One whose table is locked, usually by a running backup, is tried again for up to 4 minutes first.

The table isn't Alembic's default `alembic_version` because releases up to v0.1.222
refuse to start on a revision they don't know in that table. An install whose update
fails goes back to such a release; without the table it runs as it always did. A
database that still has `alembic_version` gets it renamed at the next start.
`make migrate` runs this same upgrade by hand. Don't run `alembic upgrade` directly: it
skips the rename and the lock.

Not covered yet:
- **Parity.** `target_metadata` is None, so autogenerate is off. The SQLModel
  metadata covers only part of the schema; diffing it would propose dropping real tables.

## Where schema changes go

Every new table, column, index, constraint, trigger or function is an Alembic
revision. `tests/test_schema_ddl_ratchet.py` counts the runtime DDL still left in
`src/` and fails when any file gains some.

## Changing an ops or gate table

An update that fails puts the previous release back on the migrated database, so that
release's ops service must be able to work there. Remove a table or column in two
releases: first stop using it, then drop it. Then update the fingerprint in
`tests/test_ops_schema_version_pg.py`, which fails until you do.

Raising the number in `migrations/ops_schema_version` stops the previous release's
reconciler, so a failed update can't go back. It also refuses a source restart onto
that commit until the ops images are repinned. Raise it only where an older ops
service would do damage.

## Baseline schema reference

`baseline_schema.sql` is a schema-only `pg_dump` of the runtime-bootstrapped schema
at master 9dfbd3c9. It is documentation, not a restore recipe. Regenerate it with
`make migrate-schema-snapshot`.

- **Kept:** the extensions (`vector`, `pg_trgm`), all ordinary tables, the
  partitioned parents (`messages`, `memories`, `forgotten_messages`) with their
  `PARTITION BY LIST (bot_id)` keys, and the constraints, functions, triggers and
  indexes defined on those tables.
- **Excluded:** per-bot child partitions (`messages_p_*`, `memories_p_*`,
  `forgotten_messages_p_*`). The runtime creates these per bot, so their
  child-local indexes and cloned triggers are not listed. Also excluded is
  `task2061_auto_title_backup`, a one-off backup table left over from one
  deployment. It is not product schema.
- **Normalized:** `\restrict`/`\unrestrict` tokens and the `-- Dumped from/by`
  version header are stripped, so snapshots compare cleanly. So is
  `SET transaction_timeout`, which pg_dump 17 emits and a PostgreSQL 16
  server rejects.
