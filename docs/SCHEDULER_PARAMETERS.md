# Scheduled job parameters

Each maintenance job's own options live in its `scheduled_jobs` row. The models in
`src/llm_bawt/service/job_parameters.py` (`JobParameterRegistry`) validate them and supply
the JSON Schema the editor is drawn from. What each job does is in
[BACKGROUND_SCHEDULER.md](BACKGROUND_SCHEDULER.md).

## API and UI

`GET /v1/jobs` adds these fields to each job:

- `parameter_schema`: JSON Schema describing supported parameters, defaults,
  labels, bounds and help; null for a job without options.
- `parameters`: validated effective values, including defaults; null for a
  job without options or with invalid configuration.
- `configuration_error`: validation error when a registered job's stored
  configuration is invalid. Invalid values never silently fall back at execution.
- `stored_parameters`: unvalidated registered fields exposed only when configuration
  is invalid, so individual repairs preserve the other stored values. These are
  not effective policy; unknown fields remain in storage, not in this editor.

`PATCH /v1/jobs/{job_id}` accepts any subset of:

```json
{
  "enabled": true,
  "interval_minutes": 5,
  "parameters": {
    "resident_tokens_gt": 100000,
    "idle_minutes_gt": 15,
    "protected_bot_ids": []
  }
}
```

Updates lock the job row and commit together. Parameters merge with stored values
and are validated before commit. Omitted parameters inherit their documented
defaults. Common patch fields reject explicit null; unknown fields,
booleans-as-integers and numeric strings are rejected. Legacy null optional
model/path/assignee/package values retain their inherited meaning. Cadence is
an integer from 1 through 525600 minutes. Enabling a paused
job or changing its interval schedules the next occurrence one interval after
save. Parameter-only changes do not alter the next-run timestamp. Disabling does
not cancel an in-flight run. Prompt schedules are excluded: their separate
owner-scoped API remains authoritative.

Settings → Automation exposes effective values and a schema-driven editor with
Save/Cancel, validation and save feedback. Invalid configuration never implies
repair: pausing or changing cadence submits only that common-setting change.
Only edited parameter fields are submitted, and default previews are never
silently saved. A job without options shows only cadence and enablement.
Run history requests `include_result=true` and can display the policy snapshot.

## Idle Context Reset

| Parameter | Default | Accepted values | Meaning |
|---|---:|---|---|
| `resident_tokens_gt` | 100000 | integer 1–2000000 | Resident context must be strictly greater |
| `idle_minutes_gt` | 15 | integer 1–10080 | Completion must be strictly more than this many minutes ago |
| `protected_bot_ids` | [] | array of nonempty bot IDs | Additional exclusions; private and inactive bots are always excluded |
| `continuity` | `configured` | `configured`, `inline+summaries`, `inline`, `summaries`, `none` | What the new session carries |
| `reset_when_prompt_stale` | false | boolean | Also reset an idle session whose pinned system prompt is out of date, at any context size |
| `prompt_stale_settle_minutes` | 10 | integer 0–1440 | Wait this long after the prompt last changed, so a burst of edits costs one reset |

### Continuity

`configured` ("Use bot setting") keeps the established behavior: each reset
follows the bot's own `history_scope`. Any other value is one of the canonical
`history_scope` values (`setting_definitions.HISTORY_SCOPES`) and replaces the
bot's scope for this job's resets only; it never writes the bot's setting.

| Value | UI label | Seed | Pre-seed summary of outgoing thread |
|---|---|---|---|
| `inline+summaries` | Messages + summaries | recent messages + summaries | yes |
| `inline` | Messages only | recent messages | no (would starve the raw seed) |
| `summaries` | Summaries only | summaries | yes |
| `none` | Nothing (clean start) | empty | no; the background summarization job still archives it later |

The scope rides only the persisted `new_session_intent.scheduler_parameters`
snapshot. At `/new` preparation `NewSessionExecution.scheduled_history_scope`
reads it from the delivery's own durable metadata, never from request fields.
`prepare_agent` resolves one concrete scope per configured `/new` (the override,
else the bot setting, read once via `memory.history.effective_history_scope`) and
hands that same value to `_maybe_summarize_on_new`, `maybe_build_session_seed`,
`build_context_seed` and the session continuity receipt, so a concurrent
bot-setting edit cannot split them. Only `NewSessionLifecycle` stamps
`new_session_intent`: public `POST /v1/inter-bot-deliveries` rejects caller
metadata carrying that key (422). Ordinary chat `/new`, bot-delivery and API
resets never carry an override. Scheduled
resets already admit only `claude-code` bots, so Codex needs no separate rule.
Older persisted intents without `continuity` decode as `configured`.

The scheduler snapshots saved configuration while claiming the occurrence. The
same validated, immutable policy is used by candidate filtering, submission,
and durable claim-time rechecks. New intents persist this policy; older intents
without it retain historical defaults. An edit affects future sweeps, not an
already admitted reset. The stable job/session/measurement idempotency key is
unchanged: another sweep with edited settings attaches to the original delivery
and retains its original claim-time snapshot rather than performing another reset.
The occurrence claim commits `parameters` plus `interval_minutes` in the RUNNING
JobRun before execution begins. Failed sweeps retain that snapshot, even if the
job configuration changes during execution. Invalid configuration is recorded
as a `configuration_error` snapshot and fails without running the reset.

Busy checks, session/measurement fences, provider evidence and receipt validation
remain mandatory.

## Other maintenance jobs

A saved value wins over the shared setting, which wins over the default. Reading a job or
patching something else never writes inherited defaults into storage. A blank `model`
inherits the shared maintenance model and its fallback policy; choosing one disables
fallback.

| Job | Options (defaults) |
| --- | --- |
| Profile maintenance | `entity_id` and `entity_type` (user/user), `dry_run` (false), `model` |
| History summarization | `user_id` (system), `model`, `use_heuristic_fallback` (true), `max_tokens_per_chunk` (4000; zero or less never splits). `session_gap_seconds`, `min_messages_per_session`, `protected_recent_turns` and `trigger_tokens` inherit the shared summarization settings; a zero trigger uses the model's context budget. |
| Media GC | `grace_days` (7), `dry_run` (false) |
| Tool-result GC | `retention_days` (14), `dry_run` (false) |
| Harness version check | `constraints_path` (the installed pins), `packages` (the installed list), `agent_bot_id` (none), `priority` (MEDIUM) |
| Thread auto-archive | `days` (30; 0 turns the sweep off) |
| Guidance run | `user_id` (blank never runs), `max_evidence` (200) |
| Playground expiry | none of its own; trash retention is the setting the Playground page uses |

The system-wide jobs also take `user_id` (system). It is a routing identity, not a filter
on what the job covers.

Manual summarization and `/new` use the shared summarization settings, not this job's.
