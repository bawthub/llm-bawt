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
    "grace_days": 7,
    "dry_run": false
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

The occurrence claim commits `parameters` plus `interval_minutes` in the RUNNING
JobRun before execution begins, and the run uses that snapshot even if the job
is edited meanwhile. Invalid configuration is recorded as a `configuration_error`
snapshot and fails the run.

## Options per job

A saved value wins over the shared setting, which wins over the default. Reading a job or
patching something else never writes inherited defaults into storage. A blank `model`
inherits the shared maintenance model and its fallback policy; choosing one disables
fallback.

| Job | Options (defaults) |
| --- | --- |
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
