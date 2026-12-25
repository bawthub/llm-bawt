# Background Scheduler

`llm-bawt` runs a DB-backed scheduler inside the FastAPI service process. The
implementation lives in [src/llm_bawt/service/scheduler.py](../src/llm_bawt/service/scheduler.py)
and the API surface is in
[src/llm_bawt/service/routes/jobs.py](../src/llm_bawt/service/routes/jobs.py).

## How it works

- Jobs are rows in `scheduled_jobs`; each run is a row in `job_runs`. The database
  migrations own both tables.
- `init_default_jobs()` adds each built-in job once, when its row doesn't exist.
  After that the saved row decides whether and how often it runs.
- `JobScheduler` wakes every `SCHEDULER_CHECK_INTERVAL_SECONDS` seconds
  (default `30`) and executes rows whose `next_run_at` is due or `NULL`.
- Wildcard jobs with `bot_id="*"` are expanded at runtime so newly-created bots
  are picked up automatically.

## Built-in jobs

| Job type | Scope | Runs | What it does |
|---|---|---|---|
| `history_summarization` | every bot | every 30 min | Summarizes older messages |
| `profile_maintenance` | every bot | every 60 min | Rebuilds user profile summaries |
| `playground_expiry` | system | every 5 min | Deletes Playground items that have been in Trash too long, and retries failed file deletes |
| `media_gc` | system | daily, 04:00 UTC | Deletes media files nothing refers to |
| `tool_result_gc` | system | daily, 04:30 UTC | Deletes old saved tool results |
| `thread_auto_archive` | system | daily, 05:00 UTC, **off** | Archives threads nobody has used for a while |
| `harness_version_check` | system | daily, 13:00 UTC | Looks for newer agent harness versions and keeps one upgrade task open |
| `idle_context_reset` | every bot | every 5 min, **off** | Starts a fresh session for idle bots with a large context |

"Off" jobs do nothing until someone turns them on. Two more job types have no
built-in row: `guidance_run` drafts guidance from one person's history with one bot,
and `send_prompt` is a scheduled message or wake-up
([PROMPT_SCHEDULING.md](PROMPT_SCHEDULING.md)).

## Activity gating

The scheduler skips work when there is nothing new to process. Current
examples:

- `history_summarization` skips unless there are unsummarized sessions or new messages.
- `profile_maintenance` skips unless profile attributes changed.
- `media_gc` always runs when due.

Skipped runs are still written to `job_runs` with `status="skipped"`.

## API

```bash
# List scheduled jobs
curl -s http://localhost:8642/v1/jobs | jq

# Trigger a job immediately
curl -s -X POST http://localhost:8642/v1/jobs/profile_maintenance/trigger | jq

# Inspect recent runs
curl -s 'http://localhost:8642/v1/jobs/runs?job_type=media_gc&include_result=true&limit=5' | jq
```

## Relevant config

Defined in [src/llm_bawt/utils/config.py](../src/llm_bawt/utils/config.py):

- `SCHEDULER_ENABLED`
- `SCHEDULER_CHECK_INTERVAL_SECONDS`
- `PROFILE_MAINTENANCE_INTERVAL_MINUTES`
- `HISTORY_SUMMARIZATION_INTERVAL_MINUTES`

Each job's own interval and parameters (for example the media grace period, `grace_days`) are saved on its row and edited there, in the app or with `PATCH /v1/jobs/{id}`.

## Media GC result shape

The `media_gc` job writes a JSON result payload similar to:

```json
{
  "orphan_count": 17,
  "deleted_count": 17,
  "freed_bytes": 8421120,
  "dry_run": false,
  "scanned_tables": 22,
  "errors": []
}
```
