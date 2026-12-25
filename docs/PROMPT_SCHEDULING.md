# Scheduled prompts

A schedule sends a saved prompt, as the user who owns it, to a bot through the
normal chat pipeline. It runs once, at an interval, or on a cron expression, with
no browser open. The page is **Tools → Schedules**; bots create wake-ups with
`schedule_wakeup`, which are the same schedules.

Code: `service/prompt_timing.py` (when), `prompt_schedule_store.py` (reserving
runs), `prompt_delivery.py` (sending), `prompt_schedule_management.py` and
`routes/prompt_schedules.py` (API).

## Timing

- **Once:** an exact instant, in the future when saved.
- **Interval:** whole minutes, counted from a fixed first run. It is elapsed time,
  so "every 24 hours" moves by an hour on the clock when daylight saving changes.
- **Cron:** five Unix fields with names, lists, ranges and steps. When both day of
  month and day of week are set, either matching is enough. Seconds, years, macros,
  `?`, `L`, `W` and `#` are refused, and so are dates that never occur.
- Every schedule keeps a timezone name such as `America/New_York`, never a fixed
  offset. Instants are stored in UTC. Recurring schedules may have an end, which is
  exclusive.

Daylight saving: a cron time that doesn't exist that day is skipped, and a minute
that happens twice runs once, the first time. For a one-time schedule, a
nonexistent local time is refused, and an ambiguous one needs its offset chosen.

## Running

The scheduler looks for due schedules, and in one database transaction records the
run with a snapshot of its settings and moves the schedule to its next time. The run
is then handed to the ordinary delivery queue, keyed by schedule and occurrence, so
a restart resends the same delivery rather than a second one. A run whose outcome
can't be established ends as `unknown` and is never repeated automatically.

- A busy bot gets the prompt as a separate turn afterwards; it never interrupts one.
- A schedule has at most one unfinished run. Times missed meanwhile, or while the app
  was down, collapse into the latest one if it is still within the grace period
  (`run_latest`, one hour by default, 60 seconds to 7 days), or are skipped (`skip`).
  A prompt still queued past its grace period is skipped too.
- Pause and cancel withdraw a run that hasn't started. A turn already running
  finishes. Resuming doesn't replay the paused time.
- **Run now** adds an extra run and leaves the normal timing alone.
- A failed run doesn't stop a recurring schedule.
- A user can have 100 active or paused schedules. Finished runs are removed after 90
  days, except each schedule's latest one and any marked `unknown`.

## Conversation

By default each run starts an empty thread of its own. With "clear context" off, all
runs of a schedule share one thread. Neither touches the user's current chat. Bot
wake-ups can also target the current conversation or a card's session.

The model is either fixed or the bot's default when it runs, and doesn't change the
bot's own setting. A schedule can also leave the bot to message routing
([MESSAGE_ROUTING.md](MESSAGE_ROUTING.md)).

When a run finishes in its own thread, the next message in the user's main
conversation with that bot carries a short note about it (up to five at a time,
prompt and reply shortened), so the bot knows it happened.

## API

All routes are under `/v1/prompt-schedules` and take the owning `user`. Another
user's schedule answers 404, a stale revision or disallowed action 409, and invalid
input 422.

| Route | Purpose |
|---|---|
| `POST /preview` | Next 1–10 occurrences; saves nothing |
| `POST /resolve-local` | Local time to UTC, or the offsets to choose from |
| `GET /`, `POST /` | List (filters, `limit`, `offset`); create (needs `idempotency_key`) |
| `GET /{id}`, `PATCH /{id}`, `DELETE /{id}` | Read; edit (needs the current revision); cancel, keeping its history |
| `POST /{id}/pause`, `/resume` | Stop and restart the timing |
| `POST /{id}/run-now` | One extra run (needs `idempotency_key`) |
| `GET /{id}/runs` | Run history |
| `POST /{id}/runs/{run_id}/cancel` | Cancel a run that hasn't started |

Settings that change what runs can't be edited while a run is unfinished; the name
and description can.
