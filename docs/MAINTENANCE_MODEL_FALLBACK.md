# Backup maintenance model

Background work (summaries, memory extraction, profile upkeep, recall, small utility
completions) runs on the maintenance model. If its provider hits a spending limit or
can't be reached, the same work can run on a backup model from another provider until
the first one works again. Bot conversations never switch.

Code: `service/maintenance_fallback.py`; failures are classified in
`service/maintenance_health.py`.

## Settings

Both are global, under the maintenance model in Settings:

- `maintenance_model_fallback`: the backup, chosen from the model catalog. Unset means no
  backup, and failures show in the bell. While it is in use, memories, summaries
  and profile facts go to its provider, so choosing it is the consent.
- `maintenance_fallback_cooldown_seconds`: how long to leave the primary alone. A reset
  time sent by the provider wins.

The backup only replaces models that came from settings. A model named in the request
is never swapped. A backup that is unknown, on the same provider or unable to serve the
call is reported as such, and no other model is tried.

## Switching

- A spending limit, a failed connection or a failed name lookup switches at once.
  Timeouts switch after three in a row within two minutes; before that, only the
  call that timed out uses the backup. Rate limits, sign-in errors and any other HTTP reply,
  including 5xx, never switch.
- The failing call is replayed once on the backup, and later calls go straight there.
- After the cooldown, one call tries the primary. If it works, everything switches back;
  if not, that call still finishes on the backup and the cooldown starts again.

The state is per provider, in Redis under `maintenance:fallback:<provider>`. It doesn't
expire by itself: only a successful call on the primary clears it. A separate
expiring claim makes sure one call at a time does the testing, and a late result from an
expired claim changes nothing. If Redis is down, each call tries the primary and falls
back on its own, and the bell says the state is unavailable.

## What the user sees

BawtHub reads `/v1/health/maintenance`. It shows one row per provider: on backup since
when and until when, or, for 24 hours afterwards, that it is back on the primary. Each
switch and recovery has its own number (`episode`), so a new one shows again after an
earlier notice was dismissed. If the backup fails too, the job is reported as down with
both reasons. Responses and usage logs name the model that actually did the work.

## Telling BawtHub a local model server is back

`POST /v1/maintenance/primary-available` (no body) ends the cooldown for providers that
were unreachable, so the next call tries the primary. It never affects a spending limit,
and calling it early costs one failed attempt.

A machine that sends this uses the key of the principal `primary-available-notifier`, as
`X-LLM-Bawt-Key`. That key works for this one request and nothing else. To get it, add
`primary-available-notifier=/dir` to `LLM_BAWT_API_KEY_EXPORTS`; the app writes
`/dir/api-key`. Copy the file to a place only the sender's account can read, and never
print the key or pass it on a command line.
