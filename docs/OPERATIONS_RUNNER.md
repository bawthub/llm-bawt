# Operations runner

How BawtHub restarts, recreates, deploys and tests things: what runs where, how
to set it up, and what to do when a job fails. Operations are database rows
(`GET /v1/ops/operations`); `src/llm_bawt/ops/seeds.py` holds the defaults,
which are inserted disabled and never overwrite a live row.
`GET /v1/ops/catalog-drift` shows where the two differ.

## What runs where

| Part | Does | Holds |
|---|---|---|
| `app` | Accepts requests, shows approval cards, sends receipts to bots | No Docker access |
| `ops-reconciler` | Prepares and dispatches jobs, imports receipts, runs release and freeze jobs | The Docker socket, database access |
| Worker (`llm-bawt-ops-<job id>`) | Runs one Docker job | The Docker socket and the receipt volume. No network, no credentials |

The reconciler listens only on the internal Compose network:

- `:8650`: read-only health. `/health/live`, `/health/ready`,
  `/v1/health/containers` and `/v1/health/services[/{id}]`. Readers treat an
  observation older than 30 seconds as unknown.
- `:8651`: the app's control channel, behind a bearer token.

A row describes one fixed action and its arguments, never a shell command.
`ops/actions.py` has one class per action: restart, start, stop, pull, remove,
wake-on-LAN, config recreate, image deploy and rollback, Compose secrets, host
keys, test run, operation sequence, release and freeze.

## A job's life

1. **Approval.** If the row's `approval_required` is on, the card binds the exact
   arguments, target container, image and configuration. An approved request is
   admitted by the reconciler, for up to 10 minutes after the decision. Editing
   the row withdraws its pending cards (`operation_changed`).
2. **`queued` or `quiescing`.** The invocation is stored. A quiesce job first asks
   the affected bots to finish their turns. Read-only checks run here, and a
   failing one leaves the job waiting with its reason in `error_text`, until
   `LLM_BAWT_OPS_PREFLIGHT_DEADLINE_SECONDS` (300) passes.
3. **`dispatching`, `accepted`, `running`.** The claim is saved before Docker is
   called. The worker takes the target's lock, rechecks everything the approval
   bound, acts, checks health and writes its receipt to the volume.
4. **Finished.** `succeeded`, `failed`, `timed_out`, `cancelled` or `lost`. The
   reconciler copies the receipt into the job and removes the worker container.
   The receipt file stays.

A worker outlives a restart of the app, the bridges or the reconciler itself.
Reading a job never changes it; only the reconciler does.

### Waiting for a live call

A job that stops or replaces the app, the voice server or a web app doesn't start
while a call is live. It says "waiting for a call to end" (`progress.detail`, or
the `waiting_call` phase of a quiesce job, which holds no bots meanwhile) and runs
by itself afterwards. If a call starts while a quiesce job is still waiting for
turns to end, it lets the bots go and holds them again after the call.
After 30 minutes it fails with `live_call`. A release waits
the same way before its deploy. If the calls can't be counted, the job goes ahead.
For an emergency, pass `ignore_live_call: true`: every such operation takes it,
though its row doesn't list it, and the approval card says the call will be cut
off. The wait happens before the job starts, so a call that begins after that is
still cut, including during the earlier steps of a sequence. The rules are in `ops/call_guard.py`.

### Quiesce

A row with quiesce on holds the bots in its scope, waits for their running turns
and resumes them afterwards. `quiesce.phase` on the job says where it is: `opening`,
`waiting_call`, `waiting_slot`, `preflight_blocked`, `draining` or `dispatch_pending`.
`quiesce_timeout` means the hold did not open or drain in time;
`quiesce_lost` means it lapsed. Neither did anything to the target.

### Quiesce receipt callback

A bot whose own turn is held must end that turn. The app then sends it the
receipt as a new turn: through the approval's continuation for an approved job,
or through the job's `receipt_callback` for a direct one
(`service/ops_receipt_outbox.py`). A caller with no session gets nothing pushed
and has to read the job later.

## When something goes wrong

| State | What happened | What to do |
|---|---|---|
| `queued`, with an error | A check failed, nothing ran | Fix the cause. The same job continues until its deadline |
| `failed` | Known outcome. Deploys and recreates restored the old container | Read the error, fix it, ask again |
| `timed_out` | The worker hit its deadline. Docker may still finish the action | Look at the target before asking again |
| `lost` | No trustworthy receipt, or a restore that could not be confirmed | Look at the target before asking again |

`timed_out` and `lost` are never retried automatically.

- **Cancel a job that is still quiescing:** `POST /v1/ops/jobs/{id}/cancel`.
  Test runs can also be cancelled while running. Anything else that has started
  answers `not_cancellable`.
- **Free what an uncertain job still holds** (the GPU, a house): check the
  target, then `POST /v1/ops/jobs/{id}/release-holds`.
- **See everything holding bots back:** `GET /v1/ops/holds`. Its `stuck` list names
  finished jobs that still hold the GPU or a house; Ops > Operations offers
  Release on each.
- **Stop all bot admission:** `POST /v1/admin/gates` with a reason and a lifetime
  of 1 minute to 12 hours. It lifts on its own, or with
  `POST /v1/admin/gates/{id}/thaw`. Running turns are not cancelled.
- **Reconciler stuck:** it exits with code 70 after
  `LLM_BAWT_OPS_WEDGE_SECONDS` without progress and Docker starts it again.
- **Reconciler not ready:** `/health/ready` names the failing check. "The ops
  tables are newer than this reconciler image" means its image needs
  [replacing](#replacing-the-images).

### Error codes

| Code | Meaning |
|---|---|
| `approval_required` | This operation only runs from an approval card |
| `snapshot_invalid` | The approval no longer matches the job. Ask again |
| `source_not_published` | The checkout is not at the published branch head |
| `source_unverifiable` | The published branch could not be checked |
| `tree_changed` | The source changed after approval. Nothing ran |
| `config_drift` | The container differs from its Compose service. Recreate it first |
| `config_changed_since_approval` | Compose or the container changed after approval. Nothing ran |
| `compose_source_unresolved` | No other running container of the project shows which directory to read |
| `unset_compose_variable` | Compose needs a variable that is missing from the project `.env` |
| `unsupported_compose_key` | The service uses a setting this action does not model |
| `mount_source_changed` | A bind mount now points somewhere else on the host |
| `renderer_image_missing` | The pinned Docker CLI image could not be pulled |
| `release_unverified` | The build run, receipt or tag did not match |
| `live_call` | A call was still running after 30 minutes. Nothing ran |
| `gpu_handoff_required` | Video owns the GPU, so voice services may not start |
| `self_identity_unknown` | The reconciler cannot find its own container; every Docker job is refused |
| `self_stop_unrecoverable` | The reconciler cannot stop or remove itself. Restarting it is fine |

Error text names settings and never shows their values.

## The kinds of operation

**Restart** reloads source from a bind mount. It does not apply a new image,
mount or environment variable. A row with a `runtime_source` guard needs
`expected_runtime_sha`, the tested commit, and refuses if the checkout's runtime
files differ. `allow_dirty` waives that, and the card says UNTESTED.

**Recreate** replaces a container from its current Compose service on the image it
already runs. It never builds, pulls or upgrades. Compose is rendered by a pinned
Docker CLI image with no network or socket, so every variable has to be in the
project `.env`. Each target kind has its own module:

| Kind | Module | Specific to it |
|---|---|---|
| Image-based | `config_reconcile.py` | Checks the release identity in the image |
| Compose-built | `app_config_reconcile.py` | Needs the published source; always recreates; asks before trusting new environment names |
| Moving public tag | `tagged_config_reconcile.py` | Keeps the running image even if the tag moved |
| Dev server | `dev_config_reconcile.py` | No source check, so the Compose service must carry `llm-bawt.ops.dev-target: "1"` |
| GPU service | `app_config_reconcile.py` with `gpu: true` | Reserves the GPU and checks the runtime and devices first |

**Deploy and rollback** swap to a verified image. A deploy checks the build run,
its receipt and the image digest, and refuses on `config_drift`. The old container
is kept until the new one is healthy, and restored if it isn't. A rollback takes
the ID of the deploy job it reverses and never pulls.

**Release** (`bawthub.release-prod`) builds, verifies and deploys from one
approval. The build steps are the BawtHub repository's `scripts/release_build.py`,
read at the approved commit and run in one container without the Docker socket. A
reconciler restart does not touch that container, and a job never gets a second
one. Failed build jobs are rerun on the same GitHub run where that is safe. The
job's summary is the only record. `DEPLOY_DECLINED` means the image is good but
production changed meanwhile, or its deploy could not be prepared for 30 minutes.

A lost or declined release does not resume by itself. Its error names the next
step: run `bawthub.deploy-prod-image` with that `workflow_run_id`, which takes its
own approval. If no run is known, look on GitHub for the run whose name contains
the release request ID before starting another release.

**Sequence** (`llm-bawt.operation-sequence`) runs up to six restarts or recreates
under one approval and one hold. It stops at the first failure and does not undo
the steps before it. The job's `sequence` lists every step.

**Remove** deletes one stopped container that no Compose service declares any
more. The row's argument `enum` is the list of names it may touch.

**Test run** exports an exact commit and runs a suite in throwaway containers. It
never touches a live database. Its jobs run in the test runner image, which holds
none of the code that restarts or recreates this installation's containers, and a
suite that already passed at that commit on the same toolchain image is not run
again.

It can use helper PCs: other computers whose Docker takes test runs. The list is the
table `ops_helper_pcs` (`/v1/ops/helper-pcs`); the ops service checks each PC every few
seconds and keeps the settings file in step with the table, so never edit the file. The folder
`.helper-pcs` beside the job receipts holds `helpers.json` (for each PC its `slug`,
`name`, `enabled`, `suites` with `focused` and/or `full`, and an optional `memory_mb`
limit for all tests there, and `in_use` while "only when idle" holds it back) and
`<slug>/docker.sock`, that PC's Docker. A PC joins by dialing out to BawtHub's web address:
it shows a six-digit code, an admin enters it, and it gets its own key, kept here only as a
hash. The web server passes its WebSockets to this service on 8652 (`ops/helper_link.py`),
which makes the socket while the PC is connected. A helper needs
only Docker, with the same image store as this host, and gets no checkout or
credentials. A run goes to the least busy PC that is on, answers, allows that kind of
test and can fit its largest job. Otherwise, or if the PC is lost partway, it runs
here and `test_host_skipped` lists each PC and why. A run waiting for room here moves
to a PC once one can take it, until one of its tests has finished; `test_host_moved`
names the PC. A run waiting on a PC with none of its tests started comes back once
this host has room or that PC is turned off. A run moves once at most. Turning a PC
off lets tests already running there finish. The tests admitted there never have
limits above that machine's memory less 1 GB. A test that fails there is a failure and
is not run again.

A job with `"warn_only": true` runs beside the suite's other jobs and never decides
the result: when it fails, the receipt shows `rules=WARNING` with the end of its
output. The focused suites use it for the tests that read the whole repo
(`make test-rules`, bawthub `make ci-rules`). It is skipped if it is still waiting
for memory when the others finish; if it is still running it gets 60 more seconds
(`WARNING_GRACE_SECONDS`). To make such a job block, remove the key.

## Setting it up

`docker-compose.ops.yml` adds the reconciler. Append it last to `COMPOSE_FILE`.
It needs:

| Setting | Value |
|---|---|
| `LLM_BAWT_OPS_WORKER_IMAGE` | Image ID or digest of the worker. A tag is refused |
| `LLM_BAWT_OPS_TEST_RUNNER_IMAGE` | Image ID or digest of the test runner. Only for running test suites from a source checkout; releases do not publish it. Without it, test runs are refused |
| `LLM_BAWT_OPS_RECONCILER_IMAGE` | Image ID or digest of the reconciler |
| `LLM_BAWT_OPS_RECONCILER_SOURCE_SHA` | The full commit they were all built from |
| `LLM_BAWT_OPS_RECEIPT_VOLUME` | Name of a volume used for nothing else |

Releases also need two saved provider connections. `github-release` reads Actions
and Contents. `ghcr-pull` is a classic token with `read:packages`, because ghcr.io
rejects fine-grained ones. Starting builds needs a third, `github-release-dispatch`,
which can write Actions.

Then review each row you want and enable it.

### Replacing the images

Restarting the reconciler does not load new code: its source and the worker's are
baked in. `scripts/image-pin-drift` reports when they fall behind. Nothing in the
repo runs it: have a timer on the host run it every few hours against each Compose
project, and ping a heartbeat monitor when it exits 0. Build them all from
one landed commit, which has to stay available in the mounted checkout:

```sh
make ops-images SHA=<landed sha> WRITE_ENV=.env
scripts/compose-secrets -- up -d --no-deps --no-build app ops-reconciler
```

Use `scripts/compose-secrets`, not plain `docker compose`, which would start the
app without its database password. Keep `--no-deps`, or Compose may recreate Redis
and cut off every bot. Keep the old images until no open job uses them.

### Adding a Compose variable or mount to a guarded service

A recreate refuses names it has not been told to trust. For the app and bridge the
approval card lists the new names, and approving it trusts them. Values are never
shown.

## Limits

- The Docker socket is full control of the host. Only operator-written rows and
  the pinned worker and test runner images may use it.
- The source guard is checked before the action and after it. It does not lock the
  checkout.
- Receipts contain resolved arguments. Treat the volume and its backups as private,
  and never run `docker compose down -v`.
