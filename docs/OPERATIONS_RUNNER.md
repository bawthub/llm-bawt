# Durable operations runner (TASK-861)

> **Architecture transition:** [Ops service: current and intended architecture](OPS_SERVICE_ARCHITECTURE.md)
> owns the live consumer/ownership picture (TASK-1169–1173 activated 2026-11-03:
> the ops reconciler is the only executor and the only first-party Docker-socket
> holder). This document keeps the execution contracts; where they differ, that
> document's live-state sections win.

## Execution and recovery contract

Operations remain DB-configured Docker JSON action specs, not arbitrary shell.
There is no SSH, systemd, host script, app daemon-thread executor, or implicit
package installation. The LAN trust boundary is unchanged. The Docker socket is
privileged: network isolation/capability dropping do not make a socket-owning
worker safe for untrusted code. Only the operator-controlled worker image and
catalog are executable.

1. The service persists the full immutable invocation in `ops_jobs` (`queued`).
2. A conditional SQL claim reserves a per-operation concurrency slot and changes
   `queued -> dispatching` **before** any side-effecting Docker call.
3. It publishes/fsyncs an immutable `request.json` on a dedicated Docker volume,
   then creates `llm-bawt-ops-<full job UUID>` with an immutable image ID/digest.
   The worker has its own process/container lifetime, independent of app/bridges.
4. Docker accepting the worker means `accepted`, **not succeeded**. The worker
   persists `accepted`, owns the start delay, persists `running`, executes one
   Docker action, and atomically fsyncs `receipt.json` with the final result.
5. The independent reconciler imports receipts into canonical DB metadata. HTTP
   and MCP status reads only report it, with `observed_at` beside
   `last_reconcile_at` (TASK-1169 S1d). No success is inferred from submission, container existence, a
   stopped worker, or an app-owned timer.

A missing/abnormally exited worker without a terminal receipt is `lost`: the
side effect is unknown, and recovery never creates/replays a replacement.
A deterministic container still in `created` can be started if no prior start
attempt was persisted. Per-job volume locks and a durable start-attempt marker
serialize the inspect/start race; an uncertain prior start is not blindly retried.
A submission lock plus abandonment marker prevents a paused submitter dispatching
after recovery has declared its missing worker lost. A worker restarted manually
checks its receipt/started marker and will not repeat an action already begun.

The stdlib worker enforces a wall-clock execution deadline with a process alarm;
start delay is excluded. Docker `stop_grace_seconds` (spec field, default 10) is
separate from `timeout_seconds` (job execution deadline). **A timed-out Docker
request can continue inside the daemon**: `timed_out` does not mean the target
was untouched or rollback occurred. Neither timed-out nor lost jobs auto-retry.
An operator must inspect the actual target before deliberately requesting a new
invocation. Success means Docker completed its API action, not application
health/readiness. Pull downloads an image; it does not recreate its container.

Read-only prerequisite failures leave a queued job with an error. Fixing a
missing image/volume allows the same snapshotted request to proceed. Changing
the configured image cannot rewrite queued jobs: historical image IDs and volume
mounts must remain available for their lifetime. `max_concurrent` counts claimed,
accepted, and running jobs; the smallest limit among overlapping snapshots wins.

### Wake-only LAN action (TASK-1734)

`wake_on_lan` is a fixed, operator-configured catalog spec, with no caller
arguments or power-off counterpart. Targets are deployment configuration in the
catalog, not host-specific product seeds. For example (documentation addresses):

```json
{
  "action": "wake_on_lan",
  "mac_address": "02:11:22:33:44:55",
  "broadcast_address": "192.0.2.255",
  "host_address": "192.0.2.10",
  "tcp_ports": [22],
  "health_port": 11434,
  "health_path": "/api/version",
  "health_field": "version",
  "wait_seconds": 150
}
```

The worker remains network-isolated. It starts a temporary helper from its
same immutable worker image using the Docker host's network namespace, so WOL
reaches that host's LAN. This helper has no mounts, Docker socket, credentials,
capabilities, shell or writeable root filesystem. It sends at most three UDP
magic packets to port9, then polls all configured TCP ports and the fixed HTTP
GET target. Readiness needs HTTP200 with bounded JSON containing a nonempty
string or `true` at `health_field`; redirects and HTML are not health. An
already-ready target succeeds without sending a packet.

`wait_seconds` is10..300. The catalog row's `timeout_seconds` must be at least
`wait_seconds + 30` for helper creation/attach/removal; catalog validation and
dispatch enforce this. The helper also has its own deadline, including the
initial probe, so it exits even if its worker dies. Its structured result is
retained under the job receipt's `wake_on_lan` key, distinguishing already-awake,
packet-sent/readiness-success and known readiness-timeout outcomes. A lost
Docker start/attach response remains unknown and is never automatically replayed.
Normal completion/failure removes the helper; parent death can leave a labelled
exited helper for operator cleanup. Cleanup failure is explicit, not success.

Activation: publish the reviewed/gated source, build and pin a worker carrying
`llm-bawt.ops.wake-on-lan="1"`, reload the admission/reconciler processes, then
create/enable the deployment's fixed wake row through the catalog API. Older
workers are refused before dispatch. No HA token or SSH credential is needed.
An already-awake run verifies admission, helper lifecycle and health, but is
not evidence that a sleeping target's firmware/NIC accepts WOL; retain that
acceptance until a naturally sleeping target can be woken.

### Catalog-owned invocation approval

`ops_operations.approval_required` is the approval authority, independently of
`risk_level`. It defaults to **true**, including pre-upgrade rows. Only an
explicit boolean false permits the ordinary direct path. The operation's
`approval_prompt_prefix` supplies the card prompt; an empty prefix uses the
generic operator-operation question. Prepared target/release details and
execution/quiesce settings are appended as before.

The app verifies the original signed caller context and sends a short-lived,
domain-separated invocation attestation to the existing authenticated ops
control listener (`POST /v1/ops/request`). Ops verifies it using its existing
scoped control secret; it never opens turn capabilities or receives the app
master key. Ops prepares and persists the existing MCP approval row with no
policy ID, and the app publishes only that committed card. Resolution, frozen
snapshot admission and terminal continuation retain their existing ownership.
No request-route call executes an operation.

A lost write response means **an approval may exist**, not that nothing was
created. Do not automatically reissue a new intent. An exact request retry is a
read of its durable row, even after catalog edits. Legacy direct HTTP/MCP
admission independently requires a frozen false setting and pins its version
under the job-insertion lock. Internal approved/release paths retain their
existing authority; an existing idempotency key still returns its original job.

Upgrade ops before the app so the new listener is available at activation.
Keep old `ops_run` policy rows until catalog coverage and the live card path
are verified; they are no longer runtime authority after the app upgrade.
Compare every previously required policy, catch-all and no-match case against
the catalog, preserving required approval regardless of risk. Translate only
previously reviewed allow exceptions explicitly; never enable a disabled
operation as part of migration. Then delete exactly the inventoried obsolete
rows through the policy API, preserving their revision tombstones. New ops
policies are rejected and default seeding contains only shell policies, so
retirement does not resurrect them. Older outstanding cards remain resolvable.

### Catalog revision changes (TASK-1411)

An approval binds the operation ID, version and script hash. Editing that row
supersedes its pending ops cards in the same transaction, storing a typed
`operation_changed` failure and enqueuing the original caller's continuation.
Cards show their frozen version, execution timeout, quiesce on/off, scope and
quiesce timeout. A card recorded just after an edit is checked again when approved.

Admission checks the catalog revision under the operation-row lock in the
job-insert transaction; queued dispatch checks it again at the claim, including
quiesce opening/draining. A mismatch submits no worker/action and requires a new
approval. Already-dispatched jobs remain bound to their original snapshot;
idempotent reads of those jobs still work after edits. This does not cancel
actions already submitted to Docker or replace their approved settings.

### Pending singleton cards and requester withdrawal (TASK-1389)

Recording a new MCP `ops_run` approval replaces older **pending** cards for
the same user, operation and known singleton target. This applies only when
the pinned `max_concurrent` is 1 and the action is `release_orchestrate` or a
single-container/service `restart`. A release target is its fixed deploy
operation; restart argument selectors are resolved before grouping. Other
actions, non-singleton operations and different targets remain separate.
Requesters may differ: a coordinator handoff must not preserve a stale pending
release for the same user's target. This does not rank commits or verify that
the newer invocation is a descendant of the older source.

Insertion and supersession share the catalog-row lock and one transaction.
Identical-call deduplication still refuses without mutation; retrying an
existing request never replaces its successor. The old card becomes
`superseded`, names the new request ID, and carries a skipped result through
the existing continuation outbox. It cannot be approved or execute afterward.
Approved/running requests are never cancelled by replacement.

`ops_approval_withdraw(request_id, reason)` maps to
`POST /v1/ops-approvals/{id}/withdraw`. A signed requester can cancel only its
own same-user pending MCP ops card, without an `approve_ops` grant. There is no
decision parameter and no approval authority. Withdrawal uses the existing
pending-only resolution CAS, records `resolved_via=requester`, stays silent,
and refuses already-approved/running work. It cannot withdraw coordinator-owned
deployment-orchestration cards.

## Ordered service operations (TASK-1263)

The disabled seed `llm-bawt.operation-sequence` uses
`{"action":"operation_sequence","operations":["allowed.catalog-slug", ...]}`.
Its invocation is `{"steps":[{"operation":"allowed.catalog-slug","args":{}}, ...]}`,
with one to six ordered steps. The catalog owns both the allowed operations
and the closed parent/step shape. Each step's `args` is explicitly an open
object at the parent layer; ordinary child admission validates it against that
child's own schema/defaults and resolves its runtime-source guard. For example,
a guarded `restart-app` takes its required `expected_runtime_sha` here, not in
the parent's schema. Unknown child arguments still fail child admission.
Existing rows are never silently changed by seeding: update only the nested
`args` schema on an existing sequence row, preserving its allowed operations,
enablement and other operator-owned settings.

The initial action requires critical risk and all-agent quiesce for the
entire window. It permits health-configured restart/start and app/tagged
config reconciliation only. It rejects nested plans/sequences, release/deploy,
stop/remove/routing/gates, Redis, houses, GPU handoffs, the ops executor itself,
disabled rows, and duplicate concrete targets. Children retain their ordinary
schema/defaults, source, capability, target and approval binding checks.
The card shows every ordered child, redacted arguments, exact target identity
and config-reconcile subcard. One parent job uses the existing worker and
action handlers; there are no child jobs, approvals or callbacks.

Admission freezes every child snapshot and exact target. Creation and claim
lock all affected catalog rows in sorted slug order, checking versions,
hashes and enabled state. An executing sequence and a standalone invocation
of a shared child serialize. The worker takes every concrete target lock in
sorted name order (the same locks standalone restarts and config swaps use),
preflights all children before any mutation, then rechecks each child before
submission. The parent budget must cover the sum of child delays, execution
and health budgets; each child's original hard execution deadline still applies.

The parent `sequence` field is a bounded structured ledger, independent of
`output_tail` and its truncation. Each step records its number, operation,
redacted args, target, state, exit, health, rollback, timestamps and a short
output/reason tail. The worker fsyncs intent before submitting each action and
the result before advancing. Reconciliation projects that ledger into the
parent column while running and atomically with its terminal status. The
existing approval continuation delivers the entire list once, including
after the app or calling bridge restarts.

Stop on the first failure. Successful earlier restarts are not rolled back;
config steps retain their own existing rollback behavior. If a worker dies
or disappears, retain completed results, mark an in-flight mutation `lost`,
and skip the remainder. Report `lost_requires_inspection`; never resume or
automatically rerun remaining steps. A known pre-submit refusal, expired
fence or failed quiesce reports skipped steps without claiming a mutation.

**Activation:** publish and configure a worker carrying
`llm-bawt.ops.operation-sequence="1"` before enabling the catalog row.
Children need their own enabled, health-configured live rows. Capability
checks fail closed before dispatch. Do not manufacture a multi-service
restart as a smoke test: dry-run/admission plus fake-worker/private-DB
tests precede the first genuine authorized use, which is live acceptance.

## Tested runtime fence for source restarts (TASK-1410 / TASK-1496)

A restart spec may declare `runtime_source` with:

- `project_dir`: the absolute host checkout root (no deployment-specific default);
- `checker_image`: a digest-pinned tool image containing Git and `sleep`, as for
  the existing sealed source checker;
- `paths`: repository-relative runtime paths, including source, startup scripts,
  mounted constraints, dependency manifests and relevant Compose/Dockerfiles;
- `mounts`: source destination → checked repository-relative path;
- `data_mounts`: every other inspected container mount destination. Unclassified,
  missing, changed or shadowed source mounts refuse rather than being guessed.

The row must declare and require the string argument `expected_runtime_sha`.
The requester supplies the full commit tested by the gate. This is an asserted
tested revision, not independent proof of a gate pass; retain the normal
exact-SHA gate receipt. An omitted/invalid revision cannot prepare an approval.
There is no automatic fallback to the checkout's current HEAD.

Preparation verifies runtime bytes against that revision in the existing sealed
Git helper: a fresh index, raw hashes, file types/modes, unexpected source files
and index flags. The approval binds the full target container ID/image, expected
revision, observed HEAD and scoped runtime-tree hash. Its text displays the
revision/hash. Test/docs-only changes outside `paths` can pass, even if HEAD has
moved. Runtime changes, whether staged, committed, ignored or untracked, refuse.
Bytecode is ignored only when the **inspected container's** `PYTHONPYCACHEPREFIX`
is outside all mounts, never because the catalog claims it is safe.

The immutable worker requires `llm-bawt.ops.runtime-source="1"`. After its start
delay and immediately before the Docker action it re-inspects/rechecks the
binding; `[tree_changed]` means nothing was submitted. A successful receipt
contains `runtime_source` and `runtime_source_after`, and its output includes
the tested revision, observed HEAD and runtime-tree hash. A failed completion
recheck is **not success**: restart already happened, so the outcome is `lost`
with `side_effect_unknown=true` and no automatic retry.

This is a dispatch fence, **not an immutable source deployment or writer lock**.
Source may still change between reads or during later lazy imports; a completion
recheck detects drift it sees, not every transient mutation. Pinned worktrees
and stronger process/source custody remain separate work.

### Other bind-mounted restarts and break-glass (TASK-1800)

New guards also declare `source_repository` (`owner/repo`) and `source_branch`.
Their tested revision must be **reachable from** that published canonical
branch, not necessarily its current tip. The existing release verifier checks
ancestry; forge/authentication/ambiguous-response failures refuse as
`source_unverifiable`. A later HEAD change outside runtime paths remains allowed.
The original five-field guard and its five-key binding remain compatible.

A mixed-target restart can instead use:

```json
{"runtime_source": {"arg": "target", "targets": {
  "source-container": {"project_dir": "...", "checker_image": "...",
    "paths": ["src"], "mounts": {"/app/src": "src"}, "data_mounts": [],
    "source_repository": "owner/repo", "source_branch": "main"},
  "image-only-container": null
}}}
```

`arg` must be the container/service selector argument. Its required string enum
must exactly match the map. Only an explicit `null` exempts a target; unknown or
missing classifications refuse. `expected_runtime_sha` remains declared with
pattern `^[0-9a-f]{40}$`, but may be optional in this mixed schema so exempt targets
need none. A selected source target still requires it at preparation.
Classify every inspected mount destination individually, including workspace,
credential, configuration and skills/hook destinations. Those executable
configuration mounts are outside this runtime-code fence; they are not silently
treated as reviewed code. A configured `PYTHONPATH` that could import from data
mounts (including relative/empty entries) refuses.

Extended schemas declare boolean `allow_dirty`, with default `false`. An
explicit `true` waives only the dirty/unpublished-source policy: the sealed
checker captures the actual regular-file Git blob hashes and executable modes,
including ignored/untracked files and tracked deletions. No contents are stored.
The capture is capped at 4096 files and 64 MiB of runtime bytes; exceeding either
refuses, never truncates. Index flags, unsupported entries, unsafe bytecode,
unclassified/changed mounts, target identity and post-approval drift still refuse.
Inspected bytecode configuration is used for every target, including the backend.
The card and worker receipt prominently say **BREAK-GLASS / UNTESTED**; the card
lists dirty paths (or a counted remainder), publication state and captured tree
identity. The worker rechecks that same actual tree before action and after
health; break-glass never approves subsequent drift.

All extended/map specs additionally require worker image capability
`llm-bawt.ops.runtime-source-v2="1"`, so an older worker cannot run new semantics.
Update the catalog through the configuration API only after matching code and
worker adoption, preserving target/quiesce/approval/health settings. An activation
hold remains a hold: TASK-1800 joins a planned app/reconciler restart and does not
request a restart of its own.

Activation order: publish/review/gate the source; build and pin the worker;
reload the reconciler and app; then patch the live source-activating restart
row's spec and required argument schema together. Preserve existing targeting,
quiesce, approval and health settings; resolve pending old unguarded invocations
before changing that row. No seed rewrites a live operator configuration.
The immediate rollout targets the app restart. Bridge/auxiliary source restart
rows are not implicitly guarded: they need their own explicit mount/path
classification. Image-only tenants need no runtime-source binding.

## Same-image routing repair (TASK-1179; activated on echo 2026-10-19)

See [OPS_ROUTING_REPAIR.md](OPS_ROUTING_REPAIR.md) for the disabled-by-default
`bawthub.reconcile-prod-routing` action, approval binding, routed verification,
and worker/bootstrap activation gates. Echo has the tested worker and enabled,
approval-gated operation. **Disabled 2026-11-03 (TASK-1173):** Traefik now reads a file provider, so label repair no longer applies; route changes are reviewed edits to `bawthub/deploy/traefik/dynamic/routes.yml`. Historical: approved job `389fd3f7eb2742a8944f82158b51154b`
completed the repair and both hostname-routed health endpoints returned HTTP 200.
A catalog row alone does not upgrade an immutable worker on other installations.

## Compose configuration drift guard and reconcile (TASK-1518; not activated)

See [OPS_CONFIG_RECONCILE.md](OPS_CONFIG_RECONCILE.md). `deploy_image` specs
require `compose_config`; a deploy refuses with `config_drift` (names only) when
the running target differs from its rendered Compose service, at approval and
again in the worker under the target lock. `bawthub.reconcile-prod-config`
(disabled seed, no arguments) recreates the target from its Compose service at
the same pinned image. Both need a worker image labelled
`llm-bawt.ops.config-reconcile="1"`; without it they refuse with
`config_reconcile_unavailable`. After the app restarts on this code, production
deploys are refused until the worker is rebuilt and the live deploy row gains
`compose_config` (activation order in that doc).

## Remove one stopped Compose orphan (TASK-1439 T2c; not activated)

Action `remove` deletes ONE stopped container that no Compose service declares
any more, and nothing else: no recreate, restart, network, volume or image
call. The spec is exactly
`{"action": "remove", "container_name_from_arg", "compose_project",
"compose_config": {"compose_files": [1..4 basenames], "renderer_image"}}`.
There is no seed. An operator creates a one-off row whose args schema has a
required, closed string argument; that argument's `enum` IS the allowlist, and
the store rejects a row without it.

At approval and again in the worker (under the same per-name target lock as
deploys, right before the DELETE), the job refuses with a fixed, known outcome
and nothing removed: `args_invalid`, `not_found`, `ops_container` (ops
workers/renderers), `target_running` (only `exited`/`created`/`dead`),
`compose_labels_missing`, `compose_project_mismatch`, `compose_source_invalid`,
`compose_declared`, `compose_unverifiable` (any render failure, including a
missing overlay), `target_replaced` (the name now has another Id) or
`target_busy`. The check renders the WHOLE project from the row's file set with
`--profile *` in the sealed renderer, and a service claims the target by its
Compose service label, its `container_name` or the default
`<project>-<service>-<n>` name. The container's stale `config_files` label is
never used. The DELETE is `force=false&v=false&link=false`, so Docker itself
returns 409 (`target_running`, known) for a container started in between; a
lost reply is `lost`. The GPU voice guard leaves it ungated (it starts
nothing). Needs a worker image labelled `llm-bawt.ops.container-remove="1"`;
without it the job is refused before any approval card. A removal never pulls an
image: if the pinned renderer is not already on the daemon, approval and
preflight refuse with `renderer_image_missing`.

## Quiesce start fence: worker rollout (TASK-1233)

A quiesce job dispatches with `fence.start_not_after`, and the worker refuses a
later start (`worker.fence_expired`). The worker runs from its immutable image,
not the bind-mounted source, so the fence is enforced only by a worker image
built from a tree that has it. Such an image carries the label
`llm-bawt.ops.quiesce-fence="1"` (`docker/Dockerfile.ops-worker`).

The app fails closed without it. `DockerExecutor.check_quiesce_fence` inspects
the configured worker image, and a quiesce operation is refused with
`quiesce_unavailable` when preparing its approval, again when creating the job
(including from an approved snapshot), and in the driver's preflight before any
hold opens. Operations without quiesce are unaffected.

**Rollout step, before `quiesce_enabled` is set on any operation.** This needs
the operator's approval; it is not an ops catalog action:

1. Build `docker/Dockerfile.ops-worker` from the commit that has the fence, as
   in the setup checklist below, and record its immutable image ID or digest.
2. Confirm the label: `docker image inspect <id> --format
   '{{ index .Config.Labels "llm-bawt.ops.quiesce-fence" }}'` prints `1`.
3. Repin `LLM_BAWT_OPS_WORKER_IMAGE` to it and recreate app and ops-reconciler
   so both read it (a restart alone does not change the environment).

Jobs already created keep the worker image in their snapshot.

## Quiesce receipt callback and open deadline (TASK-1233)

A quiesce job whose scope covers its own caller tells that caller to end its
turn (`caller_instruction`), so the caller must get the terminal receipt as a
new turn. An approval-gated job already does, through its approval
continuation. A direct `ops_run` job records `receipt_callback_json`
(`{bot_id, user_id, session_id}`, from the caller's signed turn capability) at
creation, exactly when the scope covers the caller and the turn has a session.
Out-of-scope callers and approved jobs record none.

The app's receipt loop (`service/ops_receipt_outbox.py`, started in the app
lifespan, 2 s idle) runs `QuiesceReceiptSender` (`ops/receipt_callback.py`).
It runs in the app, not the ops reconciler, because the app owns the delivery
dispatcher: each new receipt row is announced at once (QUEUED published, the
dispatcher woken), and a duplicate only wakes it. For every terminal job with a callback and no
`receipt_callback_delivery_id` it enqueues one durable inter-bot delivery from
`system` to the caller (`message_kind=OPS_RECEIPT`, `on_gate="hold"`, a new
turn in the caller's current active session, never a steer; like the cancel
notice it leaves `session_id` unset so an archived caller session is never
reopened, TASK-2021), framed by the
prompt-registry key `ops.quiesce_receipt`, then stamps the delivery id. The
delivery's idempotency key is `ops-receipt:<job_id>`, so a crash before the
stamp re-reads the same delivery. Pre-dispatch failures are terminal too, so
the receipt also reports `quiesce_timeout`, `quiesce_lost` and a disabled
operation, and an operator cancel. Under a live hold the delivery waits at the
claim and is delivered after release.

*Rollout note.* Before TASK-1233 (f) the ops reconciler sent receipts itself.
While an old reconciler image still runs beside a new app, whichever process
enqueues first wins; the idempotency key keeps it to one delivery, but a
receipt enqueued by the old reconciler is never announced and shows no QUEUED
event (the dispatcher's recovery sweep still delivers it).
In the reverse mix, a new reconciler beside an old app sends no direct quiesce
receipts until the app is upgraded and restarted. Terminal jobs with a recorded
callback keep a null `receipt_callback_delivery_id`; the new app's receipt loop
then picks them up and delivers them, so the pending receipts are not lost.

**Open deadline.** A job that has not opened its hold within
`quiesce_timeout_seconds` of `submitted_at` fails `quiesce_timeout` with no
action submitted. This bounds a preflight that keeps failing (its error is kept
in `error_text` meanwhile) and a concurrency slot that never frees. The drain
deadline after the hold opens is unchanged.

**Fresh decisions across lock waits.** The quiesce driver uses the DB wall
clock after operation/job/gate locks, rather than the transaction-start time,
for lease claims and gate renewal. Activation starts a new gate's TTL after
its admission/roster locks. Slot and activation waits do not restart the
submission-to-open budget: expiry fails the unopened job and releases any gate
created in that transaction. The drain deadline starts once, after initial
activation, and is never renewed by a rebuilt generation. A lapsed generation
must rebuild with late work and undrained predecessor members, or fail
`quiesce_lost` if its fixed deadline passed. After drain observation, dispatch
independently checks current gate liveness and margin before extending the
protected interval; a lapse refuses dispatch (`dispatch_pending`), leaving the
next ordinary step to rebuild/fail. All-drained-before-timeout ordering and
immutable request/backend execution-exit evidence remain unchanged: old
confirmed exit evidence is not invalid merely because time passed.

## Quiesce exit evidence: the run.status sweep (TASK-1233 B1 (b)/(c))

A held member drains only on a confirmed `execution_exit` for its pinned
request (`turn_gates.execution_exit_drains`). Source (a) is the run's own
terminal, stamped by the app's run subscriber. For members (a) never covers (a
bridge that restarted, a terminal the app missed), the app's quiesce exit
sweep (`service/quiesce_exit_sweep.py`) asks each undrained member's own
backend `run.status`, reads the run's terminal record
(`agent:run_terminal:<rid>`, `RUN_TERMINAL_RETENTION_S`), and applies
`ops/quiesce_exit.judge`.

*Pass bound.* Passes start every 10 s and each is cut at a 25 s budget
(`PASS_BUDGET_SECONDS`: half of `QUIESCE_SWEEP_INTERVAL_MAX_S`, less one probe
timeout). Probes run 8 at a time and go least-recently-probed first. One 5 s
deadline (`PROBE_TIMEOUT_SECONDS`) covers a member's whole network phase in its
slot: publishing `run.status`, the reply, and the terminal-record read. A
member that misses it is ambiguous (no abort, no write). A probe starts only
while that deadline plus a 1 s write reserve (`WRITE_RESERVE_SECONDS`) still
fits the budget. So up to 32 held members (`PASS_CAPACITY`: 8 slots × 4
probes, even when every probe times out) each get probed at least every 60 s;
with n more than that, a member waits about ceil(n/32) passes. Members left out
(`deferred`), cut in their network phase at the budget (`cut`) or whose write
missed its deadline (`write_deadline`) are logged and lead the next pass. A
member whose turn row was rebound to another request is skipped (no stamp
could land).

*Write deadline.* A member that reaches its write is never cancelled:
cancelling the coroutine would not stop the write thread, which could commit
after the pass. The pass waits for it instead, through any number of cancels of the pass itself, and every
write transaction is bounded by the pass deadline: before each statement,
PostgreSQL `lock_timeout` and `statement_timeout` are reset to the time left
(transaction-local `set_config`), so waits across statements share the one
deadline, and a transaction still open at the deadline rolls back instead of
committing. A transaction that would start after it, or a lock wait or
statement cancelled by it, raises `WriteDeadline` and writes nothing. So no
write of a pass lands after the pass returns. (The COMMIT itself is not
bounded, and waiting for a pool connection can make a pass late, never a
write late.)

- **live** (`preflight`/`queued`/`running`/`stopping`): records a *sighting*
  in `quiesce_run_sightings` (backend, request_id → latest live boot_id,
  pid1). No evidence.
- **(b) restart:** `not_found`/`tombstoned` with `proves_restart` true against
  every holder record of the run: the *accept* first (`bridge_run_accepts`,
  the boot that admitted the send, written by the run's stream worker from
  `RUN_ACCEPTED` via `TurnExecution.record_accept`; first accept wins), then
  the sighting. claude-code or codex only (no other backend proves), a boot
  different from every holder, and PID 1 on every holder and on the answering
  boot. Stamps `exited: true` with the answering boot.
- **(c) terminal record:** `teardown.exited` true stamps a confirmed exit;
  `false` stamps `exit_unconfirmed` (never drains; re-probed every pass but
  stamped once, and a later restart proof replaces it). `exited: null` is no
  evidence. A send refused at receipt by a bridge process that never accepted
  that request publishes `teardown: {disconnect: "refused", exited: true}`
  (`run_contract.REFUSED`): nothing for it ran there. A refused send the
  process had accepted before (redelivered after a Stop) publishes the
  all-null teardown.
- **A tombstone alone is never evidence.** Every bridge unregisters a request
  in `finally` whatever its teardown did, and codex tombstones as its abort
  starts, so `tombstoned` with no terminal (or an `exited: null` one) writes
  nothing.
- **Abort:** `not_found` with no holder record (no accept, no sighting) and no
  terminal may be a send still on the command stream. The sweep sends one
  backend-matched `chat.abort` per member and answering boot, outside the
  pass (no probe slot, no budget). Each abort ends within
  `ABORT_RPC_TIMEOUT_S`, publication included, and the sweep cancels the abort
  of a member no longer held at its next pass. The abort writes
  nothing itself: a send read after it is refused as tombstoned (`REFUSED`,
  so (c) next pass), and a send read before it is cancelled and publishes its
  own terminal (source (a)). A send that never reaches that bridge leaves the
  member to the quiesce timeout.
- Anything else (timeout, error, unsupported, a mismatched request or backend,
  `not_found` with a holder but no terminal and no restart proof) writes nothing.

The stamp goes on the turn row (`stamp_turn_exit`), or, when the turn row is
gone, the member row (`stamp_member_exit`), in separate transactions. Neither
replaces a confirmed exit. The sweep is not leader-only: every write is
conditional and idempotent.

*Limitation.* A member with no holder record (its worker could not write the
accept and its bridge died before the first sweep probe) cannot get (b) and
waits for the quiesce timeout (fail-safe). Accepts and sightings older than
24 h are purged hourly. A probe to a
bridge that is down stays in its command stream and is answered (and ignored)
when it returns.

## Quiesce visibility and operator cancel (TASK-1233 (f))

**Job reads.** Every job read (`GET /v1/ops/jobs`, `GET /v1/ops/jobs/{id}`,
`ops_job_status`) carries, for a quiesce job, `quiesce.phase` =
`{name, since, drained, total, observed_at}` and `quiesce.members`.

- `phase.name` while QUIESCING is the driver's last recorded phase:
  `opening` (no step yet), `waiting_slot`, `preflight_blocked`, `draining`
  (some held turn not yet drained) or `dispatch_pending` (all drained, the
  dispatch CAS not yet taken). After that it follows the job state:
  `dispatched`, `running`, or the terminal state. `drained`/`total` count the
  driver's last roster read at `observed_at`, so they can lag the live turns by
  one reconciler interval.
- `quiesce.open_deadline_at` is `submitted_at + quiesce_timeout_seconds` while
  the hold is unopened (null once opened); `quiesce.deadline_at` is the drain
  deadline once open.
- `quiesce.members` is one row per turn in the job's current gate generation:
  `bot_id, turn_id, backend, disposition, control_state, control_attempts,
  control_error, control_changed_at, ack_status, ack_note, acked_at,
  enrolled_at, drained, drain_reason`. `control_state` and `ack_status` are the
  stored values, not inferred. `control_changed_at` is
  `gate_members.control_changed_at`, stamped by every UPDATE that changes
  `control_state` (rows that pre-date the column read `created_at`).
  `drained` is the driver's last verdict (null for a turn not yet judged).

Each phase change logs one INFO line from `llm_bawt.ops.quiesce`:
`quiesce job=<id> op=<slug> phase <old>-><new> gate=<generation>
drained=<n>/<m> deadline=<iso>`, with the failure outcome or the cancel's
claimed actor in parentheses. Steady-state steps log nothing.

**`GET /v1/ops/holds`.** Every live gate (`released_at IS NULL AND expires_at
> now()`): `{gate_id, owner_kind, owner_id, mode, scope, reason, allow_actors,
created_at, expires_at, members: {total, by_disposition, by_control_state},
job}`. `job` is `{id, operation, state, phase}` for a job-owned gate and null
for an operator-owned gate.

**`POST /v1/ops/jobs/{job_id}/cancel`** with `{actor, reason?}` cancels a
QUIESCING job before dispatch. `actor` is a self-asserted label and is
recorded as claimed (`quiesce_json.cancelled_by.actor_claimed`, and in
`error_text`). In one transaction, in a driver step's lock order, the job moves
QUIESCING -> CANCELLED (state CAS), every gate generation is released and
pending steers are cancelled; no action was submitted. 200 `{job, cancelled:
true}`; an already-cancelled job is 200 `{cancelled: false, already: true}`;
any other state (dispatched, running, terminal, or not a quiesce job) is 409
`not_cancellable` with the state; unknown is 404. The cancelled job's receipt
goes out on the normal paths (approval continuation, or the receipt loop above).

## Operator freeze (TASK-1233)

A freeze is an operator DENY gate owned by `freeze:<actor>`
(`service/operator_freeze.py`). Every admission edge refuses under it with 503
`system_frozen`. Opening one revokes reservations that never started; runs
already executing are not cancelled. Every route takes the TASK-1472 service
bearer, checked before the body is read (401 with no or a wrong bearer, 503
`service_token_unconfigured` when no token is configured). BawtHub's server is
the only caller, since bots don't hold the token. `actor` is the person BawtHub
signed in.

- **`GET /v1/admin/gates`**: `{frozen, freezes: [{gate_id, actor, reason,
  scope, created_at, expires_at}], max_ttl_seconds}`, live freezes only.
- **`POST /v1/admin/gates`** with `{actor, reason, ttl_seconds, scope?}`
  freezes. `ttl_seconds` is required, 60 to 43200 (12 h). `scope` is
  `{all_agents: true}` (the default), `{bots: [...]}` or `{backends: [...]}`.
  The result is 201 `{freeze}`. One live freeze per actor: a second one is 409
  `already_frozen` with the live freeze.
- **`POST /v1/admin/gates/{gate_id}/thaw`** with `{actor, override?}` thaws.
  - The owner thaws their own freeze. Another actor gets 403 `not_owner`
    unless `override` is set; BawtHub decides who may override, and the log
    records it.
  - The result is 200 `{freeze, released, override}`. `released` is false when
    the freeze was already released or had lapsed, so a repeated thaw is not
    an error.
  - Anything that isn't a freeze (a job gate or a user-Stop hold) is 404,
    even with `override` set.
  - A thaw that releases a freeze wakes the delivery dispatcher.

A freeze expires on the DB clock with the gate predicate, so a forgotten
freeze lifts on its own with nothing running. None of these routes is an
admission edge, so a freeze never blocks its own status or thaw. Freezes are
also listed in `GET /v1/ops/holds` (operator-owned, `job` null).

## Execution modes: process and isolated (TASK-1169 S4; not activated)

Every Docker operation row has an `execution_mode`. The approval pins it,
and a row moved to another mode needs a new approval.

- **`isolated`** runs the worker in its own container. This is how every
  Docker operation ran before S4, and the migration backfilled existing rows
  to it.
- **`process`** is the default for new rows. It runs the same pinned worker
  code as a bounded child of the ops service. The child has a scrubbed
  environment and rlimits, and its process group is killed at
  `timeout_seconds` + `LLM_BAWT_OPS_WORKER_KILL_GRACE`.

Both modes write the same request and receipt files. Release rows never
start a worker, so their mode is inert.

**Worker slots (S4b).** Process-mode jobs that are QUIESCING, DISPATCHING,
ACCEPTED or RUNNING hold a slot (`worker_slot_at`). There are at most
`LLM_BAWT_OPS_WORKER_CONCURRENCY` slots (default 4) across every dispatcher.
The check runs on PostgreSQL under one advisory lock, in the same transaction
as the claim or the quiesce open step.
- A job waiting for a slot stays QUEUED with no error, so its preflight
  deadline does not start.
- A quiesce job waits before any hold opens.
- Isolated jobs are not counted. Per-operation `max_concurrent` applies in
  both modes.

**Self-config spawn-hold ledger (TASK-1169; dormant prerequisite).** An
internal `claim_job(..., hold_process_spawns=True, process_child_count=0)` seam
can claim an isolated Docker job and stamp `process_spawn_hold_at` in the same
transaction. It refuses unknown/nonzero child counts, any active process slot,
another open hold, process-mode jobs and quiesce snapshots. The hold decision
and both ordinary/quiesce process-slot reservations share `ops-worker-slots`;
process jobs wait without taking a slot or opening a turn gate. Other isolated
claims remain available.

The hold persists across store/reconciler restarts. Legacy dormant holds end
with the job's terminal-state commit, retaining their timestamp for forensics;
prepared recovery-policy holds below instead require explicit verified release.
The plain
`process_spawn_held(conn)` read takes no advisory or row lock for the spawn-side
flock fence. This is **not yet complete spawn/drain safety**:
no current dispatcher requests a hold, no new operation is enabled, and the
fixed fresh drain probe/self-config action is not wired here. The future claim
caller must retain the exclusive receipt-volume flock while supplying its
fresh child observation and claiming; no Docker I/O runs inside the claim
transaction. This prerequisite alone does not permit ops-service recreation
or a process pilot.

**Spawn-side fence (TASK-1169; no hold action enabled).** Both initial process
launch and recovery respawn take `process-spawn.lock` in the configured receipt
root with `LOCK_SH | LOCK_NB`. They then use the authoritative plain store read,
without any worker-slot advisory lock, and retain the flock through revalidation,
intent publication, Popen and child registration. A busy/unavailable lock, missing
reader, unavailable database or active/unknown hold defers without a new spawn
intent, attempt, receipt or abandonment. Recovery reports `deferred`/no state
change, not LOST; the same request can proceed when the fence clears. Observing
live children/worker locks and existing receipts never requires an open fence.
The normal OpsService supplies its store reader; a separately constructed process
executor must supply `spawn_hold_reader` explicitly or spawning fails closed.
Readiness is not made unhealthy merely because a hold is active.

**Exclusive acquisition seam (TASK-1169; dormant).**
`exclusive_process_spawn_guard(..., acquire_deadline=<aware absolute datetime>)`
makes one `LOCK_EX | LOCK_NB` attempt on the same receipt-volume path. A busy or
unavailable fence raises `SpawnDeferred`; an expired acquisition budget raises
`SpawnFenceDeadlineExceeded`, including expiry during acquisition. A future
caller retries through its existing driver with the **same persisted deadline**,
not a fresh budget per attempt or restart. There is no blocking retry loop or
new scheduler, and no production caller currently invokes this helper. The
exclusive flock is retained through the caller's critical section and released
on every exit. This is an acquisition deadline only: it neither revokes an
acquired owner's authority nor proves that a Docker mutation has stopped.
It never changes a job, releases a durable hold, or supplies dead-holder recovery.

**Bounded UNKNOWN classification and durable quarantine (TASK-1169; dormant).**
`prepare_process_spawn_hold` pins a full target container ID, Compose project/service
labels and an aware absolute deadline once on a queued isolated job, **before**
exclusive-acquisition retries. It does not take a hold. Retries/restarts read that
same policy; it cannot be extended or retargeted. An expired policy cannot claim:
the claim takes operation, worker-slot and job-row locks in that order, then
checks the persisted deadline against fresh PostgreSQL wall time in its queued
CAS. Lock waits cannot preserve a stale transaction-time acquisition budget or
backdate the hold/dispatch stamps. A prepared job cannot dispatch through the
ordinary no-hold claim path. Any future enabled hold action must prepare this
policy first; the legacy dormant ledger seam remains for its existing tests,
not an alternative enabling path.

Once claimed, a prepared hold blocks **all process-mode slot admission and
initial/recovery spawns sharing this ledger/receipt root**, including after any
terminal state. Other isolated operations, observations and readiness remain
available. `classify_process_spawn_hold` is one bounded ledger step: before the
persisted deadline it reports `waiting`; at/after it an open holder becomes
`lost`/UNKNOWN, not replayed, and its quarantine remains durable. An already
terminal holder without verified release is quarantined immediately, without
rewriting its original result. A worker death, lost/unreadable receipt, timeout,
failed/unverified restore, PID disappearance or an empty flock never proves safe
resumption. A late original receipt cannot overwrite LOST or clear quarantine.

**Explicit verified release boundary.** `release_process_spawn_hold` retains EX
while a **trusted caller-supplied verifier** inspects outside the DB transaction,
then commits one immutable release record. The lock root must match the job's
immutable execution snapshot; an unrelated empty lock cannot substitute. There
is no default verifier, endpoint,
new approver role or enabled caller. The verifier must first establish the
applicable **existing exact-action authority**, match this job and pinned original
target identity, establish that no earlier accepted daemon mutation can still
act on the affected reconciler, and verify the intended healthy target/replacement
or a completed safe restore. A healthy-looking unrelated/reused-name target, raw
success flag, empty flock or dead PID is insufficient. Missing authority, uncertain
completion, unreadable receipts or failed verification must refuse and leave
quarantine intact; do not update the DB manually to manufacture a release.

The verifier returns identity-matched `verified_success`/`verified_restore`
evidence bound to an existing terminal known-outcome authority job and its exact
snapshot hash. Normal completion uses the original job; an UNKNOWN/LOST original
requires a separately authorized, verified recovery action. Store checks prevent
wrong-job/target/snapshot and unknown-authority releases; these checks consume
verification, **do not replace it or grant action authority**. Release preserves
the original terminal state, hold/deadline/target and quarantine stamps, plus an
audit reference to the authority job/approval. A new authorized recovery action
has its own acquisition deadline; it does not renew the original hold's deadline.

**Honest limits before enabling:** these internal seams bound acquisition attempts
and classification **when their existing driver runs**, not availability or
recovery while every reconciler is unavailable. No pump invokes classification,
no production verifier establishes the action-specific facts yet, and no
hold-taking/self-config action or process pilot is enabled. Future enabling must
wire the persisted policy, fixed fresh drain probe, isolated worker's exclusive
fence, classification driver and authoritative exact-action verifier. An unresolved
UNKNOWN quarantine intentionally blocks process work indefinitely until safe
recovery is established; there is no TTL-only auto-clear or automatic-availability
promise.

**Self-management (S4c).** The ops service identifies its own container by
its full ID and Compose project/service labels. It looks the container up
through `LLM_BAWT_OPS_APP_CONTAINER`, or `HOSTNAME`, which Docker sets to the
short ID by default. Every Docker job's targets are inspected at prepare and
again at every dispatch preflight. Matching is by full ID or by labels, never
by name, so an alias, an abbreviated ID or a recreated ops service all
match. The following are refused before any approval card, image pull, slot
or spawn:

| Code | When |
|---|---|
| `self_identity_unknown` | The ops service cannot identify its own container. Every Docker job is refused (fail closed). |
| `self_target_unverifiable` | A target that could be the ops service cannot be inspected. |
| `self_management_requires_isolated` | A process-mode job targets the ops service: the worker would die with it. Set the row to `isolated`. |
| `self_stop_unrecoverable` | `stop` or `remove` of the ops service, in either mode: nothing would be left to import the receipt. |

A recovery start (starting a never-started `created` worker container, or
respawning an unconfirmed process spawn) is a dispatch and re-runs these
checks first. Before any start attempt, a refusal is certain: the job ends
`failed`, nothing ran. After an earlier attempt that start may still run, so
a refusal ends the job `lost` (side effects unknown, not replayed), exactly like
an unconfirmed start. As on every `lost` path, a receipt the earlier start
writes later is not imported. `abandoned.json`, written in one atomic step and
checked under the submission lock before every start, is the only
never-start-again fence.

An isolated restart, recreate, config reconcile or image deploy/rollback of
the ops service is allowed. The worker container outlives the restart, and
the new ops service imports its receipt. The approval card says "Target is
the ops service itself".

## GPU voice guard and the fenced TTS restart (TASK-1171)

Starting or recreating BawtHub's Moshi `stt`/`tts` while video owns the GPU
puts two models on one card. `ops/gpu_guard.py` keeps every ops path from
doing that:

* **Deny by default on action.** Every action except `stop`, `pull` and
  `release_orchestrate` is gated when its target is Compose project `bawthub`,
  service `stt` or `tts`. A new action is gated until it is classified.
* **Target identity.** `start`/`restart` resolve through `target_selector`:
  the label form is read from the filters, the name forms from the container's
  live labels (`Executor.target_compose_identity`; the base executor refuses).
  Image and reconcile actions use their literal `compose_project`/
  `compose_service`, and the dispatch re-check also reads the named
  container's live labels. An identity that can't be read refuses with
  `gpu_guard_unverifiable`.
* **Creation.** `dispatch_job` refuses a gated job with
  `gpu_handoff_required` unless `create_fence` is a `GpuHandoffFence`, which
  only the handoff controller builds. No job row is written. This covers
  `ops_run`, approved admission and `POST /v1/ops/jobs` alike (both codes
  answer 409).
* **Dispatch.** After `preflight`, `_check_gpu_handoff` re-runs the guard live
  and requires the handoff row to still admit the job's idempotency key. A
  refusal is a preflight error: the job stays queued, unsubmitted, until the
  preflight deadline fails it.

Two fences exist. `voice_start` is check-only: a restore's own Moshi start,
key `gpu-handoff:{generation}:{slug}`, while that start is the pending action.
`tts_restart` begins the fence: from voice-owned idle with no video claims it
sets `phase=tts_restarting`, bumps the generation and records the key, in the
job-insert transaction. A replay of the same key reads the existing job; any
other key is refused (`tts_restart_in_progress`), as are handoff offers.

`GET /v1/media/local-video/handoff/tts-restart/{request_id}` is the only
releaser. `outcome` is `in_progress` (job not terminal), `held` (terminal,
fence kept, with `reason`), `released` or `refused` (no job). It releases on:
`failed` with `dispatched_at` null (never submitted); `succeeded` with exit 0
and start evidence; or `lost`/`timed_out`/`cancelled`/`failed` after dispatch
with start evidence. Start evidence is exactly one fresh, running, healthy
`bawthub.tts` instance on `/v1/health/services` whose `startedAt` is after the
job's `dispatched_at` and whose `restartCount` is 0 (an API start resets it; a
restart-policy restart doesn't). No timeout releases the fence; an operator
reads the job and the container.

## Deployment setup checklist (original TASK-861 setup; installed on echo)

The base compose app mounts Docker's socket and `./.logs:/app/.logs`; the dev
overlay mounts `./src:/app/src`. Do not guess host bind sources from a bridge
container. `docker-compose.ops.yml` adds a dedicated **named volume** without
altering existing compose hunks. The original implementation lacked a live
Docker check; the ops worker and receipt path are now deployed on echo. For a
new installation or topology change, verify each step below again.

An operator setting up a new installation must:

1. Inspect the current app image ID, current compose file list, Docker daemon,
   app mounts and networks. Verify the daemon is the one owning the target
   containers. Do not infer host bind paths from `/app/src` in a bridge.
2. Build `docker/Dockerfile.ops-worker` with `OPS_PYTHON_BASE` set to an
   operator-verified local Python image **tag** (check its image ID before build)
   or fully qualified `repository@sha256:...` reference. A bare `sha256:<image-id>`
   passed to `FROM` fails under BuildKit: it is interpreted as a registry image
   named `sha256` (TASK-1831). The Dockerfile COPYs worker modules; no pip/uv/apt
   install is required. Record the built worker's immutable image ID (or published
   digest) as `LLM_BAWT_OPS_WORKER_IMAGE`; a mutable tag is refused at dispatch.
3. Choose a dedicated per-stack volume name and set
   `LLM_BAWT_OPS_RECEIPT_VOLUME`. Build the CPU app image from the exact
   published commit, passing the full commit SHA as `SOURCE_SHA`, for example
   `git archive "$sha" | docker build --build-arg SOURCE_SHA="$sha" -f Dockerfile.app-cpu -t "$tag" -`.
   Set `LLM_BAWT_OPS_RECONCILER_IMAGE` to its immutable image ID/digest and
   `LLM_BAWT_OPS_RECONCILER_SOURCE_SHA` to that full SHA. Preserve historical
   images/volumes while jobs are active. When a release changes reconciler code
   or the Alembic graph, rebuild and repin the reconciler; restarting it will
   not load changes from the checkout.
4. Append `docker-compose.ops.yml` **last** to the existing compose configuration
   (preserve any dev/prod overlays). Review merged config before applying. The
   override mounts the volume at `/var/lib/llm-bawt-ops` in app and reconciler,
   and starts a separate `python -m llm_bawt.ops.reconciler` service. It uses
   the pinned image, `.env` DB configuration, default stack network and the app's
   read-only secret exports. The repository mount is used only for Git input:
   the entrypoint verifies the baked `src`, `alembic.ini` and `migrations` against
   the pinned Git commit before starting. It never imports from the checkout or
   compares against its moving HEAD. Keep the pinned commit available in the
   mounted repository and don't overlay any of the baked paths. Verify the
   merged Compose config before recreating the reconciler.
5. With explicit deployment permission, recreate **only** app and the new
   ops-reconciler service. Confirm the declared dependencies are already healthy,
   then name both services with
   `scripts/compose-secrets -- up -d --no-deps --no-build app ops-reconciler`
   (append the deployed Compose overlays before `up`). Never use plain
   `docker compose` here: it skips the bootstrap secrets, and the app
   crash-looped on an empty DB password (TASK-2765). Without `--no-deps`, an
   authorized worker repin also recreated Redis and interrupted the bridges
   (TASK-1831). A restart alone cannot add mounts/environment. A dependency
   change requires separate authorization; never recreate bridges/Redis as an
   implicit side effect. Applying the override/building images/creating volumes
   is an operator action, not performed by tests.
6. Verify both submitter containers' inspected `Mounts` contain the configured
   writable named volume at the exact configured root. The executor performs
   this check itself using `HOSTNAME` (or `LLM_BAWT_OPS_APP_CONTAINER` if the
   container has a custom hostname). The worker image must already exist;
   dispatch never implicitly pulls it or creates a misspelled volume.
7. Run staged non-self-affecting smoke operations, then explicitly approved
   self-restart tests. Confirm accepted/running state, app-independent worker,
   receipt survival and DB reconciliation. The SQLite/fake-Docker tests are
   strong regression evidence, **not proof of live Docker survival**.

The worker is launched with no network, read-only rootfs, dropped capabilities,
no-new-privileges, bounded memory/PIDs and restart policy `no`. It receives only
the receipt volume and Docker socket, not DB credentials, app source mounts, or
app environment. The reconciler has DB access and needs the app's Docker SDK;
the standalone worker uses only Python's standard library. No Python dependency
changes are required.

Retain receipts/requests and exited worker containers until the job is terminal
and audit retention allows removal. No automatic Docker/volume garbage collector
is included. `compose down -v`, daemon-wide pruning, volume loss, host power loss,
manual receipt edits and disk-full conditions are not covered by an exactly-once
claim. Receipts contain resolved arguments (possibly secrets); restrict volume
access and backups. Public job JSON uses schema-sensitive argument redaction;
operator revision endpoints intentionally expose operator configuration.

## Internal ops health API (TASK-1157)

The **ops-reconciler process** owns Docker health inspection. The frontend health
aggregator consumes `http://ops-reconciler:8650`; it does not need Docker socket
permissions for monitoring. Port 8650 is exposed only on the Compose network:
no host publish, public proxy route, arbitrary target selector or Docker proxy.
The app executor and the frontend socket mounts were later removed (TASK-1169 S3,
TASK-1170, activated in TASK-1173).

The fixed GET-only contract (`ops/health_http.py`):

* `GET /health/live` → HTTP 200, `{"status":"ok"}` while HTTP is listening,
  independently of DB, Docker, collector or reconciler progress.
* `GET /health/ready` → `{status,checkedAt,checks:[{name,status,reason}]}`.
  Status is `ok|degraded|down`; only `ok` gets HTTP 200, otherwise 503. Checks:
  `database`, `docker`, `ops.executor`, `reconciler.loop`. Reasons are fixed
  sanitized messages or null, never exception text/DSNs/Docker response bodies.
* `GET /v1/health/containers` → `{schemaVersion:1,checkedAt,status,reason,containers}`.
  Each container is **only** `{name,state,health,startedAt}`. Exact Docker names
  lose their leading slash. State is `created|running|paused|restarting|removing|exited|dead`;
  health is `healthy|unhealthy|starting|null`; startedAt is timezone-bearing ISO
  or null for never-started containers. No IDs, env, mount details, logs, labels,
  image/config metadata or ports are returned. Healthy inventory gets 200/`ok`;
  unavailable/malformed/over-budget/stale inventory gets 503/`down`, a fixed
  reason, and an empty list. An unsuccessful empty list is **not** evidence a
  configured target is absent. No partial inventory is advertised as complete.
  Kept as-is for existing consumers until TASK-1170 moves them to services.
* `GET /v1/health/services` and `GET /v1/health/services/{project}.{service}`
  (TASK-1169 S1c/S2a) → `{schemaVersion:1,observedAt,inventoryObservedAt,catalogObservedAt,fresh,
  inventoryFresh,catalogFresh,reason,unlabeledCount,services}` (the single form has `service`
  instead of `services`). The service set is every service **enabled** catalog
  operations target together with every Compose service the inventory
  observes (S2a). An op targets a fixed `compose_project`+`compose_service`,
  or one entry per value of the bounded `enum` on the argument a
  `compose_service_from_arg` op names. A dynamic selector without a bounded
  enum contributes nothing, never "all services"; name-only
  (`container_name`) and release ops contribute nothing. Each service is
  `{id,project,service,instances,capabilities}`:
  * `instances` lists `{instanceId,name,state,health,startedAt,restartCount}`
    for the containers whose Compose labels match. `restartCount` is Docker's
    `RestartCount`: restart-policy restarts since the last API start or
    restart, which resets it to 0 (TASK-1171). An ill-typed value fails the
    inventory closed; `/v1/health/containers` rows don't carry it. `instanceId` is
    `sha256(Docker Id)[:16]`; a recreate changes it, so a consumer treats a
    changed id as replacement. `[]` means observed and none present; `null`
    means the inventory is not fresh (unknown). Raw IDs and label maps are
    never returned. Zero, many or `null` instances are the consumer's
    refusal cases, not something this route resolves.
  * `capabilities` lists `{operation,action,args}`; `args` holds the enum
    selector (`{"service":"crawl4ai"}`) or is `{}`. A service no enabled op
    targets has `[]`; `null` means the catalog is not fresh (actions unknown).

  `fresh` (and HTTP 200) needs a fresh inventory **and** a fresh catalog
  snapshot; otherwise 503 with `reason`, and `inventoryFresh`/`catalogFresh`
  say which half is usable. A stale catalog keeps the **observed** services,
  with real `instances` and `capabilities:null` (catalogued services with no
  instance are not knowable then and are omitted). A stale inventory keeps the
  catalogued services with `instances:null` and `unlabeledCount:null`. Both
  stale: `services` (or `service`) is `null`. Containers without valid Compose
  labels are not listed, only counted in `unlabeledCount`. On a fresh response
  an id in neither set is 404 `{"error":"not found"}`; when not fresh, an id
  missing from the usable half is unknown, so 503 with `service:null`. Only the
  exact `<project>.<service>` grammar of `ops/service_identity.py` routes,
  with no query string. `observedAt` is the older of the two sample starts;
  `inventoryObservedAt` and `catalogObservedAt` are each half's own sample
  start. A consumer that trusts instances judges age by `inventoryObservedAt`,
  so an aged catalog never discards a fresh inventory (S2a r1 B1).
  The catalog is read by the database worker each tick (read-only, 2s
  statement timeout; at most 500 enabled ops, 256 services, 512 capabilities
  and 120 KiB of rendered catalog, else the whole catalog sample fails
  closed). The union is bounded again on read: more than 256 services or a
  rendered list over 511 KiB fails the inventory half closed (`reason`
  `service inventory exceeds bounded snapshot`, catalogued services only,
  `instances:null`) rather than truncating, so the body stays under the
  consumers' 512 KiB. A malformed op only drops itself. It is not a readiness
  check:
  `/health/ready` keeps its four checks.

`checkedAt` is the collection **start**, not HTTP request time or completion.
Readiness uses the oldest contributing sample. The first startup snapshot is
`down`/`not yet collected`. Samples older than 30 seconds (monotonic or wall
clock) or more than 5 seconds in the future fail closed on **every GET**, even
if collection hangs after previously publishing success. Container observations
remain independently usable when DB/reconciler readiness is down. Consumers
should also enforce timestamp freshness; a critical ops-health row describes
collector failures, while affected target rows should say observation unavailable
rather than falsely report containers down.

A fixed HTTP worker reads immutable cached samples and never performs DB/Docker
I/O, schema work, job-status reads, preflight, dispatch, or reconciliation.
Separate fixed workers collect DB and Docker data on a 5-second cadence and run
the actual reconciler loop. Successful/failed **real ticks**, not synthetic timer
heartbeats, update loop health. A successful tick taking over 30 seconds is stale
from its start, not newly healthy. Reconcile cadence remains controlled by
`LLM_BAWT_OPS_RECONCILE_INTERVAL` (default 5s); intervals at/above the 30s freshness
window intentionally cannot sustain continuously-ready observations.

Docker RPC timeout is 2s; inventory has a 15s overall acceptance budget and a
1000-container cap. One list plus one inspect per observed container supplies
accurate start/health fields. Oversize/duplicate/malformed inventories, including
containers disappearing before inspection, fail closed and retry on the next
sample. This is not an atomic Docker snapshot; changes after collection are
observed on a later sample. Readiness reuses the executor's
read-only prerequisite checks, **not** `preflight()` (which can pull images for
some actions). The shared DB pool is reused with a read-only `SELECT 1` transaction
and 2s statement/lock timeout. Pool/connect/driver stalls are contained to one
collector: no retry-thread fan-out; stale detection is the backstop, not a claim
that Python can forcibly cancel a blocked driver call.

SIGTERM/SIGINT mark readiness down, stop polling and close HTTP. The HTTP worker
join is bounded to 2s; collector/reconciler joins share another 2s bound. Stuck
workers are daemon threads and cannot prevent process exit. Docker inventory
and executor prerequisites share one collector: a stuck prerequisite eventually
expires inventory too, without blocking HTTP or the DB collector. The Compose
readiness healthcheck replaces the inherited app-port probe.
Adding this listener/healthcheck is a reviewed source/Compose change, **not**
authorization to restart or recreate any service. Verify it with fake adapters
and local loopback HTTP tests first; activation requires its own authorization.

Frozen producer contract: `tests/fixtures/ops_health_v1.json` contains synthetic
`ready` and `inventory` payloads plus a fixed `now` for consumer tests (not live
container evidence). `test_frozen_cross_stack_fixture_is_real_producer_output`
asserts exact equality against collector/state output. Run
`.venv/bin/python -m pytest tests/test_ops_*.py -q` for the ops regressions.

## Digest-bound image deploy/rollback (TASK-997)

Two fixed actions extend the same worker; they are **not** a generic image
runner. `deploy_image` / `rollback_image` specs pin `container_name`,
`compose_project`/`compose_service`, `image_repository` (`ghcr.io/...`),
`github_repository`, `workflow_path`, `canonical_branch` and
`health_timeout_seconds`; selector arguments are rejected
(`executor.validate_image_spec`). Seeds `bawthub.deploy-prod-image` and
`bawthub.rollback-prod-image` ship **disabled** with dedicated
`require_approval` policies (orders 7/8), separate from the GitHub build
approval (`workflow_dispatch` of `.github/workflows/release-frontend.yml`).

Before an approval snapshot exists, `prepare_invocation` binds (module
`ops/release.py`):

* **deploy** args `workflow_run_id`, `digest`, `source_sha`, `version` (regex
  re-checked in code). `GitHubReleaseVerifier` requires the run to be a
  completed, successful `workflow_dispatch` of the pinned workflow on the
  canonical branch in the pinned repo; its single `release-receipt` artifact
  (`bawthub.release-receipt/v1`, `status: complete`) must equal the args, with
  `base_sha` = the run head SHA; tag `v<version>` (annotated tags peeled) must
  resolve to `source_sha`. The signed artifact redirect is followed WITHOUT the
  GitHub token. The token is the DB-stored `github-release` provider credential,
  read per verification. Any failure → `release_unverified`; no snapshot, no job.
* **rollback** arg `deploy_job_id`: a SUCCEEDED deploy of the same target with
  a complete deployment record; its `previous` image becomes the target.
* both: a compare-and-swap on the image the target runs now
  (`expected_current_image_id` / `from_image_id`). `_verify_snapshot` rejects a
  release/rollback binding that disagrees with the args or appears on an
  ordinary operation.

Deploy preflight (app side, `DockerExecutor.ensure_release_image`) pulls
`repo@digest` with the DB-stored `ghcr-pull` provider credential when it is not
already local. Pulling touches no container; a missing credential or failed pull
leaves the job QUEUED with the reason visible. The worker holds no credential.

The worker (`ops/image_deploy.py`, stdlib only) takes a per-target flock
(`<receipt volume>/.target-locks`), re-checks Compose identity and the CAS,
refuses (known, nothing changed) if the approved image is not on the daemon,
requires the `RepoDigest` and release labels to match, then creates a clone of
the live container (Compose labels/env/host config/networks preserved, old
image's labels/env/cmd not carried), stops and renames the old one to
`-prev-<job>`, starts the new one, waits for Docker health and verifies
`/api/health` reports `healthy` and the approved baked release. On any failure
after the stop it restores the previous container; a verified restore is a
known `failed`, an unverified restore is `lost` (never retried). Rollback never
pulls. The receipt `output_tail` is a JSON deployment record
(`llm-bawt.ops.image-deploy/v1`), surfaced as `job.deployment` in the API.

Activation checklist (echo activated 2026-10-03; recheck for a new
installation, not permission for another deployment):

1. Rebuild the worker image (it now COPYs `worker.py` + `image_deploy.py` into
   `/ops/`) and update `LLM_BAWT_OPS_WORKER_IMAGE`. Old queued jobs keep their
   snapshotted image.
2. Connect two provider credentials (encrypted in the CredentialStore; Providers
   UI or `POST /v1/providers/{id}/connect/api-key`, validated against GitHub):
   `github-release` — fine-grained, Actions:read + Contents:read on
   `bawthub/bawthub` only; `ghcr-pull` — classic, `read:packages` only (ghcr.io
   rejects fine-grained tokens; the GitHub login becomes the registry user).
   No new env var is needed for connection changes. The reconciler must have the
   existing app encryption key mounted read-only before it can use these tokens.
3. Reload the app with the ops worker configuration, review the seeded rows and
   policies, then enable — each a separate explicit decision.

On echo both operations are enabled. The first approved deploy (v0.1.58, run
`37079842420`, job `e728475475c0433ba72c83a42bd5381f`) succeeded. No live
rollback has been verified; a rollback needs its own explicit request and
approval, not an automatic test of the enabled action.

### CI-published images, row health probes and the hardened profile (TASK-1801; not activated)

`bawthub.deploy-pocket-tts` / `bawthub.rollback-pocket-tts` /
`bawthub.reconcile-pocket-tts-config` reuse the same worker for the CPU
pocket-tts worker. They seed **disabled** with `require_approval` policies.

* **Binding `ci_publish`.** A deploy spec with `binding: "ci_publish"` binds to
  the image publish run, not a release row. Its args are exactly
  `workflow_run_id`, `source_sha` and `digest`. `GitHubReleaseVerifier.verify_publish`
  requires:
  * the run is a completed, successful run of `workflow_path` on the canonical
    branch;
  * its attempt-specific `<image>-publish-receipt-<attempt>` artifact
    (`bawthub.image-publish-receipt/v1`) equals the args;
  * for a `workflow_dispatch` run (on-demand publishing, TASK-2075): the receipt
    names no `trigger_run_id`, and GitHub's compare shows the canonical branch
    contains `source_sha`;
  * for a legacy `workflow_run` run: the receipt's `trigger_run_id` is a
    completed, successful `push` run of the spec's `trigger_workflow_path` on the
    canonical branch, in the same repository and head repository, whose
    `head_sha` is `source_sha`.

  A publish run's own `head_sha` is the branch head when it started, not the
  commit it built, so it is never compared. `trigger_workflow_path` is
  required for `ci_publish` and refused on any other spec; only legacy runs use
  it. The image's labels
  (`com.bawthub.release.schema=1`, `org.opencontainers.image.version`
  `sha-<sha>`, `.revision`, `com.bawthub.release.workflow-run-id`) are checked
  before the swap, as for frontend releases.
* **`health_probe`** (required on every image, config and routing spec, TASK-1811):
  * `{"type": "docker_health"}`: the container's own healthcheck, plus the
    running image ID and its release labels;
  * `{"type": "http_exec", "port", "path"}`: an in-container GET.

  The app refuses a row or dispatch without one, and so does the worker.
  The app refuses a probe spec on a worker without
  `llm-bawt.ops.health-probe="1"`.
* **`compose_config.profile: "pinned-hardened"`** models `cpus`, `mem_limit`
  and `memswap_limit`, `pids_limit`, `read_only`, `cap_drop`, `security_opt`
  and `tmpfs` as drift. It needs a worker labelled
  `llm-bawt.ops.hardened-profile="1"`.

Activation order:
1. Rebuild the worker with a verified local base tag or qualified image digest
   (not a bare sha256 image ID) and confirm both labels. The operator approves
   the `LLM_BAWT_OPS_WORKER_IMAGE` repin; after verifying dependencies are healthy,
   recreate **only** app and ops-reconciler with `scripts/compose-secrets --
   up -d --no-deps --no-build app ops-reconciler`, never plain `docker compose` (using the deployed Compose overlays). Check that source is
   at a clean published HEAD before any bind-mounted service recreation.
2. Immediately after the repin, PATCH every frontend image row with
   `health_probe {"type":"http_exec","port":3000,"path":"/api/health"}`, and
   re-file any pending frontend cards. Until that PATCH lands, the new worker
   refuses the unpatched rows.
3. Seed-defaults inserts only missing rows. Review the pocket rows and their
   policies, enable them, and reload the policies.
4. The first deploy's preflight pull checks GHCR access.

Images are published on demand (TASK-2075); main pushes build none. To deploy
a commit, dispatch the publisher for it, wait for the run, then file the deploy
with that run's ID and the digest its receipt reports:

```sh
gh workflow run publish-tenant-voice.yml -R bawthub/bawthub-private -f sha=<SHA on main>
gh run list -R bawthub/bawthub-private -w publish-tenant-voice.yml -e workflow_dispatch -L 1
gh run watch <run-id> -R bawthub/bawthub-private --exit-status
gh run download <run-id> -R bawthub/bawthub-private -n pocket-tts-publish-receipt-<attempt>
```

The workflow refuses a SHA its canonical branch doesn't contain. Any commit on
main can be published, including one that was never a push tip.

A container still on the local `bawthub-pocket-tts:local` build carries no
release labels, so the reconcile can't adopt it. If the first deploy reports
`config_drift`, nothing has changed. The adoption path is the operator's
BawtHub `make pocket-up BAWTHUB_POCKET_TTS_IMAGE=<repo>@<verified digest>`.

## Durable one-command BawtHub release orchestration (TASK-1030)

`bawthub.release-prod` is a typed release executor operation. It is not a shell,
SSH, Make, Docker-build, or generic GitHub executor. One approved call starts one
durable parent ops job and one `ops_release_runs` row. The caller supplies only:

```json
{
  "operation": "bawthub.release-prod",
  "args": {
    "release_task": "TASK-N",
    "bump": "patch"
  },
  "idempotency_key": "stable-logical-release-key"
}
```

`bump` defaults to `patch`. The agent does
not dispatch Actions, find a run, download a receipt, transcribe a digest, create
a deploy job, poll either job, or recover a partial release. The parent job stays
active while the server-owned coordinator advances this lifecycle:

```text
PREFLIGHT -> DISPATCHING_BUILD -> BUILDING
          -> BUILD_FAILED_SAFE | BUILD_PARTIAL | BUILD_COMPLETE
BUILD_COMPLETE -> AWAITING_DEPLOY_APPROVAL -> DEPLOYING
               -> DEPLOYED | DEPLOY_FAILED_RESTORED
any uncertain external side effect -> LOST_REQUIRES_INSPECTION
```

The release run is the orchestration source of truth and has append-only events,
a lease/claim for multi-process reconciliation, the parent ops job id, a unique
`release_request_id`, exact remote source SHA, GitHub workflow run/attempt,
verified receipt, deployability, deployment approval id, and child deploy
job id. Transitions are compare-and-swap updates. State is persisted before each
external side effect. App or reconciler restarts resume from the row; agent polling
is never the scheduler.

### Build authorization, source authority, and dispatch correlation

The ordinary fail-closed `ops_run` approval is the **build/release authorization**.
Before that approval is shown, read-only preflight resolves the canonical remote
BawtHub branch head through a dedicated `github-release-dispatch` credential.
Echo working trees are not consulted: dirty, ahead, behind, divergent, or absent
local clones cannot alter a remote release. The immutable approval snapshot
includes that SHA and the release plan. A release never reads or tags llm-bawt.

GitHub `workflow_dispatch` does not return a run id. The coordinator therefore
creates one unique `release_request_id`, passes it as a workflow input, requires it
in the workflow `run-name` and receipt, and persists dispatch intent before the
HTTP request. A missing/ambiguous dispatch response is reconciled by that exact
correlation before any retry. Zero matches remains pending or fails safe after a
bounded window; multiple matches are `LOST_REQUIRES_INSPECTION`. Never redispatch
merely because the run id was not returned.

Workflow receipts are attempt-aware and bind request id, repository, workflow,
run id, run attempt, source SHA, semantic version/tag and image digest. The
coordinator verifies this identity before a release becomes deployable. A rerun
uses GitHub's rerun-failed-jobs API only for a classified-safe failed job and stays
on the same release row, run id, version and tag. It never dispatches a second
workflow and never increments semver again. Only a `complete` receipt is
deployable. Recovery never runs `make rebuild-prod`, `make snapshot-rebuild`, or
`make -o version-release snapshot-rebuild`.

### Separate server-owned deployment approval

A verified deployable build creates a second, deterministic approval request of
kind `orchestration`. It is bound to the release run and the canonical invocation:

```json
{
  "operation": "bawthub.deploy-prod-image",
  "args": {"release_run_id": "<durable-release-id>"}
}
```

This is the separate **production deployment authorization**. It is always
required by the coordinator and rendered in the existing approval UI; agent
`ops_run` calls still go through the compiled approval-policy bundle. It has no MCP execution claim, bridge grant, synthetic agent turn, or
continuation outbox. The first terminal human decision wins. Denial/cancellation
leaves the verified release undeployed and terminates the parent safely.

Approval lets the coordinator create exactly one child
`bawthub.deploy-prod-image` job with a deterministic idempotency key. The existing
credential-free, network-disabled Docker worker remains the only production
mutator. Its release verifier loads the stored release by `release_run_id` and
re-verifies the frozen receipt binding; agents no longer supply workflow run id,
digest, SHA, or version. A known failed deployment with verified restoration maps
to `DEPLOY_FAILED_RESTORED`; an ambiguous deploy remains
`LOST_REQUIRES_INSPECTION` and is never blindly retried. Parent success requires
the child job to succeed and final production health/identity to equal the
approved SHA, version, digest and workflow run.

The Actions credential is separate from `github-release` (read-only verification)
and `ghcr-pull` (registry pull). It is least-privilege Actions read/write plus
Contents read on the release repositories. The release executor runs in the
reconciler (the app is admission-only since TASK-1169 S3); no GitHub credential enters the Docker
worker. The operation ships disabled. Implementation, catalog activation, each
build approval, and each deployment approval are distinct decisions; implementing
this contract authorizes no live release.

## Approval integration

Trusted interception calls:

```python
snapshot = ops.prepare_invocation(operation_slug, args)
# Persist snapshot with approval request BEFORE presenting approval.
ops.dispatch_job(operation_slug=operation_slug, args=args,
                 idempotency_key=stable_key, approved_snapshot=snapshot, ...)
```

`prepare_invocation` returns detached JSON with `snapshot_version`, full
`operation` (`version`, `script_hash`, exact `command_script`, schema/default JSON,
all settings and attribution), parsed `spec`, `schema`, `defaults`, `input_args`,
`resolved_args`, `execution` (including immutable worker image and receipt
configuration), and `snapshot_hash` (canonical-JSON SHA256). Hash checking detects
corruption; it is **not authorization**. The snapshot must come from persisted
trusted approval context, never a caller-supplied tool field.

`ApprovedCallerContext.approved_snapshot` is the integration field read by
`ops_tools`; the public `ops_run` signature does not accept snapshots. An approved
context missing this snapshot is rejected: pre-migration approvals need fresh
approval, never silent execution of today's catalog. Contextvars
are captured/propagated before offloading blocking DB/Docker work with
`asyncio.to_thread`. A valid approved snapshot executes the old revision despite
later edits, but current disabled/soft-deleted state vetoes new dispatch. Existing
idempotent replay remains a read even if the operation was subsequently disabled.

No explicit key means a new UUID on every direct invocation. The same explicit
key + identical original operation/input returns the original job (including
queued jobs), without re-dispatch. A different payload or approved snapshot with
that key raises `idempotency_conflict`. An approved call with no explicit key uses
its trusted approval request ID. This is global key uniqueness, so integrations
should namespace their own explicit keys.

## API and migrations

- `GET /v1/ops/operations` and `/v1/ops/jobs` accept `limit` (1..200) and
  nonnegative `offset`; responses are `{operations|jobs, total, limit, offset}`.
  `total` is the count for the filters, not the current page length.
- Dispatch responses include both `id` and compatibility alias `job_id`.
- Direct HTTP dispatch accepts `actor`, `caller_user_id`, `caller_bot_id`,
  `caller_turn_id`, `caller_session_key` under the existing trusted LAN operator
  model. Backend is `http-operator`; no new global authorization layer is added.
- CRUD accepts operator `actor`; enable/delete are revisioned. Slugs are immutable
  to preserve invocation/history identity. Nullable fields can be cleared with
  explicit JSON null. Invalid schema/default/limits/spec updates are atomic errors.
- `GET /v1/ops/operations/{slug}/revisions` returns full historical configuration,
  actor and timestamp in `{revisions, total, limit, offset}`.
- Bootstrap safely adds nullable `invocation_snapshot_json`, `request_payload_json`,
  `caller_actor` to existing jobs and creates `ops_operation_revisions`; captures
  only the existing current revision as baseline. Earlier historical revisions
  cannot be reconstructed and are not fabricated. Legacy active jobs without
  snapshots reconcile to lost; never execute them using today's catalog.
- The supported schema subset is explicit; malformed/unsupported keywords are
  rejected rather than ignored. Empty `{}` means no args; objects are closed
  unless `additionalProperties: true` is explicit. Declared properties still
  retain their required/type/value checks inside an open object. Array
  items/types and numeric/string constraints are checked. Defaults
  must themselves be valid declared values; required caller fields can remain
  absent in the defaults object.
