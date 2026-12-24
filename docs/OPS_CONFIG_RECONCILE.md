# Compose configuration drift guard and same-image reconcile (TASK-1518)

## Status

**Code only; not activated.** The guard and the operation need a rebuilt ops
worker image and a catalog update (see [Activation](#activation-order)). A
running app keeps its earlier behaviour until it restarts on this code. From that
restart until activation steps 2–4 are done, production deploys are **refused**
(the live deploy row has no `compose_config`, and an unrebuilt worker lacks the
capability label). Treat any app restart as the start of activation.

## Problem

`deploy_image` clones the running container forward with a new image. Anything
the container was last *created* with (environment, labels, mounts, networks,
restart policy) is carried as-is. If the Compose files changed since then, every
deploy silently keeps the stale configuration, and nothing reports it.

## The Compose renderer

Neither the app image nor the stdlib-only worker ships the Compose CLI or the
project files. Both ask the Docker daemon to run a **digest-pinned Docker CLI
image** (`compose_config.renderer_image`) as a sealed one-shot container
(`ops/compose_render.py`):

- no network, no Docker socket, read-only root filesystem, all capabilities
  dropped, `no-new-privileges`, memory and PID limits;
- log driver `none`, so rendered values never reach daemon logs. Output is read
  once through `attach`, and the container is removed in every outcome;
- exactly one read-only bind: the project's Compose working directory at the
  same path, so relative paths and the project `.env` resolve as they do for the
  operator. File names come from the target container's
  `com.docker.compose.project.working_dir`/`config_files` labels (which must be
  valid) and must equal the spec's `compose_files` basenames in order. The
  directory is the `working_dir` shared by every *other* running container of
  the same Compose project; containers without a `working_dir` label (ops
  workers, one-off runs of an image carrying the project label) are ignored,
  and `config_files` differences between containers are not compared. No such
  sibling, or siblings that disagree, refuses with `compose_source_unresolved`
  — a single-container project cannot be reconciled. When the target was
  created from a different directory, drift includes
  `compose_source:<actual>-><desired>` and the recreate (same image) stamps the
  new directory; a bind under the old directory may move to the same relative
  path in the new one, any other bind source change still refuses
  `mount_source_changed`. No host path lives in a seed;
- fixed argv (`compose -p <project> -f … config --format json <service>`, then
  `config --hash <service>`) and one injected variable: the pinned image
  reference, under `compose_config.image_variable`.

Renderer stderr is never echoed. An unset-variable warning yields
`unset_compose_variable` with the variable **names**; any other stderr yields
`renderer_warning`; a non-zero exit yields `renderer_failed`. An unset variable
fails closed: the operator's shell may have supplied it when the target was
created, and the renderer cannot reproduce that shell. Put such variables in the
project `.env`.

The renderer image is public; the app pulls it anonymously in preflight when it
is absent (`renderer_image_missing` if that fails). Workers never pull.

## What is compared

`ops/compose_config.py` translates the rendered service for an **allowlist** of
keys: `command`/`entrypoint` (must be null), `environment`, `extra_hosts`,
`image` (must equal the pinned ref), `labels`, `networks` (no per-network
settings), `pull_policy` (`missing`/`never`), `restart` and `volumes` (bind or
named volume, `read_only`, `bind.create_host_path`). Any other key refuses with
`unsupported_compose_key: <names>`, so an operation can never apply a privilege
or setting it does not model. Unmodelled fields (ports, devices, user, …) are
carried from the running container exactly as a plain deploy would.

Both sides are projected onto environment, labels, mounts, networks, extra hosts
and restart policy. Values the image supplies, and Compose/ops bookkeeping labels
(`com.docker.compose.*`, `llm-bawt.ops.*`), are dropped on both sides. Drift is
reported as names only: `env:+KEY`, `env:-KEY`, `env:~KEY`, `label:…`,
`mount:±/path`, `network:±name`, `extra_hosts:~`, `restart:~`. Values never
appear in errors, approvals, receipts or job output.

## Deploy guard

`deploy_image` specs now require `compose_config` (`validate_image_spec`);
`rollback_image` accepts but never checks it, so a rollback stays possible under
drift.

- **Approval** (`OpsService.prepare_invocation`): the deploy is checked at the
  verified release's `repo@digest`. Drift refuses with `config_drift` and the
  names; no approval card is shown.
- **Release approval** (`ReleaseExecutor.approval_source`): checked at the
  running ref, since the new digest does not exist yet. A release whose deploy
  would refuse is never approved.
- **Release deploy step**: if drift appears after the release was authorized,
  the deploy prepare fails, the coordinator records `deploy_unverifiable`, and
  after `DEPLOY_PREP_WINDOW` (30 min) declines the release.
- **Worker** (authoritative, under the per-target lock): re-renders at the new
  ref and refuses (`config_drift`, known outcome, nothing changed) before
  creating anything. On success the clone carries
  `com.docker.compose.config-hash` equal to Compose's own hash, so a later
  `compose up` does not recreate the target.
- **Preflight** checks only cheap prerequisites (worker capability, renderer
  image); it never renders, so a queued job does not churn renderer containers.

## `bawthub.recreate-prod-frontend`

A disabled-by-default Docker operation with **no arguments**
(`reconcile_frontend_config`, `ops/config_reconcile.py`). It recreates the
target from its rendered Compose service at the **same pinned image**: no build,
no pull.

The approval binds the container ID, image ID and ref, the Compose source, a
fingerprint of everything a clone would carry (`current_config_hash`), a hash of
the rendered desired configuration (`desired_hash`, values hashed only), the
rendered Compose hash, drift names, the mount list after reconcile, the baked
release identity, and `display_values`. A display value is shown only on an exact
match of the spec's closed enum (`<unset>` or `<unexpected value>` otherwise).
The approval card (`approval_text`) shows names, mounts and those enum values.

The worker re-renders and recomputes the whole binding under the per-target lock.
Any difference refuses with `config_changed_since_approval (<fields>)` and
nothing changes. A stopped or unhealthy target is refused. With drift it swaps
through the shared deploy machinery (Docker health, release identity, restore on
failure; a failed restore is an unknown outcome). Without drift it verifies only.
After success it reports mode, uid and gid (never contents) of each `stat_paths`
entry. Receipts use `llm-bawt.ops.config-reconcile/v1`.

## Worker capability

The worker image must carry `llm-bawt.ops.config-reconcile="1"`
(`docker/Dockerfile.ops-worker`). Without it the app refuses both the reconcile
operation and every deploy with `config_reconcile_unavailable`, at approval and
in preflight: an older worker would deploy without the guard.

## Activation order

Each step needs the operator's authorization; none is a catalog action. **Do not touch
bridges or Redis.**

1. Make sure every variable the Compose files interpolate is set in the project
   `.env` (the renderer refuses unset variables by name).
2. Build `docker/Dockerfile.ops-worker`, confirm the label, and repin
   `LLM_BAWT_OPS_WORKER_IMAGE` for app and ops-reconciler.
3. Recreate app and ops-reconciler.
4. PATCH the live `bawthub.deploy-prod-image` row to add `compose_config` (seeds
   never update existing rows). Between steps 3 and 4 the deploy is refused, and
   the old app rejects the key, so keep this order and keep the gap short.
5. Create `bawthub.recreate-prod-frontend` disabled through the operator API,
   install and preview its `require_approval` policy, reload policies, and enable
   it only with approval. Run it through `ops_run` if a deploy reports drift.

## App and tagged kinds

To recreate several services under one approval, use
`llm-bawt.operation-sequence`: it runs the rows below in order and stops at the
first failure.

- **App kind** (`reconcile_app_config`, `ops/app_config_reconcile.py`): a
  Compose-built service with a bind-mounted source checkout. The checkout must be
  exactly the published branch head (source guard). The image is bound by ID,
  never by tag. Current rows: `llm-bawt.recreate-app` and
  `llm-bawt.recreate-claude-code-bridge`. The native
  `reconcile-codex-bridge-config` row was retired with that mansion service
  (TASK-2117).
  For a bridge, the source guard
  binds only the bridge's own source. The agents it hosts run code from the
  mounted workspace by design, so that workspace is not guarded.
  An app-kind target is always recreated, including when Compose configuration
  already matches: config and on-disk source checks cannot prove which source
  its existing process loaded. Every recreate uses the same source recheck,
  same-image swap, health verification and rollback path.
  Approval text makes the restart explicit; receipts carry
  `source_reload_required` with the approved `source_commit` and new container
  identity. This does not claim a startup SHA on `/health` or an immutable mount.
  Restoring the previous container restarts it against the current bind mount;
  its earlier in-memory source cannot be recovered by a container rollback.
  Existing catalog rows are not updated by seeds. Activation must update their
  descriptions and enable their existing appropriate quiesce scope before use;
  bridge recreation ends every agent session it hosts, even with no config drift.
- **Tagged kind** (`reconcile_tagged_config`, `ops/tagged_config_reconcile.py`):
  a service that runs a public image by moving tag (Crawl4AI,
  `llm-bawt.recreate-crawl4ai`). It binds and swaps to the **running
  image ID** and never re-resolves the tag, so a reconcile is never an upgrade. A
  tag that now names another local image shows on the card as `image_tag_moved`
  and is not drift. It renders with the pinned process profile
  (`container_name`, `depends_on`, `entrypoint`/`command`, published ports,
  `tmpfs` added to the keys above) and inherits the image's own healthcheck.

Both kinds check `depends_on` as a precondition and verify the target's own
in-container health URL. A failed verify restores the previous container.

### Worker labels

The app refuses an action unless the configured worker image carries each label
it needs (`CONFIG_WORKER_LABELS`, `ops/executor.py`):

| Action | Labels |
|---|---|
| `reconcile_frontend_config`, `deploy_image` | `config-reconcile` |
| `reconcile_app_config` | `app-config-reconcile`, `app-source-guard`, `built-profile-v2` |
| `reconcile_tagged_config` | `config-reconcile`, `process-profile-v3` |
| `reconcile_dev_config` | `config-reconcile`, `process-profile-v3`, `dev-config-reconcile` |

All are `llm-bawt.ops.<name>="1"` in `docker/Dockerfile.ops-worker`.

### Activation

Each step needs the operator's authorization.

1. Rebuild and repin the ops worker (as in the activation order above), then
   recreate app and ops-reconciler.
2. Insert the target rows disabled (seeds never update existing rows), install and
   preview each row's `require_approval` policy, then enable it.

## Dev frontend kind (TASK-1649)

`bawthub.recreate-dev-frontend` (`reconcile_dev_config`,
`ops/dev_config_reconcile.py`) recreates the BawtHub hot-reload dev frontend
from its own Compose service at the **same running image**. It never builds or
pulls, and it binds the image by ID, never by tag.

- **Why it is its own kind.** The service is Compose-built like the app, but a
  dev server serves its live bind-mounted working tree and HMR reloads every
  edit without a recreate. The app kind's source guard could only refuse it.
  The dev kind has no source check, and the card says so (`DEV target`).
- **Confined to a declared dev target.** The target's own rendered Compose
  service must carry the label `llm-bawt.ops.dev-target: "1"`. Otherwise it
  refuses with `dev_target_unmarked`, both at approval and when the worker
  re-binds before create. The marker lives in the reviewed Compose files, so a
  catalog edit that repoints a production row at this action cannot bind it.
  A marker that exists only on the running container is not enough. The action
  is approval-only (`APPROVAL_ONLY_ACTIONS`): there is no Run button and no
  direct dispatch.
- **Profile** (`DEV_PROFILE`, `ops/compose_config.py`): the built profile plus
  the memory cap. `mem_limit` and `memswap_limit` are both declared or both
  absent. A lone one refuses (`unsupported_compose_key`) because Docker's
  default swap is not modelled. The limit must be positive, and the swap must
  be `-1` or at least the limit. A changed cap is the drift name `memory:~`, and
  the recreate sets `HostConfig.Memory`/`MemorySwap`. No other profile accepts
  either key.
- **Card:** changed names, ports, mounts, tmpfs, `Memory after:` and the tag
  note (`image_tag_moved`). It never shows environment values.
- **Verify:** the declared Docker healthcheck, then the in-container
  `/api/health` field `status == healthy`, then the stat paths (mode and owner
  of the service token, never its contents). A failed verify restores the
  previous container.
- **Activation:** the BawtHub `frontend` service declares the marker label.
  The row ships disabled. Rebuild and repin the worker so it
  carries `dev-config-reconcile`, recreate app and ops-reconciler, insert the
  row, enable it, then `ops_run`. The generic `ops_run` approval policy gates
  the run. The target is dev only, so the approver is the coordinating arbiter,
  not the operator.

## GPU service kind (TASK-1844)

`llm-bawt.recreate-local-model-bridge` is an app reconcile with
`gpu: true`. It ships disabled.

- **Profile** (`GPU_BUILT_PROFILE`): the built profile plus `runtime`,
  `devices` and `ipc`, native CDI only. `runtime` must be absent or `runc`,
  `ipc` absent or `host`, and every device a CDI name such as
  `nvidia.com/gpu=all`. Another runtime, a host device path or a duplicate
  refuses (`unsupported_compose_key`). The recreate sets `Runtime`, `IpcMode`
  and a `cdi` `DeviceRequest`. Docker adds `label=disable` for host IPC; that
  option is ignored in drift only when the service did not declare it.
- **Preflight** (before any mutation): `GET /info` must list the runtime and
  every desired CDI device (`gpu_runtime_missing`, `gpu_cdi_device_missing`,
  `gpu_daemon_unreadable`).
- **Created-container check:** the unstarted container's runtime, IPC, devices
  and security options must match. A mismatch (`gpu_config_mismatch`) deletes
  it before the old container stops, so nothing changed.
- **GPU handoff reservation:** the job insert sets the handoff row to
  `gpu_reconciling` with the job's key (voice or unknown owner, idle, no open
  video claims). Handoffs refuse while it is held, and the reconcile refuses
  while a handoff is active. Dispatch re-checks the key. A known outcome
  releases it: success, never dispatched, nothing changed, or restored. A
  lost, timed-out or otherwise uncertain job keeps it held, with the reason in
  `last_error`, until an operator verifies the target. A plan or sequence
  carrying a GPU reconcile refuses (`gpu_reconcile_nested`), and so does a
  quiesce hold (`gpu_reconcile_quiesce_unsupported`).
- **Source guard:** the CUDA base image's own variables are product env with
  closed value shapes. `LD_LIBRARY_PATH` must sit entirely outside every mount.
  Any new `NV_*` name stays unclassified. Compose does not pass `HF_HOME`
  through, as for the app; the default is already the cache mount.
- **Worker capability:** `llm-bawt.ops.gpu-profile`; approval refuses without it.
