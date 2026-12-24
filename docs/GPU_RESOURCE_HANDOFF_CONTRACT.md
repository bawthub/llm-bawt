# TASK-915 GPU handoff: measured baseline and safety contract

## TASK-915 recurrent GPU access loss (2026-10-16; activated and verified)

The completed handoff/drain/recovery implementation and 2026-10-15 live acceptance
remain valid. A separate container-device problem recurred after that acceptance:

- Host NVML succeeds; loaded and on-disk NVIDIA drivers both report 595.99.02.
- The local-model container has the NVIDIA device nodes, but opening
  `/dev/nvidiactl` returns `EPERM`. Its systemd scope has `DevicePolicy=strict`
  and **no NVIDIA DeviceAllow entries**. The container used a legacy NVIDIA
  GPU reservation/prestart hook, not native CDI devices.
- The journal records snapd requesting systemd daemon reloads at 22:57:34 and
  22:57:36 UTC on 2026-10-15, between successful acceptance and the failed
  23:17 UTC readiness check. This matches NVIDIA's documented legacy-hook
  cgroup failure: systemd reapplies device policy without the hook-only grants.
  Device symlinks already exist, so creating those again is not the remedy.

The local-model service now requests `nvidia.com/gpu=all` through Docker's native
CDI support with the `runc` runtime, replacing (not supplementing) the legacy
reservation. CDI places the device grants in the OCI configuration so runtime
updates preserve them. No privileged mode, global Docker cgroup/runtime change,
CPU fallback, voice-service change, or automatic restart is introduced.

Prerequisites: CDI-enabled Docker (native support enabled by default on Docker
28.3+), NVIDIA Container Toolkit with a current CDI spec, and matching loaded /
on-disk drivers. Echo has Docker 29.1.3, Toolkit 1.19.1, a generated
`/var/run/cdi/nvidia.yaml`, and an active `nvidia-cdi-refresh.path`. On another
host verify `nvidia-ctk cdi list` before activation; do not silently fall back to
legacy hook-only injection if the spec is missing.

Activation is **not** a restart: recreate only `local-model-bridge`, retaining its
existing image, mounts, and model cache. First verify voice/idle ownership, zero
active/queued render jobs and claims, and host GPU health. The current ops catalog
supports restart but not compose recreate, so manual host activation needs
the operator's explicit authorization for that path. Do not restart Docker, app, agent
bridges, Redis, or Moshi as a shortcut. Validate merged Compose configuration
without printing its environment secrets. After activation verify NVIDIA grants
in the container systemd scope, NVML plus CUDA allocation, embedding health, and
public handoff readiness. Any deliberate systemd daemon-reload resilience probe
is a separate host action requiring authorization; otherwise record that live
replay remains untested. Unit configuration guards are not live GPU proof.

Reference: [NVIDIA Container Toolkit troubleshooting — containers losing GPU access](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/troubleshooting.html#containers-losing-access-to-gpus-with-error-failed-to-initialize-nvml-unknown-error).

### Activation receipt (2026-10-16 16:33 UTC)

The operator explicitly approved the worker-only SSH/Compose recreate using its existing
image. Dry-run targeted only `local-model-bridge`; actual recreate completed with
`--no-deps --no-build --pull never --force-recreate`. New container
`97d9adb070ba` retains image
`sha256:8a431341a772fbf0bafa9bac60fdf7e0caf7ccd0c1112860e06827245dfe3f07`.
Docker reports driver `cdi` with device ID `nvidia.com/gpu=all`. Its strict
systemd scope now explicitly includes NVIDIA GPU, control and UVM device grants.

Verified: container NVML succeeds; a real CUDA allocation and reduction returns
523776; embedding inference returns one finite 384-dimensional vector; both
worker health endpoints and Docker health are healthy. Public GPU status reports
`gpu.ready=true`, no preflight issues, voice/idle generation 52, zero video
jobs/claims and voice unparked. `preflight.switch_ready` is always false by the
read-only assessor's design (observations are not consent); it is not a remaining
telemetry failure. App, agent bridge, Redis and Moshi identities/start times were
unchanged; installed weights/calibration remain intact. No GPU handoff/render,
global daemon reload, Docker restart, build, pull, commit or push was performed.

Source gate: 3284 passed, 17 skipped, 191 marker-deselected in the default backend
suite; merged Compose validation and diff checks passed. The native CDI grants
address the documented reload-loss mechanism, but no disruptive live reload was
injected and long-term recurrence has not yet been observed. The two-video/
voice acceptance receipt remains the earlier 2026-10-15 run, not a new run here.

The sections below preserve the original development history; pending statements
there refer to their dated checkpoints, not the completed 2026-10-15 acceptance.

## Observed on Echo (2026-09-25, read-only)

- One NVIDIA GeForce RTX 5080: 16,303 MiB total, 3,819 MiB free, 12,021 MiB used (`nvidia-smi` on the host). GPU processes: two `moshi-server` processes reporting 8,204 and 2,758 MiB. Both `bawthub-stt-1` and `bawthub-tts-1` were healthy. These readings are a snapshot, **not** a calibrated Wan peak or a durable VRAM reservation.
- The `llm-bawt-local-model-bridge` is healthy at the container level and reports Wan installed (34,201,418,400 bytes on disk), worker ready, and no active video job. Its `nvidia-smi` returns `Failed to initialize NVML: Unknown Error`; `torch.cuda.is_available()` is false and `torch.cuda.mem_get_info()` raises `No CUDA GPUs are available`. Container health and disk installation therefore cannot be used as evidence of GPU readiness.
- `local_model_bridge.video_server.VideoJobs` permits one active subprocess, rejects another request with 409, and keeps jobs only in memory. `video_worker.run_job()` loads Wan from the managed HF hub cache with `local_files_only=True`, enables sequential CPU offload, then exits after **every** render. The currently installed weights are distinct from GPU residency. `video_models.remove()` deletes installed weights and must never be called for a VRAM handoff.
- The local model inference process has a separate `LocalModelInference` cache and `unload()` method in `local_model_bridge/inference.py`; there is no coordinated status/unload control shared with video or Moshi. BawtHub voice uses `/v1/realtime` and a 4-slot process semaphore; it exposes no authoritative active-call counter or admission barrier for preventing a new call between a safety check and a stop.
- The enabled ops catalog offers restarts only (`llm-bawt.restart-app`, `llm-bawt.restart-aux`, `bawthub.restart-frontend`, `llm-bawt.restart-bridge`, `container.restart`). **There is no supported, enabled Moshi STT/TTS stop/start operation.** The separate Docker UI's `/api/docker/containers/:id/:action` is a manual interface, not an ops-authorized transition executor. Neither route may be repurposed from a video worker. The underlying ops executor supports `start`/`stop`, but operator-reviewed, allowlisted actions would have to be created/enabled and permissioned separately.

## Transition contract to implement when prerequisites are available

1. **Single owner and admission authority.** Durable states: `unknown`, `voice`, `video`, `transitioning`, `recovery_required`; durable transition record includes source/target, exact actions, consent identity and one-use nonce, expiry, current phase, service job IDs, and last verified observations. An atomic database claim/lease plus fencing token serializes render admission, voice admission, and transition execution across processes. A process restart with an in-progress phase moves to `recovery_required`, not automatic replay of destructive actions.
2. **Fresh preflight on every acquisition/confirmation.** Collect timestamped host free/total VRAM and per-process allocations, container and local-model health/residency, disk installation separately, pending video work, and authoritative active voice-call count. Require all observations to be fresh at execution time; telemetry or admission failure blocks switching. Estimate **peak** Wan demand by resolution/duration and Moshi peak by service from measured runs; add an explicit headroom margin (proposed floor: 2 GiB, subject to profiling). No validated Wan peak exists in the repository, so the current data cannot substantiate any successful-capacity decision. Never infer free capacity merely by summing process allocations or trusting container `healthy`.
3. **Specific consent, not generic control.** If insufficient capacity, offer the affected services, exact ordered unload/stop/start actions, estimated change in VRAM with uncertainty, and expected voice/video disruption. Bind confirmation to that immutable transition, its preflight snapshot/version and expiry; recheck before execution. Denial/expiry mutates nothing. A video grant cannot authorize a later voice handoff or another infrastructure action. The ops policy and operator enablement remain independent gates after the user's UI consent.
4. **Transitions and stable modes.** Video: lock admission, reject active calls, drain queued work, unload competing local models only via a safe bridge interface, stop idle Moshi STT/TTS via *dedicated enabled ops actions*, verify terminal ops jobs and service state, recheck VRAM, load Wan offline, verify residency, set owner `video`, then process serialized jobs without per-job load/unload. Voice: stop admitting new video, finish current job, park/unload Wan (without touching disk cache), verify VRAM, start both Moshi services through their dedicated ops actions, verify health, set owner `voice`. Stay in the chosen mode until another explicitly consented transition. No automatic restoration and no default idle policy.
5. **Failure/recovery.** Persist phase before and after each external action. Unknown ops outcome, stale telemetry, failed stop/start/health or interrupted process leaves a truthful `recovery_required` state with the last known action/job and a manual reconcile path. Never blindly retry an uncertain stop/start, interrupt an active call, or offer a button that bypasses ops approval. On restart reconcile read-only observations and present a new recommendation/consent if necessary. No network model downloads or cache deletion in any resource transition.

## Prerequisites before executable handoff or acceptance testing

- Fix GPU device visibility in `llm-bawt-local-model-bridge` and obtain fresh, authoritative host GPU telemetry through a narrowly scoped supported interface (not a guessed in-container `nvidia-smi`). This involves operational changes outside this task's permission to mutate services.
- Define operator-owned dedicated Moshi STT/TTS start and stop ops actions and approval rules. Seeded-but-disabled operations alone do not make a transition runnable; the operator must review and enable them. The generic Docker UI route is not a substitute.
- Instrument cross-process active voice sessions and an atomic admission barrier that coordinates websocket accepts with transitions, plus a reliable safe local-model unload/status path (since added: the video server's `GET /chat-model` and `POST /chat-model/unload`, which refuses while a message is being answered; the switch and each render call it, and an idle model unloads after ten minutes). Profile Wan and Moshi peak demand on the actual GPU to choose enforceable thresholds. Until this evidence exists, every preflight must fail closed rather than promise a capacity-safe switch.

## Implementation progress (2026-09-26)

- The local-model bridge was restarted through the approved `llm-bawt.restart-aux` operation; CUDA now initializes there. This does **not** release Moshi's ~12 GiB or prove Wan fits. The bridge now has an on-demand single-GPU telemetry endpoint (`/gpu/telemetry`); the app's `/v1/media/local-video/gpu` returns telemetry, model installation/residency and durable render-claim counts alongside ownership status. Telemetry errors report `ready: false`, never a guessed VRAM allowance. Its read-only preflight reports stale/malformed telemetry, active voice/video work, unavailable voice admission, disabled Moshi ops, and the unmeasured Wan peak. It always returns `switch_ready: false`. The ops agent summary now includes the actual `enabled` flag rather than treating every operation as disabled. Source changes have not been activated in the running app/bridge.
- The voice admission barrier exists in BawtHub; its park/unpark routes are now async to run on the same event loop as websocket admission. Active or unidentified sockets veto a park. Direct Moshi TTS and STT startup, including service discovery probes, now claim GPU work before connecting and release on error/shutdown; the active-work count also vetoes a park. The initial implementation added unnecessary shared-token plumbing; the operator rejected that on 2026-09-27. It is removed: these internal routes trust the existing network boundary, and preflight reuses the DB-backed `home_audio.tts_url` speech backend address. No separate handoff credential or URL environment variable is required.
- `GpuHandoffStore` persists owner, generation, scoped one-use expiring offers, ordered action cursor, pending action, and last operation job. A confirm consumes the token atomically; ambiguous action states and interrupted transitions must go to `recovery_required` and cannot be silently replayed. Both the app and private video server now gate video submission through this ledger; the server also durably claims queued renders. App startup marks interrupted transitions and video-server startup marks orphaned claims or lost video residency for recovery. It is not yet wired into voice ownership acquisition, transition execution, or a verified manual recovery path. A stored owner of `unknown` is not proof that the current services are stopped or safe.
- Four exact Moshi start/stop operation seeds exist, **disabled** by default. No operation has been seeded/enabled in the live catalog, and no Moshi service was stopped or started. Studio now has a read-only owner/VRAM/installed-vs-resident/claims/preflight/recovery readout but no misleading switch button.
- `WanPipelineRunner` can reuse one offline-loaded pipeline for consecutive same-mode renders, reload when switching text/image modes, and explicitly drop its references. A private JSON-lines worker command loop handles serialized render/status/unload commands; tests cover reuse, unload, and failure. After a failed command the loop exits, rather than trusting an uncertain CUDA state for the next render. A standalone `ResidentVideoWorker` supervisor now serializes child commands, checks output and process status, and fails closed on missing replies or uncertain spawn/unload; fake-process tests pass. The private video server now admits up to eight pending requests against durable render claims and serializes them through one resident subprocess. Tests verify back-to-back queue execution and one child, bounded queue rejection, failure blocking all queued claims, and unexpected worker exits. The owner defaults to `unknown`, so none of this can run without a verified, consented handoff. **The reciprocal unload/coordinator and live capacity proof are still missing**; unit tests do not demonstrate Wan fitting the RTX 5080 or authorize switching.
- **Still required before switching:** activate and verify the corrected internal routes; operator review and enable the four exact ops; build a coordinator that performs fresh preflight, trusted user-scoped consent, action dispatch via the ops approval path, terminal job/health verification and reconciliation; complete reciprocal voice admission and release the resident Wan worker on consented voice handoff; wire Studio/voice consent and recovery UI; test concurrent calls, denied consent, crashes, and actual peak VRAM at 480p. Do not run Wan under the current ~3.8 GiB free as an informal capacity test.

The original observations above describe the initial read-only baseline; this section records subsequent changes without implying the handoff is live.

## TASK-925 correction and prerequisite checkpoint (2026-09-27 UTC)

**The operator's direction supersedes the previous credential/recreate activation plan.** Internal application routes trust the local network boundary. Do not introduce a shared secret, separate auth layer, or new environment settings for voice admission.

- Removed the bearer gate and the handoff token/URL compose entries. The preflight loads the existing global DB-backed `home_audio.tts_url` through `HomeAudioSettings.load`, off the event loop, and calls the same voice backend used for speech rendering. No new DB setting, secret, or migration is introduced.
- Active/unidentified calls and GPU speech still veto parking; duplicate parks and mismatched unpark leases still fail. These are concurrency safeguards, not authentication. Missing/malformed voice status still blocks a handoff. Scoped switch consent and ops policies are unchanged.
- Before this correction, read-only checks found healthy app/backend/STT/TTS containers and confirmed the Moshi compose labels. A GET from the app to the existing proxy path reached the voice handler but returned 503 because of the now-removed credential gate. This is historical routing evidence, not a live test of the corrected code.
- The live ops catalog, including disabled entries, contained seven operations and none of the four Moshi controls. The exact disabled source seeds remain `bawthub.stop-moshi-stt`, `bawthub.stop-moshi-tts`, `bawthub.start-moshi-stt`, and `bawthub.start-moshi-tts`.
- Verification covers tokenless status/park/unpark, active call/GPU work protection, lease ordering, reuse of the existing DB speech address without an Authorization header, unavailable settings/voice service, and ops/store regressions. No live park/unpark, Moshi operation or Wan inference was attempted.

Subsequent TASK-925 activation: all four exact Moshi operations are now registered/enabled in the live catalog, under the unchanged existing ops approval policy. The voice backend picked up the correction and its sessions GET returns 200. Approved app restart job `a69baea27d3b4b45857136e2a3d77b59` succeeded (exit 0); app health is OK and live GPU preflight now reads voice counts successfully without credential/ops blockers. No Moshi start/stop or inference was performed. No credential provisioning or credential-driven container recreation is needed.

## TASK-926 forward executor (source implementation, not activated)

- New operator API: `POST /v1/media/local-video/handoff/offer` accepts `user`, `expected_generation`, and explicit `calibration: true`; returns the one-use token, expiry, generation, exact park/stop/verify actions, and disruption/experimental-memory warning. `/confirm` requires the same user/token/generation plus strict `approved: true`. These are trusted operator/Studio routes, not an alternative for agents to evade approval-gated MCP tools.
- The existing ledger atomically persists an immutable plan alongside the offer in `gpu_handoff_plans`, consumes confirmation once, records each action before dispatch, and retains the actual voice park lease and ops job for recovery. Current ops definitions and policies are rechecked; denial or revision drift prevents dispatch. Exact immutable ops snapshots execute through `OpsService`, with deterministic per-generation/action keys and operator-consent provenance. No generic Docker action route is called; Docker access in the adapter is read-only service observation.
- Active/unidentified calls or GPU speech veto parking. Fresh observations are checked again before each stop. Voice status now includes the non-authentication `park_id` so a lost/replaced lease or backend restart cannot masquerade as the original park. Each stop needs both a terminal successful ops receipt and matching stopped-container observation. Changed GPU/container identity, stale telemetry, lost lease, failed/uncertain action, or cancellation goes to explicit recovery without replay or automatic voice restoration.
- First acquisition ends at **`video_calibration`**, not ordinary `video`. Both ordinary app and private worker admission remain closed. The fixed initial calibration profile is 480p, 16:9, five seconds, one output. Reserving calibration requires both Moshi services stopped and GPU memory released with at most 2 GiB occupied; that isolation check is **not** a measured Wan peak or guarantee inference fits. TASK-927 must implement the profile-bound calibration render/measurement path and only then establish normal render readiness. Do not set the owner to `video` to bypass calibration.
- Focused regression coverage includes successful acquisition, false/stale/wrong-user/reused confirmation, concurrent confirmations, active calls/speech, policy denial, changed operation specs, park races, failed/uncertain ops, lost leases, retained VRAM, cancellation, and API validation. Tests use controlled adapters; no real GPU switch, render, or source activation was performed for TASK-926. No commit or push. Reverse handoff, Studio UI, and full recovery remain separate chunks.

## TASK-927 calibration and Studio wiring (awaiting live acceptance)

Studio now reviews the exact two Moshi stops and explains persistent voice interruption before confirming; cancel does not submit, and a single-flight controller prevents duplicate confirmations/submissions or automatic retries after uncertain errors. It submits the saved prompt once with the acquired calibration generation, through the existing media queue, polling, storage and playable-video surface. Only text-to-video at 480p/16:9/5 seconds is admitted; larger/different profiles and image conditioning stay unsupported.

The private worker consumes each calibration reservation once and rechecks the persisted voice park lease before submission/execution. Calibration measures exact PyTorch allocator high-water marks and samples device-wide CUDA memory at 250 ms intervals (sampled driver usage is not an exact transient maximum). `gpu_video_calibrations` persists the result bound to the consented GPU/profile and job. Required capacity is the larger of allocator-reserved peak and sampled usage growth, plus max(2 GiB, 10%) margin. Only verified evidence with that headroom changes ownership to ordinary video. A successful video without sufficient margin is preserved but normal rendering remains blocked. Normal private-worker requests validate the profile, GPU identity, fresh memory and margin; cached worker allocator reservations are counted as reusable capacity, not free driver memory.

Tests use fake GPU/worker data only; no measured real peak or playable real output is claimed yet. Source requires the approved app/local-model-bridge reloads before live acceptance. Studio itself is served by dev HMR. No bridge/Redis restart outside the named local-model worker action, no production frontend release, no commit/push, and no automatic voice restoration are part of this work.

## TASK-929: operator procedure for uncertain render claims (source only; not activated)

`GET /v1/media/local-video/gpu` also exposes `calibration_generation`: the original video-calibration grant bound to the forward park lease. Unconfirmed reverse offers increment the state `generation` but must neither change admission nor change this grant; public Studio submissions and private worker claims validate against the original grant, not an offer counter.

A worker death or lost response leaves durable claim IDs in `GET /v1/media/local-video/gpu` (`video_claims`), even after voice has been restored. **Do not delete their database rows or resubmit them blindly.** Restore voice through the separately consented UI first; a busy worker or active call vetoes that operation. Inspect each ID against the local-video job and media generation record/output; determine whether an artifact was persisted, the media record terminally failed, or the outcome remains unknown. Record what was inspected. An unknown outcome is a valid *human statement*, not evidence that no video was produced.

For each reviewed claim, an operator may POST `/v1/media/local-video/handoff/claims/resolve` with `{ "user": "<record owner ID>", "job_id": "<32-char claim ID>", "expected_generation": <current GPU generation>, "outcome": "completed|failed|unknown", "evidence": "<20–1000 characters describing actual inspection>", "approved": true }` (substitute the actual record owner). This is a network-trusted **operator** endpoint, not an agent tool or automatic recovery. It does no Docker/ops work. The server checks fresh GPU telemetry, voice ownership/admission and healthy Moshi, a nonresident idle/certain Wan worker, the exact generation and claim ID, and the matching local-video media row. A `completed` disposition requires a completed record with persisted output; `failed` requires a failed record. If neither can be proved after inspection, use `unknown` and describe the inspection; a known completed artifact cannot be marked unknown. Failed/unknown claims do **not** delete or relabel their media records.

The ledger atomically archives the original claim generation, reviewer, outcome, evidence, live service/GPU observations, media observation and timestamp in `gpu_handoff_resolved_video_jobs` before releasing its admission-blocking claim. GET `/v1/media/local-video/handoff/claims/resolved/<job_id>` reads the audit. Repeating the resolution returns 409; stale generations, lost telemetry, live jobs, active calls and missing consent cause no ledger mutation. Only after *all* claim IDs have been reviewed can a new, separately consented video handoff be offered. None of these source paths has been live-activated or GPU-tested under TASK-929.
