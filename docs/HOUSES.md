# House pool and previews

Houses are optional capped bridge containers, one tenant/harness per house.
The default pool is empty. They share the mansion filesystem; task worktrees,
not copied checkouts or container layers, hold persistent code and sessions.
This file owns image/pool/startup instructions; routing and lease behavior is
owned by the `agent_bridge` house router.

## Moving in and out

A bot moves itself with the `self_house` MCP tool (`/v1/houses/self`, signed
turn only, no bot argument; rules in `llm_bawt/houses/tenancy.py`):

- `list`: the configured pool (`BAWT_HOUSE_POOL_FILE`, this deployment's pool
  file mounted read-only) plus any house holding a lease or tenant, their
  tenants (private bots masked) and a status for the caller's harness: `free`,
  `occupied`, `unconfigured` (not in the pool, or no pool), `incompatible`
  (another harness), `down` (no live lease), `recycling` (asked to restart at
  the current lease epoch), `draining` (a turn running, or a send unread or
  unacked on its stream), or `retiring` (reserved for count-based removal).
- `move_in`: a named house, or any free one; only `free` is claimable, so an
  occupied house is always refused. A bot housed elsewhere must move out
  first. `pin: true` also pins it, including a house it already lives in. A
  turn never changes bridge, so a move that changes the
  house queues one system message for the same bot, session and task and
  returns `end_turn: true`; the Claude bridge then ends the turn once the tools
  already running have returned, and the queued turn carries on in the house
  (or on the main bridge, if the house went down). It is dropped if the user
  pressed Stop, or if another message already started the next turn. A side
  chat gets no follow-up: its move applies from the next turn. Rules in
  `llm_bawt/delivery/house_continuation.py`.
- `pin` / `unpin`: the caller's own house. A pinned tenant keeps it through
  `/new` and idling; the current turn is not affected.
- `move_out`: leaves the caller's own house from the next turn, with no
  follow-up turn; idempotent in the mansion. A pin
  bound to that tenancy goes with it. An emptied house recycles.

An unpinned tenant keeps its house only while it uses it. Nothing watches for
idle tenants. When a bot asks for a house and none is free, the one whose
tenants have all been idle for 5 minutes is emptied and recycled, and that
`move_in` is refused with `recycling` until the house is back. Private and
inactive bots are never moved this way. An idle tenant nobody displaced leaves
its house with a fresh session on its next message, where the bot starts fresh
on an expired cache (`agent_auto_new_cache_expired`).

Every write of a bot's `house` (profile PATCH, `/new`, an idle release, self
moves) takes one advisory lock in `BotProfileStore.upsert`, so a race has one
winner. Recycling an emptied house rechecks for tenants under that lock, so a
claim racing a release either cancels the recycle or is refused. Unreadable
Redis refuses rather than guesses.

Only `claude-code` bots are eligible for now (by runtime, not name); others
get `unsupported_harness`.
With computer access off every turn runs in the workspace, so moving in,
assigning and pinning are refused (`computer_access_off`). A tenant keeps its
house and may still unpin or leave; `list` says the house isn't used meanwhile.
A bot pins only itself. Assigning or pinning another bot, through its profile,
stays with a coordinator or the user.

## One count, one reconciliation path

For a new tenant, set `HOUSES=3` in `deploy/tenant.env`. Use
`deploy/bootstrap.sh houses` to inspect the read-only plan and
`deploy/bootstrap.sh houses --apply` to reconcile. Normal bootstrap `up`
uses the same reconciler after starting its named core services. Both the app
image and installer must contain this feature before the first apply.

An extended Compose deployment uses BawtHub's
`deploy/house_reconcile_host.py` with `layout: "extends"`. Keep these nonsecret
settings outside product source control:

```json
{
  "layout": "extends",
  "project": "tenant",
  "compose_command": [
    "/deployment/llm-bawt/scripts/compose-secrets",
    "--project-dir", "/deployment/llm-bawt", "--",
    "--project-name", "tenant",
    "-f", "/deployment/llm-bawt/docker-compose.yml",
    "-f", "/private/houses/houses.compose.json"
  ],
  "compose_file": "/private/houses/houses.compose.json",
  "pool_file": "/private/houses/houses.json",
  "routes_file": "/watched/traefik/houses.local.yml",
  "journal_file": "/private/houses/reconcile-state.json",
  "renderer": {
    "base_compose": "/deployment/llm-bawt/docker-compose.yml",
    "route_template_file": "/deployment/bawthub/deploy/traefik/dynamic/routes.yml",
    "origin_template": "https://{id}.preview.example.test",
    "pool": {
      "memory": "4g",
      "preview_network": "tenant-frontend",
      "service_token_volume": "tenant-service-token",
      "frontend_env_file": "/private/houses/frontend.env"
    }
  }
}
```

The command array must preserve **all** existing project overlays in their
existing order, with the published house overlay last. The example is not a
replacement for a deployment's full stack. Preserve its image pins, mounts,
frontend settings and optional `mansion_origin` in `renderer.pool`; do not put
a second `houses` list there. The existing app and its published house overlay
must be available for the app-side renderer. Activate the new app code through
the deployment's normal approved procedure before using its runtime command.

```sh
HOUSES=3 python3 /deployment/bawthub/deploy/house_reconcile_host.py \
  --settings /private/houses/reconcile.json
# Review the same plan before the approved service change:
HOUSES=3 python3 /deployment/bawthub/deploy/house_reconcile_host.py \
  --settings /private/houses/reconcile.json --apply
```

The count derives `h1` through `hN` (0–16). Planning reads actual Compose
ownership, service hashes, app occupancy and DNS; it writes only disposable
rendering scratch. Apply adopts matching healthy houses and starts only
missing/stopped named services, with `--no-deps --no-build --no-recreate`.
Definition drift refuses the whole change; this is not an image-upgrade tool.
No whole-stack `up`, `down`, orphan cleanup or volume deletion is used.

Lower the same count to remove surplus houses. Assigned bots, active turns,
unread/unacked sends, another reconciliation or unreadable runtime state refuse
removal. The app reserves all targets under the assignment lock before any
deletion, and **every** profile assignment writer checks that reservation.
Pool publication preserves an existing file's inode for single-file binds.
Health, the expected harness lease and preview HTTP/TLS are checked before
success. A rerun does not recreate already matching houses.

Failures leave a durable journal and any removal reservations in place. Resume
with the same count and rendered definitions. Do not delete the journal to
bypass a refusal. Recovery that restores a retained house must restore its
configuration, start and verify it, then run the app-side runtime command's
`cancel` action for the journal's exact `reconcile_id` and house IDs. Release
after removal requires an empty target absent from the advertised pool.
Both actions take bounded JSON on stdin via the deployment wrapper's
`exec -T app python -m llm_bawt.house_reconcile_runtime`. Never clear
reservations with host database edits.

## DNS and existing proxy policy

Optional `edge` settings support only AdGuard rewrites and UniFi static A
records. Configure `answer`, plus `adguard` (`base_url`, `username_env`,
`password_env`) and/or `unifi` (`base_url`, `site`, `api_key_env`). The named
environment variables come from the deployment's credential helper, never
command arguments or committed files. TLS verification is on; use
`insecure_tls: true` only for an explicitly accepted local API endpoint.
Exact records are adopted, conflicts refuse, and only records created and
recorded by this reconciler are eligible for later deletion. Adopted records
and existing certificates/proxy policy are never removed or rewritten.

Proxy routes clone the deployment's existing Traefik rules. Certificate
issuance and ingress authentication/LAN-only policy are not inferred from DNS.
Verify them explicitly and record the nonsecret receipt as
`edge.proxy_policy_receipt`; without it, output lists this remaining manual
check. No NPM restart, public DNS change or new certificate is implicit.

To retain existing preview aliases, set `renderer.pool.preview_aliases` to a
mapping such as `{"h1": ["legacy-preview.example.test"]}`. Values are bare
lowercase hostnames, unique across houses and canonical preview hosts. Aliases
are added to both frontend routers; API path rules (including `/api/v1`) remain
cloned from the current route template. The mapping does not create houses:
entries outside the current count remain dormant, so changing `HOUSES` still
controls the pool. Existing alias DNS/TLS/proxy records must already work and
remain operator-owned; reconciliation manages DNS only for canonical origins.
Keep voice backend configuration in the existing private `frontend_env_file`;
the renderer retains that file and the shared voice-token mount/path.

## Advanced explicit-pool configuration

Copy `docker/houses.example.json` outside source control. All images, resource
limits, hostnames, network/volume names and secrets-file paths are deployment
data. An empty `houses` list renders no containers, networks or volumes. Add:

```json
{"id":"h1","harness":"claude-code","origin":"https://dev1.example.test","memory":"4g"}
```

`harness` can instead be `codex`, using the same image and definition. IDs match
`^[a-z0-9][a-z0-9-]{0,30}$` (TASK-2077). Set `cgroup_parent` to the locally
provisioned aggregate slice when available; empty means the engine default.
Every house always has its own positive `mem_limit` and `init: true`.

Use the *same base Compose files, project name and .env as the mansion*. The
renderer extends its Claude service to inherit identical `/home/bridge/dev`,
host-identical dev root, `.claude`, SSH, scripts and broker-token mounts, then
adds explicit host Codex config/sessions binds at `/home/bridge/.codex`.
Neither harness needs a separate `codex-bridge` mansion service. A GPT bot can
use `claude-code` with the proxy; `codex` selects the legacy native harness,
not the GPT model family.
The dev source and optional signed Git/GitHub account-config mount are included
explicitly: extending the base file does not inherit later dev overlays.
Do not use a new Compose project: the house must join the existing app/Redis
network. The frontend network and service-token volume are external references,
not new copies. Inspect `scripts/compose-secrets -- config` without publishing
credentials; plain `docker compose` refuses to load this project (TASK-2765).

```sh
python -m agent_bridge.house_pool compose /private/houses.json \
  --base-compose /deployment/llm-bawt/docker-compose.yml > /private/houses.compose.yml
python -m agent_bridge.house_pool routes /private/houses.json \
  --route-template /deployment/bawthub/deploy/traefik/dynamic/routes.yml \
  > /private/houses.routes.yml
```

Review the rendered files; they are JSON, also valid YAML. Use the Compose output
as a final overlay after the deployment's existing files. A house runs the
mansion bridge's own image (TASK-3216), so there is no house image to build or
pin; `image`/`base_image` in older pool files are ignored. Start only
that service with `scripts/compose-secrets -- up -d --no-deps`, never recreate the mansion to start a house.
`CODEX_MODEL` is intentionally empty: bot/endpoint configuration supplies models.
Houses do not allocate themselves or write bot profiles/Redis leases. Do not
route bots into them before the house-reader/fencing change is active.

## Self-hosted tenants

A tenant installed with `bawthub/deploy/bootstrap.sh` does not use the
renderers above. Its installer writes its own house services (`house-<id>`,
the tenant's pinned agent-bridge image, which carries `house-preview`) and a
pool file holding only `houses`; the app checks just those rows
(`validate_houses`). A tenant preview origin may be `http` and carry a port:
each house publishes its Vite port on the tenant's own host. The Traefik route
renderer still accepts only bare HTTPS origins. See `deploy/README.md` there.

A tenant preview never gets the real credentials (TASK-4024): its database URL
is a limited login the installer creates, and it has no service token. With the
sign-in gate on, BawtHub asks `/__gate/mint` for a link with that house's gate
token, of which the house holds only the SHA-256 (`BAWTHUB_PREVIEW_GATE_FILE`), and names the signed-in user; the gate then sets
`X-Forwarded-User` for the preview and drops the client's identity headers and
BawtHub sign-in cookies. It proves that header with a secret it draws at every
start and passes only to its own preview.

## Preview frontend

This section is about the privately rendered pool, not self-hosted tenants. The private `frontend_env_file` contains the same shared frontend `DATABASE_URL`
and nonsecret application configuration as regular dev, and nothing else
decides how a preview signs in: a preview authenticates exactly like the shared
dev site (TASK-2135). If dev runs without sign-in sessions, so do previews, and
`/api/auth` and `/api/setup` answer 404, so the owner-setup wizard can't run or
write to the shared DB. Never add an owner account to the shared DB for a
preview. The existing exported service-token volume is mounted read-only.
Never copy secrets into pool JSON, generated routes, logs or source.

The house runs its preview itself (`agent_bridge.house_preview_supervisor`,
enabled by `BAWT_HOUSE_PREVIEW=on` in the rendered service). Port 5173 always
answers:

- Empty house, or an occupant with no BawtHub task worktree: a built-in page
  says so, names the occupant and explains how a preview starts. No 502.
- Occupied: the checkout is the occupant's choice, else its most recently used
  `.worktrees/.wt-bawthub-<bot>-TASK-N`. The house installs from the lockfile
  (`pnpm install --frozen-lockfile --prefer-offline`, shared store at
  `<dev>/.pnpm-store`, linked rather than copied), runs `prisma generate`, then
  starts the normal Vite + Hono pair on 5173/3001. The page shows progress, or
  the log tail if the install or the preview fails, and it retries with backoff.
- After any house or container restart the same preview comes back by itself.
  An empty house forgets the occupant's choice.

To serve a different checkout, the occupant runs either of:

```sh
house-preview "${FRONTEND_CHECKOUT:?set the absolute task frontend checkout}"
python -m agent_bridge.house_preview_supervisor use "${FRONTEND_CHECKOUT:?}"
```

`python -m agent_bridge.house_preview_supervisor clear` goes back to the latest
task worktree. Don't start a second Vite on
5173 by hand. No Prisma migrate/db push or schema change runs; Hono is part of
the frontend; llm-bawt app/router, voice, schedulers and DB stay shared. Do not
start per-house Python backend apps from a preview. Campus links only to a live
preview; otherwise it says the preview is starting or not running.

Install the generated route file alongside the existing watched Traefik file.
It clones the dev frontend's rule, so every path on a house host, `/api`
included, reaches that house, which forwards `/api/v1` to the shared voice
backend itself.
Attach houses to the configured frontend network so Traefik resolves them.
Page assets and HMR WebSockets reach Vite; `/api/auth` reaches house-local Hono.
The browser auth client stays same-origin. There is no broad CORS/origin bypass.

For the deployment's preview hostnames, provision LAN DNS (wildcard where
supported), a covering TLS certificate and an edge/NPM route forwarding to
Traefik with the original Host and WebSocket upgrade headers. Keep previews
LAN/VPN-only at the edge; DNS alone is not access control. Check hostname
collisions before reserving dev1..N. Do not overwrite another tenant's hostname.

## Image updates

Houses run the `claude-code-bridge` image. The bridge image deploy and rollback
operations move every running house onto the bridge's new image by ID, after the
bridge is healthy; a house that fails keeps its previous container. They hold
Claude Code and Codex turns first, since a house can run either harness. An image
without the `llm-bawt.house-tests=1` label (built before houses shared the bridge
image) is never given to a house: houses keep their current image.

Upgrading an installation from before TASK-3216, once:

- Regenerate the house overlay before the first bridge deploy, keeping a copy of
  the old one. An old overlay names a separate house image, so a later
  `compose up` of a house could recreate it on that image.
- Existing catalog rows are not reseeded. Update the
  `llm-bawt.deploy-claude-code-bridge-image` and
  `llm-bawt.rollback-claude-code-bridge-image` rows through the catalog edit
  operation: add `"houses_follow": true` to the command spec and set the quiesce
  scope backends to `["claude-code", "codex"]`. Confirm both rows before use.
- Rolling the bridge back to an image from before the upgrade also moves the
  Compose tag the houses now share onto an image without `/opt/house-tests`.
  Running houses keep their image, but restore the old overlay (and its house
  image) with that rollback, so a recreated house gets the test environment.
- The reconciler and the ops worker run ops code baked into their own images, so
  an app restart does not load it. Rebuild and repin them (see "Replacing the
  images" in `OPERATIONS_RUNNER.md`) before the first deploy, or the catalog refuses
  `houses_follow` and the job refuses its approval binding.
- Build the bridge image with the Compose build args (`BRIDGE_UID`,
  `BRIDGE_GID`, `BW_SERVER_URL`). A plain `docker build` defaults to UID 1000;
  where the bridge user is another UID it cannot read its mounts, fails health,
  and the deploy restores the previous container.

## Verification and removal

`pytest` uses `/opt/house-tests`, separate from the pinned bridge Python. The
agent-bridge image builds it (TASK-3216): the app with its `dev,service,mcp,search`
extras, frozen to `uv.lock`, which is enough for focused tests. It is not a
full-unit or full-gate environment: no memory extra, offline tokenizer cache,
local Redis or private PostgreSQL. The house also inherits Node/pnpm/git/uv/dev
tools. Use task-local mutable test environments where a project requires its own
lock. A full pre-check is the integrator's solo host `make gate`, whose
exact-SHA receipt is reused for publication (see `TESTING.md`).

Verify both harness startup commands, identical mounts/session visibility,
healthy bridge, per-container limit/init, and later the aggregate slice. Final
acceptance requires HMR on the configured HTTPS origin, with the same sign-in
behavior as the shared dev site.
Before the aggregate slice lands, temporary smoke houses must be capped and
removed after checking; do not assign bots. Remove only named house containers,
not shared volumes, sessions, worktrees, app or mansion bridges. Keep receipts
outside disposable containers.
