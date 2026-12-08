# Houses and where tests run

Owning reference for bot houses and test placement. Other skills link here
instead of restating it. Product details: llm-bawt `docs/HOUSES.md` (image,
pool, preview launcher) and `docs/HEAVY_QUEUE.md` (queue containment).

## What a house is

A house is a capped bridge container for one harness (`claude-code` or
`codex`) on the shared project filesystem. Worktrees, sessions and
skills are the same files the mansion sees; nothing persistent lives in the
container. The mansion is the shared Claude bridge. It runs Anthropic and
proxy-routed GPT bots, and also runs the `codex` harness as a supervised child
process (`python -m codex_bridge`), so there is no separate Codex service.
Optional `codex` houses remain supported and extend the Claude Compose parent.

## Routing

- A bot's `house` profile field picks its house; empty means the mansion.
  IDs match `^[a-z0-9][a-z0-9-]{0,30}$`; the profile API rejects others.
- A house bridge runs with `BAWT_HOUSE=<id>` and reads only
  `agent:commands:house:<id>`. The mansion reads `agent:commands`.
- Each house bridge holds `agent:house:<id>:lease:<harness>` (TTL 30 s,
  renewed every 10 s) and a start epoch. New turns go to the house only while
  that lease exists.
- Lease missing: new turns run in the mansion, and the operator gets one push/bell
  notice per outage. In-flight turns never move; a command from an older epoch
  is refused, never run late or twice.
- Steer, approval, answer and abort follow the turn's recorded location, not
  the bot's current setting.
- Run exactly one container per house ID. Takeover by a newer copy is not
  atomic; it is safe only because of that singleton rule.

## Assigning a bot

Pool, image and rebuild steps are deployment-specific; see the
local-infrastructure skill for this installation's pointer.

A claude-code bot moves itself with the `self_house` MCP tool: `list` shows
each house's status (`free`, `occupied`, `unconfigured`, `incompatible`,
`down`, `recycling`, `draining`), `move_in` takes a named or any free house,
`move_out` leaves its own. Only a free house in the configured pool is
claimable; occupied is always refused, and a bot housed
elsewhere moves out first. Self-moves never pin. The move applies from the
next turn. Codex/native and chat bots are refused for now. `list` and
`move_in` also return each house's `preview_host` and current `preview`
(branch, commit, `up`). House IDs and preview hosts need not share a number;
always take the URL from `preview_host`.

Only coordinators assign another bot or set a pin: `bots_profile_patch` with
`house` (id or null) and `house_pinned`, which needs the coordinate capability
(runtime setting `bots_house_assign_capability` overrides it). Other bots never
patch another bot's `house`, and nobody uses that tool on their own house.
Every `house` write shares one lock, so it cannot race a self-move.

## UI work goes in a house

A coder on BawtHub UI work moves into a free house (`self_house move_in`), or
its coordinator pins it there, and uses the house's `preview_host` for its own
visual checks and screenshots for the task. Follow the
[preview-to-dev workflow](../../agent-system/SKILL.md). The preview serves
the occupant's most recently used `.wt-bawthub-<bot>-TASK-N` worktree by
itself; `house-preview <worktree>/frontend` picks a different one. No house
free: say so on the card and continue; this is not a gate.

Moving in mid-turn: the move and its preview start only on your next turn, so
end the current turn right after `move_in` instead of building on. Give the
user the preview URL only after `self_house list` shows your worktree `up`
there; until then, say it isn't live yet.

Lifecycle: `/new` and the idle janitor vacate unpinned tenants (unless the
reset asked to keep the house); a pinned tenant stays until it moves out,
which also clears its pin. An emptied house recycles to a fresh container.

Verify a move: the next turn appears on the house stream and is acked by its
group. Test with disposable bots on spare houses, never assuming a house is
empty; delete the bots and their retained rows afterwards.

## Where tests run

| Work | Where |
|---|---|
| Focused tests (named files/nodes), lint on changed files | In place, in your task worktree: pytest in a house (`/opt/house-tests`), or `make test-target NODES=…` on the host from a bridge (see testing.md). Node/pnpm in either. |
| Broad pytest/vitest subsets, project-wide `tsc`, mypy, repo-wide lint | The heavy queue (`heavy-queue submit … -- <cmd>`), which runs one capped job at a time and calls you back. Only prepared, self-contained checks: no network, PostgreSQL or other external service. Bridge guards refuse these locally. |
| Full llm-bawt or BawtHub suite, full gate | The `<repo>.test-run` ops job (`ops_run` with `commit` and `suite`), then end your turn; its receipt wakes you, and a passing receipt for the same commit and suite is reused. Not the queue, a house or the bridge. |
| Live UI for your change | Your house preview: `house-preview <worktree>/frontend`, then the house's HTTPS origin with real sign-in. Shared `dev.example.test` shows integrated `main`, not branch work. |
| Browser checks and screenshots | Playwright MCP against the house origin or the deployed dev surface, at phone and desktop width. |

Rules:

- Focused means real filenames. Globs, directories and whole-suite lists are
  heavy and go through the queue.
- Do not ssh to the host to run suites or broad pytest (focused
  `make test-target` is the only host run), and do not start a per-house Python
  backend or shared schema change from a preview. App, router, voice,
  schedulers and the database stay shared.
- Mutable test environments stay task-local; do not borrow another task's.
- The queue callback carries status and paths only; read `run.log` for output.
  After an uncertain exit, reconcile the named container before clearing any
  hold or marker.
