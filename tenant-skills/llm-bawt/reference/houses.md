# Houses

Owning reference for bot houses. Other skills link here
instead of restating it. Product details: llm-bawt `docs/HOUSES.md` (image,
pool, preview launcher).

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

A claude-code bot moves itself with the `<mcp>self_house` MCP tool: `list` shows
each house's status (`free`, `occupied`, `unconfigured`, `incompatible`,
`down`, `recycling`, `draining`), `move_in` takes a named or any free house,
`move_out` leaves its own. Only a free house in the configured pool is
claimable; occupied is always refused, and a bot housed
elsewhere moves out first. Self-moves never pin. A `move_in`
that changes the house ends the current turn and a new one starts in the house
by itself, on the same task; `move_out` applies from the next turn. Codex/native and chat bots are refused for now. `list` and
`move_in` also return each house's `preview_host` and current `preview`
(branch, commit, `up`). House IDs and preview hosts need not share a number;
always take the URL from `preview_host`.

Only coordinators assign another bot or set a pin: `<mcp>bots_profile_patch` with
`house` (id or null) and `house_pinned`, which needs the coordinate capability
(runtime setting `bots_house_assign_capability` overrides it). Other bots never
patch another bot's `house`, and nobody uses that tool on their own house.
Every `house` write shares one lock, so it cannot race a self-move.

## UI work goes in a house

A coder on BawtHub UI work moves into a free house (`<mcp>self_house move_in`), or
its coordinator pins it there, and uses the house's `preview_host` for its own
visual checks and screenshots for the task. Follow the
[preview-to-dev workflow](../../agent-system/SKILL.md). The preview serves
the occupant's most recently used `.wt-bawthub-<bot>-TASK-N` worktree by
itself; `house-preview <worktree>/frontend` picks a different one. No house
free: say so on the card and continue; this is not a gate.

Moving in mid-turn: when `move_in` returns `end_turn: true`, stop there; the
follow-up turn is already queued, so don't schedule a wake-up. If it doesn't
(side chats), end the turn yourself: the move applies from your next one. The
preview starts within seconds of the move, whichever turn is running. Give the
user the preview URL only after `<mcp>self_house list` shows your worktree `up`
there; until then, say it isn't live yet.

Lifecycle: `/new` and the idle janitor vacate unpinned tenants (unless the
reset asked to keep the house); a pinned tenant stays until it moves out,
which also clears its pin. An emptied house recycles to a fresh container.

Verify a move: the next turn appears on the house stream and is acked by its
group. Test with disposable bots on spare houses, never assuming a house is
empty; delete the bots and their retained rows afterwards.

Where each test or UI check runs: [testing](testing.md#where-tests-run).
