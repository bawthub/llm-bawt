# Durable inter-agent callbacks + context control (TASK-710/711)

> Part of the llm-bawt skill. Read before touching `<mcp>bots_send_message` delivery semantics, session_policy resets, or agent context health/compaction. Full contracts: `docs/INTER_BOT_COMMUNICATION.md`, `docs/AGENT_CONTEXT_CONTROL.md` in the repo.

`<mcp>bots_send_message` has these contracts:

- default asynchronous (`auto`, TASK-2773): PostgreSQL-backed durable FIFO
  delivery. At claim time it steers the target's running turn only when
  `turn_task` attributes that turn to the row's `task_id`; any other running
  turn turns the row into a wait-for-turn-end row for good
  (`delivery/auto.py`). An idle target starts one turn. Returns a
  stable `delivery_id` immediately. HTTP callers get it by omitting
  `prefer_steer` (or `auto_delivery=true`; batch `mode="auto"`).
- `delivery="steer_or_idle"`: steers any active Claude Code turn in place,
  else starts one safe idle turn.
- `delivery="when_idle"` (or `queue_if_busy=true`): same durable path but
  deliberately skips steering and waits for a separate idle turn.
- `wait_for_reply=true` (or `fire_and_forget=false`): durable `when_idle`
  enqueue, then a bounded wait for that exact turn's reply. Unkeyed + busy
  target = rejected with no side effect; keyed = re-attaches to the existing
  delivery. Timeout returns `in_flight=true` — retry with the SAME key.
  `force=true` never authorizes concurrent agent turns and async force
  follows the default durable path.
- TASK-1015: one resolver (`inter_bot_send_mode.py`) rejects conflicting flags
  before any side effect; the idempotency key spans both modes; waited task
  handoffs require a key. Prefer default async for task handoffs.

Durable state is owned by llm-bawt in `inter_bot_deliveries`. A PostgreSQL
per-target advisory lock atomically chooses `STEERING`, safe `DISPATCHING`, or
continued `QUEUED`. Stable `req_delivery_*`, user-message, and turn IDs make
retries/restarts reattach to the same logical operation.

**Steer generations (TASK-1251):** the bridge caches its first answer per steer
request ID, so a rejected ID can never succeed later. The steer ID is
`steer_delivery_<id>` for generation 0 and `steer_delivery_<id>_g<k>` after,
with `k` in `metadata_json.steer_generation`
(`inter_bot_dispatcher_steer.SteerGeneration`). `k` advances only on the
requeue that follows a not-ready or definitive steer rejection, in the same
UPDATE (`requeue(metadata_merge=...)`). Accepted, unpersisted-accept, timeout
and crash replays keep the same ID, so a steer is never delivered twice. Rows
from before TASK-1251 sit at g0 and self-heal: one cached-rejection cycle, then
g1. An open target turn (`reserved|pending|streaming`, no `ended_at`) whose run
hasn't registered yet (`no_active_run`, `maintenance_active`, `Turn not found`)
keeps its target and FIFO place: it retries on the next generation after
1/2/4/8/15 s backoff, refunds the attempt, and counts in
`metadata_json.steer_not_ready` per target. After 20 tries, or once the target
has ended, it falls back on the next generation and waits for that exact turn
to end before one safe idle fallback. App-side not-ready waits also do not
consume attempts. An accepted steer can never be converted into a fresh turn.
`/v1/chat/steer` sends a caller-supplied `steer_request_id` once; only composer
steers (no ID) loop. Redis recovery state is retained seven days, after which
ambiguous accepted work dead-letters rather than duplicating.

**Steer priority (TASK-934):** inter-bot steers use CLI priority `next`. They
never interrupt: running tools finish, and the message is folded into the next
model call or run as a follow-up turn. User `/v1/chat/steer` defaults to `now`,
which interrupts and kills in-flight tools. The bridge tracks CLI
`command_lifecycle` frames via `ClaudeActiveRun.messages()` and holds a
ResultMessage while an injected command is unstarted. Details:
repo `docs/INTER_BOT_COMMUNICATION.md` § "Steer priority".

APIs: `POST|GET /v1/inter-bot-deliveries`, GET by ID, POST `/{id}/cancel`; MCP:
`<mcp>bots_delivery_get`, `<mcp>bots_deliveries_list`, `<mcp>bots_delivery_cancel`.

Automated service notices are System notices: `sender_bot_id: "system"`,
`author_entity_type: "bot"`, `author_entity_id: "system"`. They run in the
owner's own chat, so the owner can still message, interrupt and see the bot
while it handles one. Never author one as a user: that turn would run in a
separate conversation and lock the owner out until it ends. Name the service in
`metadata.source`. Real bot messages remain bot-authored; human messages keep
their human author. Never send a service's notices under a working bot's name.
When the operator wants a service shown by its own name, give it an `inactive`
profile and send as that; don't also tag it `external`, which only the default
outside-agent profile may combine with `inactive`.

**User Stop holds the queue (TASK-1327).** A user Stop (`/v1/chat/abort` with
`source` `chat_stop` or `bot_list_stop`) opens or extends a per-bot hold gate
(`owner_id=user_stop:<bot>`, global setting `user_stop_queue_hold_seconds`,
default 600, 0 = off) so the bot's queued deliveries wait instead of starting
the next turn. The user's own chat still runs past it. `GET
/v1/bots/{bot}/queue-hold` shows it; `POST .../resume` releases it; `POST
.../cancel-all` cancels the held rows (reason `Cancelled by user (queue hold)`)
and releases it. The hold also expires on its own. After that, the dispatcher
can claim the held rows on a later pass, and every other gate still applies.
Expiry does not run them itself. When a bot-to-bot delivery is cancelled,
whoever cancelled it, the sender can get one queued `DELIVERY_CANCELLED`
notice. That happens only if all of these hold:
- the setting `delivery_cancel_notice_mode` is `notify`;
- the row is eligible: not user-authored, not a scheduled prompt, not itself a
  notice, and no private bot (`private` tag, legacy
  `include_in_global_search=false`, or no profile) on either end;
- the sender is an agent bot with a user scope.
Like any delivery, the notice itself can be held, cancelled or fail. Full rules
are in background-jobs.md.

TASK-711 adds `session_policy`: `continue` (default),
`reset_retain_history`, or `reset_without_history`. Reset deliveries wait for an
active turn to end, then rotate the durable thread and reserve delivery in one
transaction; old sessions/messages are never deleted. Duplicate idempotency keys
perform at most one reset. Claude Code/proxy OpenAI supports retained + clean
reset; native Codex supports clean reset only.

Inspect with `<mcp>agent_context_health`; queue idempotent Claude compaction with
`<mcp>agent_context_compact`; reset an idle bot with `<mcp>agent_context_reset`. Claude
native resident usage comes from
`ClaudeSDKClient.get_context_usage()`; final-iteration usage is the fallback,
never cumulative cache-read billing. Configured window for the current
OpenAI-backed fleet is 372k; exact upstream acceptance reserve remains
unmeasured. Full contract: `docs/AGENT_CONTEXT_CONTROL.md`.

Manager/worker invariant: persist the READY/BLOCKED task receipt FIRST, then call
default `<mcp>bots_send_message` with `task_id`, `message_kind`, and a stable
idempotency key (e.g. `TASK-700:READY`). Inspect context before large independent
work and choose reset policy deliberately. Use `when_idle` only when a separate
turn is required. Never poll as the primary scheduler. See
`docs/INTER_BOT_COMMUNICATION.md`.

## Summary formerly in the parent SKILL.md (TASK-1640)

### Inter-bot deliveries + context control (TASK-710/711)

`<mcp>bots_send_message`: default `auto` = durable PostgreSQL-backed FIFO that steers a running turn only on the same task, else waits for the next turn (idle target: one turn now); `delivery="steer_or_idle"` steers any turn; `delivery="when_idle"` skips steering; `wait_for_reply=true` is bounded sync. `session_policy` ∈ `continue|reset_retain_history|reset_without_history`. Inspect with `<mcp>agent_context_health` / `<mcp>agent_context_compact` / `<mcp>agent_context_reset`. Manager/worker invariant: persist the task receipt FIRST, then send with a stable idempotency key; never poll as primary scheduler. Contracts: **`reference/inter-bot-deliveries.md`** + repo `docs/INTER_BOT_COMMUNICATION.md`, `docs/AGENT_CONTEXT_CONTROL.md`.
