# Inter-Bot Communication

Inter-bot messaging is exposed through MCP. Tool registration and immediate-send
compatibility live in
[`src/llm_bawt/mcp_server/inter_bot_tools.py`](../src/llm_bawt/mcp_server/inter_bot_tools.py).
Durable delivery state lives in
[`src/llm_bawt/delivery/store.py`](../src/llm_bawt/delivery/store.py),
and the application-owned drain loop lives in
[`src/llm_bawt/service/inter_bot_dispatcher.py`](../src/llm_bawt/service/inter_bot_dispatcher.py).

## Delivery modes

| Mode | Invocation | Busy behavior | Durable | Intended use |
|---|---|---|---|---|
| Auto (default async, TASK-2773) | omit `wait_for_reply`/`delivery`, or `delivery="auto"` | steers the running turn only when the app attributes it to the same task as `task_id`; any other running turn (another card, no known card, untagged message) holds the row for the target's next turn, for good; an idle target starts one turn | Yes | Delegation, corrections, READY/BLOCKED/PROGRESS callbacks |
| Steer or idle | `delivery="steer_or_idle"` | steers an active Claude Code turn in place whatever card it is on; otherwise starts one safe idle turn | Yes | A deliberate interruption |
| When idle | `delivery="when_idle"` or `queue_if_busy=true` | never steers; waits for one fresh idle turn | Yes | Work that must begin in a separate turn |
| Waited | `wait_for_reply=true` (or `fire_and_forget=false`) | unkeyed: rejects a busy target with no side effect; keyed: re-attaches to the existing delivery | Yes (`when_idle`) | Bounded wait for the exact target turn's reply |
| Forced compatibility | `force=true` | with no `delivery`, means `steer_or_idle` (any card) | Yes | Legacy callers; never authorizes agent concurrency |

Every send is durable. Async sends return a stable delivery ID immediately; a
waited send enqueues the same durable `when_idle` row first, then polls it
(bounded) and returns the exact target turn's reply.

`reply_mode` is a separate, durable contract (`async` or `waited`) stored in the
original delivery payload and exposed on receipts and `/answer`. It is **not**
inferred from `prefer_steer=false`: an asynchronous `when_idle` delivery also
has that flag. For waited bot-authored deliveries, the target's incoming message
explains that its final answer is returned to the caller's tool (or retained in
the receipt after a timeout), so it should not send a redundant callback. The
original payload and reply mode survive same-key reattachment, transport retries,
and explicit failed-delivery manual Retry. Older deliveries without this field
read as `async`; old waited tool results still carry their `mode` for UI display.

A reverse `bots_send_message` from an awaited target turn back to its sender is
rejected before enqueue when a signed current-turn capability matches that exact
delivery and message. An intentional, distinct follow-up can supply
`separate_message_reason`. Bots without signed context degrade to the recipient
instruction rather than incorrectly blocking other sends. A separate reverse
message remains a separate conversation event; no automatic callback is created.

### Mode resolution and idempotency (TASK-1015)

`mcp_server/inter_bot_send_mode.resolve_send_mode` is the single resolver.
Conflicting flags are rejected **before any side effect** (`dispatched: false`):
`wait_for_reply` + `fire_and_forget=true`; `queue_if_busy` + a steer delivery;
a waited send + an explicit steer delivery; an unknown `delivery`; and a waited
task handoff (`task_id`) without an `idempotency_key`. Every result carries
`mode` (`async`/`waited`) and `dispatched`.

The idempotency key spans both modes: the (sender, target, key) unique index
returns the original row, and a waited send first looks the key up
(`GET /v1/inter-bot-deliveries?idempotency_key=`) and re-attaches. A caller
interrupted mid-wait (or timed out: `error="timeout"`, `in_flight=true`) retries
with the SAME key in either mode and gets `duplicate=true`, never a second
target turn. Before TASK-1015 the waited path posted a non-durable
`/v1/chat/completions` that ignored the key; the 2026-10-04 sender → worker
`TASK-1013:START` retry created a second worker turn that way.

## Sending to several bots

`bots_send_message(targets=...)` sends one message to many bots in one call
([`delivery/fanout_batch.py`](../src/llm_bawt/delivery/fanout_batch.py)). It posts
once to `POST /v1/inter-bot-deliveries/batch`, which writes one ordinary durable
row per target.

`targets` names exactly one of `{"bots": [...]}` (a bare list means the same),
`{"all_agents": true}`, `{"backends": [...]}` or `{"tags": [...]}`. `exclude`
removes bots from the result. The sender is left out unless `include_self`, and
private or inactive bots never come out of a selector. To a bot sender, an
explicitly named private bot reads as `unknown_target`.

- One target failing does not stop the rest: it is listed in `refused`, and the
  others are listed in `deliveries`. The reply also carries `batch_id`, `mode`
  and `dispatched`.
- A batch has at most 64 targets and never waits for replies.
- A bot sender must pass an `idempotency_key`, cannot reset the targets'
  sessions, and may start at most 3 batches in 10 minutes. A retry with the same
  key doesn't count; it returns the original rows with `duplicate=true`. The
  same key with a different selector is refused as `batch_conflict`.
- `delivery="steer_only"` steers a running turn and never starts one. With no
  running turn the row ends as `CANCELLED`, `delivery_mode='skipped'`,
  `last_error='not_needed:<reason>'`.
- `mode="interrupt"` is the user's own send from the app (Message bots, "Interrupt
  now"). It stops what a busy target is running and gives it the message straight
  away, ahead of anything queued and during a live call; an idle target starts a
  turn. A run that can't be interrupted (Codex) takes it at its next step. The
  row's `metadata.steer_interrupts` says which. System gates still refuse it.
  A bot-authored send, or any request carrying a bot turn capability, is refused
  with 403, and `bots_send_message` has no such mode.

The system can also ask one pinned running turn to stop, past any held messages,
through the control lane
([`delivery/control_lane.py`](../src/llm_bawt/delivery/control_lane.py)). No HTTP
request or tool can create a control row.

## Durable steer-or-safe-deliver contract

A durable send returns immediately with a stable `delivery_id`,
`user_message_id`, and deterministic fallback `turn_id`. The canonical row is
`inter_bot_deliveries` in llm-bawt PostgreSQL.

States:

- `QUEUED` — persisted, waiting for steer readiness, target idle, or backoff expiry.
- `STEERING` — FIFO head claimed against one exact active Claude Code turn.
- `DISPATCHING` — FIFO head claimed; deterministic fallback turn reserved.
- `DELIVERED` — steer persisted or fallback target turn completed successfully.
- `FAILED` — terminal validation error or retry attempts exhausted (dead letter).
- `CANCELLED` — user/caller cancelled while still queued.

Rows retain sender, target, message/payload, timestamps, attempt count,
`next_retry_at`, `last_error`, response metadata, optional project/task/kind
correlation, and context lifecycle fields (`session_policy`, reset status/reason,
old/new durable session IDs, reset time, overflow recovery count).
**Sender identity (TASK-1241):** `bots_send_message` and `agent_context_compact`
take the sender from the caller's signed turn capability (or, for an approved
replay, the approval's original caller). `sender_bot_id` is optional for those
callers, and a value that differs from the signed bot is rejected with no side
effect. Callers with no signed turn must pass their own bot id. The
`POST /v1/inter-bot-deliveries` route returns 422 for any bot-authored delivery
whose author is not a real bot, so `unknown` can no longer appear as a bot.
User-authored producers (BawtHub's repos workspace: author `user`, sender
`unknown`) are unchanged.

`idempotency_key` is unique within `(sender_bot_id, target_bot_id)`; a duplicate
submission returns the original row and cannot create another turn or reset.
Retrying one key with a different session policy is rejected.

### Ordering and atomic steer-or-fallback choice

For each target, PostgreSQL selects the oldest active delivery by insertion
ordinal. A transaction-scoped per-target advisory lock atomically chooses one
path:

1. active Claude Code turn + `steer_or_idle`, or `auto` with the turn on the
   row's task -> `QUEUED -> STEERING` against that exact turn ID (an `auto` row
   for any other turn becomes a wait-for-turn-end row, see
   `delivery/auto.py`);
2. active unsupported backend or explicit `when_idle` -> remain `QUEUED`;
3. no active turn -> reserve deterministic `turn-delivery-*` and transition to
   `DISPATCHING`.

A steer uses stable `steer_delivery_*` RPC and user-message IDs. Redis publishes
that RPC once and retains its result for seven days, so a timeout/restart replays
the same acceptance rather than interrupting twice. The early active-turn race
(`agent_session_key` not registered yet) requeues without consuming the delivery
attempt budget. Once steer acceptance is recorded, no error may convert the
delivery into a fresh turn; retries only repair message persistence through the
same cached RPC.

Because the bridge replays a cached result, a definitively rejected RPC id can
never succeed later. Each delivery therefore steers under a generation
(TASK-1251): `steer_delivery_<id>` is generation 0 and generation k is
`steer_delivery_<id>_g<k>`, kept in `metadata_json.steer_generation`. The
generation advances only in the requeue that records its own definitive
rejection before acceptance, so a fresh id can never deliver twice; an accepted
or timed-out steer replays the same id.

- `no_active_run` / `active_run_mismatch` while the target turn is still open
  (`reserved`, `pending`, `streaming`, not ended) means its run has not
  registered with the bridge yet. The delivery keeps its target and FIFO place
  and steers the same turn again under the next generation, backing off 1, 2,
  4, 8, then 15 s, without consuming attempts. After 20 such generations on
  one target (`metadata_json.steer_not_ready`) it falls back as below.
- Any other definitive unaccepted result, or that error against an ended turn,
  marks that exact target turn as rejected: the delivery waits for it to end,
  may steer a genuinely newer active turn (under the next generation), or
  starts exactly one idle fallback.

`steer_active_turn` sends a caller-chosen request id once; re-sending it would
only re-read the cached result. Composer steers, which pass no id, keep their
short retry loop unchanged.

Ordinary target turn creation takes the same lock and refuses to pass a reserved
fallback turn. If a normal turn wins first, the callback stays queued. If it
appears after a fallback claim but before target execution, `DeliveryTargetBusy`
releases the reservation and atomically returns the delivery to `QUEUED`.

Fallback execution consumes `BackgroundService.chat_completion_stream`, so it
receives the normal prompt, memory/session, tools, history,
turn log, and bridge runtime. Steering instead redirects the existing Claude SDK
run and persists the inbound message into that same conversation.

### Steer priority: bot deliveries never interrupt (TASK-934)

A steer is delivered at one of two Claude Code CLI queue priorities
(`ChatSteerRequest.priority` → `chat.steer` `priority` field →
`ClaudeActiveRun.steer`):

- `now` (default for `/v1/chat/steer`, i.e. user redirection): SDK `interrupt()`
  plus replacement query. The CLI kills in-flight tool calls.
- `next` (always used by the inter-bot dispatcher): the message is written to
  the CLI's stdin with a uuid and `priority: "next"`. Running tools finish; the
  CLI folds the message into the next model call. If the turn is already
  producing its final answer, the CLI runs the message as a follow-up turn.

The bridge tracks the CLI's `command_lifecycle` frames (`queued → started →
completed|cancelled|discarded|refused`) for its injected uuids. The SDK parser
drops that frame type, so `ClaudeActiveRun.messages()` reads the raw frames. The
steer RPC succeeds once the CLI reports `queued`. A ResultMessage that arrives
while an injected command is still unstarted is held back, so the follow-up
turn's own result ends the llm-bawt request instead of losing the message.
Previously every bot steer was a `now` interrupt. A reply to a sender blocked
in `wait_for_reply` killed that sender's pending tool calls and recorded them
with the CLI's misleading "user doesn't want to proceed" text; steer-killed tool
results are now relabelled as steering interruptions.

**Proxied (OpenAI/Kimi/…) targets — TASK-937.** Against the bridge's proxy
(a custom `ANTHROPIC_BASE_URL`), the CLI sends a `next` message absorbed at a
tool boundary as a positional `role: "system"` message right after the
`tool_result` ("The user sent a new message while you were working: …"). Its
environment/skills context block arrives the same way. Both translators
(`proxy/translate.py`, `proxy/translate_cc.py`) used to drop every
non-user/assistant role, so OpenAI-routed bots never saw `next` steers or
that context. They now keep such messages in place as user text wrapped in
`<system-reminder>` (`inline_system_text`). Moving them into `instructions`
would break its byte stability and with it the prompt cache. Against real
Anthropic, the same CLI instead folds the message into the `tool_result`
string, which Claude models act on.

### Pre-delivery session policy

The authoritative enum is `continue` (default), `reset_retain_history`, or
`reset_without_history`. Reset deliveries deliberately do not steer: they wait
for the target's active turn to end, then rotate the durable thread and reserve
the fallback turn in the same per-target PostgreSQL transaction. Prior messages
are never deleted. Retained mode seeds bounded configured history from the
archived predecessor; clean mode sends an explicit empty seed. Duplicate
idempotency keys perform at most one rotation.

Backend capability is explicit: Claude Code/proxy-routed OpenAI supports both
reset modes; native Codex currently supports only clean reset; any other
backend supports neither. `reset_session_before_delivery`/`retain_history` are compatibility
inputs and contradictory combinations fail. At critical context health, an
otherwise-`continue` durable send may be automatically escalated by per-bot
runtime policy. See [AGENT_CONTEXT_CONTROL.md](AGENT_CONTEXT_CONTROL.md).

A recognized context-window overflow during a fallback turn permits exactly one
controlled recovery of the same logical delivery. It rotates once, reuses the
message/task/turn identities, and changes only the deterministic bridge attempt
ID. A second overflow dead-letters; generic overload/timeout errors do not reset.

Terminal turn updates wake the dispatcher immediately. A 15-second sweep is only
a restart/missed-signal fallback.

### Retry and restart recovery

Transient pre-accept failures requeue with bounded exponential backoff (default
five attempts; maximum twenty). Terminal 4xx validation/auth errors fail once.
Unknown/unsupported target bots still produce a stable, inspectable `FAILED`
delivery rather than an untracked rejection, and the enqueue call returns 404 or
422 (plus the delivery ID/status body) instead of HTTP 202.

Each delivery also owns a deterministic `req_delivery_*` bridge request ID. The
shared Redis command publisher atomically deduplicates request IDs across Claude
Code and Codex. A retry either publishes once or reattaches to the
same `agent:run:*` stream, while stable user-message/turn IDs make llm-bawt
history and turn creation idempotent. Durable command/run keys use a seven-day
sliding retention window. Within that bounded recovery window, retries and app
restarts reattach instead of launching another SDK turn. If transport state is
lost/evicted beyond that window, the delivery is dead-lettered for inspection
rather than claiming an unbounded exactly-once guarantee.

A PostgreSQL session-level advisory lock elects one active dispatcher across
processes/rolling overlap; lock ownership drops automatically with its database
connection. Each dispatch claim also has a random claim token and a five-minute
lease renewed every minute. Completion/requeue is compare-and-swap on that token,
so a stale worker cannot complete a newer claim. After a crash, the next elected
dispatcher recovers the claim when the short lease expires; live claims cannot be
stolen by a second process:

- completed target turn -> `DELIVERED`/`FAILED` from its terminal status;
- nonterminal/uncertain agent turn -> reset to a reservation and reattach using
  the same turn/message/bridge request IDs;
- exhausted attempts -> `FAILED` dead letter.

Durable mode is capability-gated to Redis-backed Claude Code and Codex agent
harnesses. Local/chat backends are recorded as inspectable `FAILED`
deliveries because their tool side effects cannot be safely reattached after an
ambiguous process failure.

### Whose conversation a delivery belongs to (TASK-4018)

A bot's send belongs to the person whose turn sent it, read from the verified
sender turn; `DEFAULT_USER` and the install's owner answer only for sends no
person's turn made. The target's turn, its reply, the lifecycle events and
receipts all follow that person. A key already used in one person's
conversation is refused (409) in another's. A bot's delivery tools read and
cancel only for the person it is working for (the default user when the caller
is unsigned). The list, by-ID, retry, cancel and queue routes take `user_id`:
BawtHub's proxy sets it to the signed-in user, and trusted services omit it. `content_lineage` still refuses any delivery whose
sender and target turns have different users.

### Initiating-session failure callbacks (TASK-1946)

New bot sends with a verified sender turn retain server-owned
`_failure_origin` identifiers (bot, user, durable session, initiating turn and
trigger message), never the capability token. The leader's existing sweep
reconciles canonical FAILED deliveries and failed terminal turns owned by a
DELIVERED fallback delivery's exact trigger/bot/user. It transactionally enqueues
one system `DELIVERY_FAILED` notice with key `failure-notice:<delivery-id>` and
stamps `_failure_notice` on the source. Crash/reconnect or duplicate passes do
not create another logical notice. A missed announcement is safe: the notice
is already in the ordinary durable queue. No schema or separate scheduler is
introduced, and existing UI lifecycle events remain unchanged.

The initiating turn/message/session ownership is verified first, but the
notice is not pinned to that session: like the cancel notice it leaves
`session_id` unset, so ordinary delivery targets the initiating bot/user's
current active session. An origin session archived since (`/new`, reset,
rotation) is never reopened (TASK-2021). It waits for a safe idle turn and
respects gates and user-stop holds.
Missing/untrusted/deleted/foreign lineage and private/no-profile bots fail
closed. Rows predating trusted origin capture are not retroactively broadcast.
Existing explicit/restart retry children preserve their initiating provenance,
but not their parent's notice-decision marker; this feature creates no retries.
A delivery the server already resent with a restart retry sends no notice of
its own (stamped `restart_retried`); the retry sends one if it fails.

A turn an ops job's quiesce stopped isn't a failure while its bot will be
resumed. The messages that turn had started on, batched ones included, wait for
the job and its `OPS_RESUME` (for the job's own caller, its receipt or approval
result), then settle silently (stamped `resumed`) once the bot has started on
it; sent or accepted isn't enough. Their senders are told if it fails or never
comes, or if the turn never started.

Steer acceptance means a message was persisted, not that its work completed.
The current shared-run lifecycle has no command-specific failure cause. A
failed shared turn therefore notifies its proven original owning delegation,
not every steering sender (even one whose command reported started). A steer
row's own FAILED send can notify its verified sender, but its target turn is
labelled unattributed rather than blamed on that command. Uncertain/not-run
steer fences are unchanged.

The prompt-registry body `deliveries.failure_notice` includes worker/task and
delivery/turn IDs, terminal status, and a fixed error category; raw exception,
message, response and tool-argument text is never copied into it. The notice
warns that prior effects may persist and grants no permission to replay work.
Explicit Stop/cancellation evidence is excluded from failure notifications;
the existing cancellation notices remain distinct. Generated failure and
cancellation notices cannot create callback-of-callback loops. Blank or
unavailable prompt rendering rolls back the notice and decision together for
a later bounded sweep.

## Lifecycle observability

Every state transition publishes `_type="inter_bot_delivery"` to the sender's
normal unified Redis stream. BawtHub shows deduplicated QUEUED, DELIVERED,
FAILED, and CANCELLED notifications; FAILED is sticky and includes `last_error`.
The PostgreSQL row remains the durable source of truth if Redis/UI delivery is
missed.

REST API:

- `POST /v1/inter-bot-deliveries`
- `GET /v1/inter-bot-deliveries/{delivery_id}`
- `GET /v1/inter-bot-deliveries?sender_bot_id=&target_bot_id=&status=`
- `POST /v1/inter-bot-deliveries/{delivery_id}/cancel`
- `POST /v1/inter-bot-deliveries/{delivery_id}/retry` — explicit manual resend of a FAILED ordinary bot callback. Creates a new durable delivery and new bridge request IDs; repeated calls for the same failed row return the same retry (`duplicate=true`). Does not retry active, delivered, ordinary-user-chat, prompt/maintenance or session-reset deliveries (409 or 404). The new lifecycle event carries `retry_of_delivery_id`, and the old failure remains inspectable. This is an app-owned outbox operation, **not** a Redis bridge command replay; partially executed tools in the old failed turn may run again, so the UI warns before a user clicks Retry.

MCP inspection/control tools:

- `bots_delivery_get(delivery_id)`
- `bots_deliveries_list(...)`
- `bots_delivery_cancel(delivery_id)`
- `agent_context_health(bot_id, user_id?)`
- `agent_context_compact(bot_id, idempotency_key, sender_bot_id?)`
- `agent_context_reset(bot_id, session_policy, reason, user_id?)`

REST context controls:

- `GET /v1/agent-context/health?bot_id=&user=`
- `POST /v1/agent-context/reset`

## Manager/worker orchestration contract

The event-driven project workflow is explicit:

1. Manager delegates work with default asynchronous
   `bots_send_message`; the durable delivery returns immediately and the manager
   does not block waiting for completion.
2. Worker updates task steps and persists the final READY/BLOCKED receipt in the
   BawtHub task response first, so the result exists even if all notification
   transports are unavailable.
3. Worker sends the callback with default `bots_send_message`, plus `task_id`,
   `message_kind`, and a stable idempotency key such as `TASK-700:READY`.
4. If the manager's running turn is on the same task, the callback joins that
   run. During the bridge-not-ready race it remains queued without consuming
   attempts. If the manager is busy with other work, the callback waits for its
   next turn; if it is idle, exactly one turn starts. Leave `delivery` unset.
5. The manager reloads task/dependency state, verifies the worker result, and
   releases the next safe task. Polling is fallback diagnostics, not scheduling.

Example worker callback (substitute configured bot IDs for these illustrative names):

```python
bots_send_message(
    target_bot_id="example-manager",
    sender_bot_id="example-worker",
    message="TASK-700 READY. Review the task response and release the next dependency-safe task.",
    task_id="TASK-700",
    project_id="project-id",
    message_kind="READY",
    idempotency_key="TASK-700:READY",
    # For a large independent assignment, choose deliberately:
    # session_policy="reset_retain_history",
)
```

`force=true` is only a compatibility input and never authorizes concurrent agent
turns. It follows the same durable steer-or-safe-fallback contract.
