# MCP bot-data access (TASK-1222)

The registered callable is the enforcement boundary for ordinary and approved
MCP execution. An ordinary call also checks before approval processing, so a
denied target does not create an approval request. Approval execution checks
current in-memory policy again; approval is not a private-data grant.

## Policy and callers

`bot_access.BotPolicyResolver(engine).resolve(caller=None)` uses a validated,
immutable process-local snapshot; **neither authorization stage reads policy
from the database or fills a cold cache** (TASK-1907). App and MCP lifespans own
one background refresher per process/engine, including approved execution,
HTTP and stdio. The last owner stops the worker and invalidates its view.
No cross-bot request starts a worker or performs a lazy policy read.
The background read uses `bot_tags.TagSnapshot` (TASK-1329:
every profile with its tags and catalog in one read-only statement).

The selected contract is **bounded revocation delay**, not immediate global revocation:
- Freshness expires **five seconds from before the snapshot read**, including
  connection/read latency. An observed notification invalidates the old view
  immediately and requests refresh. Cold, failed, expired or disconnected views
  fail closed; requests never fall back to stale data or query on a miss.
- Profile create/delete/privacy, tag assignments (including grants), and catalog
  membership changes publish a schema-scoped PG transactional notification.
  Borrowed-session writes notify only after the owning transaction commits;
  rollbacks notify nobody. No bot identities enter the notification payload.
- Background reconciliation every two seconds repairs lost hints and direct SQL
  changes. This is not TTL-only invalidation or a per-write revision check.
- The deadline uses Linux `CLOCK_BOOTTIME`, including host/process suspension
  and independent of wall-clock/NTP steps. Platforms without a suspend-aware
  clock fail closed (`snapshot_clock`), rather than weaken the bound.
- Final admission checks freshness again after asynchronous ownership work;
  pending and approved retries reauthorize. Already admitted work may finish.
  Stale grants can therefore be admitted for up to five seconds after an
  unobserved change; there is no immediate-revocation or in-flight-drain claim.
- Diagnostics expose bounded reason/state, freshness remaining and refresh/failure
  counts, never row values, bot identities or raw database errors. No reader
  registration, global reader locks, durable lease or trigger schema is added.

No code names a bot:
a bot is private when it carries the `private` tag, or while the legacy
`include_in_global_search=false` column still says so; a bot with no profile row
is private. An absent/invalid policy or tag snapshot, unknown trusted caller, or
ambiguous partition mapping fails closed. The result is immutable.
`readable_bots` (known, not private) gates targeted tools: `require_target(bot_id)`
authorizes a readable bot or trusted self. Unknown and private-other targets both
return `access_denied`. The resolver does not provision partitions.

`aggregate_scope(bot_id=None, require_user=False)` returns positive partitions:
`searchable_bots` (not private, not `no_global_search`; private implies
`no_global_search`) as GlobalScope UNION the caller's own CallerScope when the
caller is outside that set. An explicit bot filter only narrows this set.
`PartitionScope` retains canonical bot slug separately from its SQL partition.

Trusted identity comes from verified task-turn capability or server-owned
approved caller context. All supplied credentials are checked; conflicting
bot/user identities, blank/duplicate/bad headers, and expired credentials are
errors rather than anonymous fallback. No tool argument establishes caller
identity.

The app itself is not a caller of this server. It reads and writes its own
history in process through `mcp_server/client.py`'s `MemoryClient`, which is
bound to one bot and, except for the operator's bot-wide routes, one user.

All six `sessions_*` MCP tools require an explicit `bot_id`; the nonexistent
`default` namespace is no longer advertised as an optional scope.

## Scope and SQL

The explicit inventory is `mcp_server/bot_access_manifest.py`; a registration
test requires every tool to have a classification. Per-bot message,
profile, context and session tools authorize before executing their handler.
Session IDs are checked against the explicit
bot; session get/close also bind ownership in SQL. Private-bot session operations
pin the trusted user.
For the exact durable conversation in an existing verified turn capability,
its matching bot/user tuple supplies session ownership in memory at both
stages. This is not an SDK `session_key`.

Other explicit sessions are checked with one `sessions(bot_id,user_id)` lookup,
including approved replay, which reauthorizes with its server-owned caller.

Session and source discovery lists use positive SQL
filters before LIMIT/counts. Receipt get/list constrain BOTH sender and target
before materializing rows, without routing guarded reads through operator REST.

`EffectiveAuthorRule` is the shared SQL classifier. The legacy display resolver
is not a retrieval-authority fallback. The new bounded worker retains its slot
until the underlying thread finishes even if the awaiting request is cancelled.

## Deliberate exclusions

The 2026-10-23 scope decision excludes new send/waited-send/router/reset/compact/cancel
mutation restrictions. Availability and router discovery hide private and
inactive bots (TASK-1329 S3). A private bot can still be messaged or reset; a new
send to an `inactive` bot is refused with `target_inactive`.
Existing recall and working-memory self-namespace controls remain unchanged.
TASK-1323 owns message source-author filtering and ranking/parser changes.

LAN/operator REST and direct UI authority remain unchanged. This is an MCP data
boundary, not a sandbox against agents with shell/network/database access. No
production data backfill, schema migration, restart, or deployment is included.

Tests use synthetic `private`-tagged fixture profiles and an isolated private
PostgreSQL schema. The HTTP proof exercises the actual ASGI MCP transport, bound
service client, history/context assembler and native tool executor; it
does not invoke a vendor model or a production private bot.
