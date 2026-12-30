# Provider Usage Endpoint

`GET /v1/usage` exposes provider-pluggable subscription windows and prepaid API
balances. A `kind=balance` snapshot is not a subscription quota. The route is in
[src/llm_bawt/service/routes/usage.py](../src/llm_bawt/service/routes/usage.py)
and the adapter registry is in
[src/llm_bawt/service/usage/](../src/llm_bawt/service/usage).

## API

| Request | Meaning |
|---|---|
| `GET /v1/usage` | All registered providers |
| `GET /v1/usage?provider=claude` | One provider |
| `GET /v1/usage?bot_id=<slug>` | Resolve via the bot's bound catalog endpoint |
| `GET /v1/usage?access_path=<key>` | Resolve the frozen route of a completed turn |
| `...&force=true` | Bypass cache |
| `PUT /v1/usage/{provider}/balance` `{"amount_usd": 157}` | Set "$X left as of now" (anchor providers only) |
| `DELETE /v1/usage/{provider}/balance` | Clear the anchor |
| `GET /v1/usage/spending?days=1` | Dollars this install spent: chat and background, by model and job, with provider balances. `since`/`until` take local dates or date-times; days are the user's own (`user_id`). Read by the `usage_utility_rollup` tool |
| `GET /v1/usage/charges?start=…&end=…` | What the usage page adds to its chat turns: background and deleted-chat charges by access path, model and bot, with each path's kind and key name. At most 92 days; every bot, private ones included |
| `GET /v1/usage/utility?days=1` | Utility-model calls per UTC day and caller |
| `GET /v1/usage/tool-waste?days=7` | Tool-result totals per bot, every bot included |

A `bot_id`/`access_path` query echoes the resolved route as `access_path_key`.
Balance writes return the provider's report: `404` for an unknown provider,
`409` for a provider that reports its own balance or has none, `400` unless
`amount_usd` is a finite number from 0 up to, but not including, 10^9.

## Registered providers

One adapter per provider, in `usage/adapters/`:

| Provider | Access paths | Reports | Reads it with |
|---|---|---|---|
| `claude` (`claude-2`, … for further accounts) | `anthropic-oauth` (`anthropic-oauth-2`, …) | subscription windows | the Claude login in Providers |
| `openai_chatgpt` | `openai-oauth` | subscription windows | the ChatGPT login in Providers |
| `zai` | `zai-anthropic` | subscription windows | the Z.AI key |
| `kimi_coding` | `kimi-coding-chat` | subscription windows | the Kimi For Coding key |
| `moonshot` | `moonshot-anthropic` | balance, from the provider | the Moonshot key |
| `openrouter` | `openrouter-anthropic`, `openrouter-chat` | balance, from the provider | the OpenRouter key |
| `xai` | `xai-chat`, `xai-responses` | balance, from the provider when `xai-management` is connected, otherwise entered by hand | the management key |
| `anthropic_api` | `anthropic-api` | balance, entered by hand, plus spend | the `anthropic-admin` key, for spend only |
| `openai_api` | `openai-api`, `openai-responses` | balance, entered by hand | nothing |

Support level differs by adapter. The canonical response carries `kind`:
`subscription_windows` uses `limits[]`, while `balance` uses `balance` (and
`spend` where reported) with `balance_supported=true`. Every report, including
error and no-balance reports, also carries `manual_balance_supported`: true
only when the balance write routes accept an anchor (anchor mode).
Anchor-mode reports also carry `balance_updated_at`, stamped under the
provider's write lock even when no balance is set, so clients can order a clear
against saves and turns. Unrecognized
paths are unavailable; a model name alone never selects a subscription
credential. Local engines and the custom `openai-compatible` path have no
known billing account and stay unavailable.

## Prepaid API balances

Implemented in
[src/llm_bawt/service/usage/balance.py](../src/llm_bawt/service/usage/balance.py).
An adapter declares `balance_mode`:

- `anchor`: the user enters the remaining credit. A connected pay-per-token API
  key without a balance API it can read is one data-only `ApiKeyBalanceAdapter`
  subclass (provider connection id, access paths); its report is `ok` once that
  key is connected. `api_balances` holds one row
  per provider (`anchor_usd`, server-stamped `anchor_at`, `spent_usd`,
  `unpriced_turns`). `remaining_usd = anchor_usd - spent_usd` is read from that
  row on every request; it is never cached and never computed by scanning
  turn logs.
- `provider`: the provider's balance API is authoritative; nothing counts down
  locally. Its `balance` has `source=provider_reported`, and `amount_usd`,
  `used_usd` and `as_of` are `null` (never invented).

`spent_usd` moves only inside the transaction that ends a turn, by the change in
that turn's `api_balance_ledger` row (`turn_id` primary key). Every terminal
writer charges: `TurnLogStore.update_turn`, Stop/recovery `settle_open_turn`
and the stale-turn reap (all through `record_terminal_effects`), and the
expired-delivery settle (`charge_settled_turns`), so a checkpointed cost on a
turn that never finalizes normally still counts. A replayed finalize charges
nothing; a revised cost charges the difference. Only turns created after
`anchor_at` whose usage carries a frozen `access_path` of that provider count.
Charges and anchor writes take one per-provider transaction lock, and setting
the anchor recounts the ledger after `anchor_at`, so a turn finishing while the
anchor commits is never missed. A counted turn without a valid
`total_cost_usd` is never charged a guess: it increments `unpriced_turns` and
the balance reads as unknown until it is set again. A key reconnected after the
anchor also voids the balance.

Every app-owned `turn_complete` (streaming finalize, non-streaming
completed/cancelled/error, Stop snapshot, stale reap, maintenance release)
carries `balance_update`, built by `usage.balance.balance_update_for_turn`
from the committed turn row:

- `null`: the turn's usage names no balance path, so no balance moved;
- anchor mode: `{provider, access_path_key, balance, updated_at}`, where
  `balance` is the committed counter (or `null` when unknown);
- provider mode, or an anchor read that failed: `{provider, access_path_key,
  balance: null, updated_at, refresh: true}`, so readers refetch the report once.

`updated_at` and `balance.updated_at` are fractional epochs that order updates.
Runs with no app turn move no balance.

Turn logs are never scanned at runtime. Migration `0038_api_balances` fills the
ledger from them once on an install that has none, and moves the retired
`anthropic_api_balance_anchor` runtime setting into `api_balances`. Runtime-setting writes to
`anthropic_api_balance_anchor` or `anthropic_api_monthly_budget_usd` return
`400`.

## Caching

Successful snapshots are cached for `LLM_BAWT_USAGE_CACHE_TTL` seconds
(default `120`; an adapter may set a shorter `report_ttl`, which Moonshot uses
as a 10 s debounce). On refresh errors or upstream `429`s, the endpoint returns
the last good cached snapshot when it has one. Anchored balances are overlaid
fresh on every read, including cached reports.

## Anthropic API spend

`anthropic_api` reports UTC calendar-day, 7-day and month-to-date USD spend.
Connect an `anthropic-admin` Usage reporting key separately from the
`anthropic-api` inference key. The Admin credential is encrypted by the provider
connection store and is never exposed by the inference token broker. With an
Admin key, the adapter reads Anthropic's paginated organization Cost Report
(Anthropic excludes Priority Tier costs from this endpoint). It does not request
the separate Usage Report because no usage breakdown is displayed; an unused
report cannot hold up spend. Without the Admin key, the adapter sums the
`api_balance_ledger` since the `anthropic-api` key was connected. That is an
**estimate limited to recorded app turns**, not the whole account. Neither
source debits the balance; the per-turn counter does. Failed report reads are
unavailable, never silently replaced with zero spend or a different account's
subscription quota.

## xAI prepaid balance

Connect **xAI management (balance reporting)** in Providers (`xai-management`).
It is separate from the `xai` inference key, stored encrypted as
`provider_connection:xai-management`, and never handed out by the inference token
broker. Connecting checks both read-only endpoints before it saves:

1. `GET https://management-api.x.ai/auth/management-keys/validation` finds the
   key's team. A key scoped to an organization is refused.
2. `GET https://management-api.x.ai/v1/billing/teams/{team_id}/prepaid/balance`
   reads the balance. The key needs xAI's prepaid-balance read permission; a `403`
   says so and leaves an earlier working connection in place.

`total.val` is signed **USD cents**, negative for money in the account: a $10
purchase reads `"-1000"`. Remaining credit is `-total.val / 100`, not the absolute
value; a positive total is an overdrawn account.

While the management key is connected the balance can't be set by hand (`409`),
and a failed read is shown as unavailable, never as zero or as the hand-entered
amount. Reports are reused for up to 10 seconds, and only for the same key and
team. Disconnecting returns to the hand-entered balance, recounted from the ledger.

## ChatGPT / Codex usage

`openai_chatgpt` fetches current subscription limits from the same dedicated
endpoint used by the official Codex client:

`GET https://chatgpt.com/backend-api/wham/usage`

This is a non-inference request; it does not select a model or create a hidden
chat turn. A `401` triggers one bounded force-refresh through the app-owned
OAuth bundle, then one retry. Real Codex `/responses` calls also expose quota
headers; the claude-code bridge saves those passively in Redis as a fallback.
If the dedicated endpoint fails and only an old passive snapshot is available,
the adapter returns `status=usage_stale` with `cached=true`. This means the
quota values are old, not that the credential is broken. Credential expiry and
refresh-chain health remain authoritative under `GET /v1/providers/health`.

## Claude login

The usage read needs a login with the `user:profile` scope. Each Claude account is
one encrypted `provider_connection:claude…` row, written by the Claude login on the
Providers page; no login file on disk is read. The app is the only thing that
refreshes it: on demand, and in a loop that renews it 20 minutes before it expires
([claude_oauth.py](../src/llm_bawt/providers/claude_oauth.py), with the rules
every login shares in
[rotating_login.py](../src/llm_bawt/providers/rotating_login.py)).

The Claude bridge asks the app for the current token through
`GET /v1/providers/claude/token` (guarded by `X-Bridge-Token`). Claude requests go
through the bridge's own `/claude-oauth` gateway, which fetches the token for every
HTTP request and forwards the bytes unchanged, so a token renewed in the middle of
a turn is picked up. On a `401` the gateway asks the app for a new token once and
retries that request once, before any of the response is forwarded. It never
restarts the turn. An Anthropic API key takes the same route under
`/anthropic-api`, so neither kind of credential is given to the Claude CLI or a
bot's shell.

## Relevant environment variables

| Variable | Default | Purpose |
|---|---|---|
| `LLM_BAWT_USAGE_CACHE_TTL` | `120` | Cache TTL in seconds |

Provider keys come from Providers. Older environment variables such as `ZAI_API_KEY`
are read only while no key is stored there.

## Quick check

```bash
curl -s 'http://localhost:8642/v1/usage?provider=claude' | jq
curl -s 'http://localhost:8642/v1/usage' | jq '.providers[] | {provider,status,available}'
```

## Statuses

| Status | Meaning |
|---|---|
| `stale` | The Claude login expired and couldn't be refreshed; reconnect it in Providers |
| `usage_stale` | Cached quota values are shown because a live usage refresh failed; credential health is separate |
| `unauthorized` | No login or key is connected, or it lacks the needed permission |
| `rate_limited` | Upstream usage endpoint returned `429` |
| `error` | Network or unexpected upstream failure |
| `not_implemented` | No adapter reports on that access path |
