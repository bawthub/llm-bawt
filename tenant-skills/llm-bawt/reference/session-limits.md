# Session limits: when an agent session compacts or starts fresh

Read this before answering "why did it start a new session", "what is the
context limit" or "can we raise it". Several separate numbers are involved, and
the model's own window is rarely the one that acts.

## The numbers

| What | Where it is set | Default | What it does |
|---|---|---|---|
| Model window | catalog `models.default_context_window` | per model | What the model can hold. Compacts nothing by itself; it caps the other limits. |
| Compact threshold ("Compact size" in the UI) | the bot's own `agent_compact_size`, else catalog `models.compact_threshold`, else global `agent_compact_threshold` | 200000 | How large we let an agent session get. 0 means no BawtHub limit: the CLI then uses its own. |
| Native compact point | the CLI, from the threshold | threshold minus 33K on Claude Code (250K → 217K, 500K → 467K) | The CLI summarizes the session in place, even mid-turn. |
| Start fresh before compacting | `agent_auto_new` (per bot), `agent_auto_new_percent` (global) | on, 80% | A turn that **ended** above this share of the threshold makes the next turn a new session. |
| Chat too long for its model | the model window; no setting | always on | When the last measured size plus the new message no longer fits (usually after switching to a smaller model), the same thread drops its transcript and restarts from its own recent history. No model call. The turn records `context_action_reason: model_window`, and chat says older messages were left out. |
| Start fresh on expired cache | `agent_auto_new_cache_expired` (per bot), `agent_auto_new_cache_min_tokens` (global) | off, 100000 | See below. |
| Cache lifetime | `prompt_cache_ttl` (per bot or global), `5m` or `1h` | unset, so the CLI decides | How long after its last request a session's prompt stays cached. |
| Idle gap | `conversation_gap_hours` | 0.5 for chat bots | Agents use it only when their own bot row sets it. |

Installations change these, so read the live values:

```sh
pgq llm-bawt -c "select scope_type, scope_id, key, value_json from runtime_settings where key in ('agent_compact_size','agent_compact_threshold','agent_auto_new','agent_auto_new_percent','agent_auto_new_cache_expired','agent_auto_new_cache_min_tokens','prompt_cache_ttl','conversation_gap_hours','history_tokens') order by 3, 2"
pgq llm-bawt -c "select key, default_context_window, compact_threshold from models order by 1"
```

What a session really ran with is in `turn_logs.token_usage_json`:
`context_window` and `auto_compact_threshold`. Skip turns whose `usage_status`
is `estimated`, such as a bare `/new`: those never reached the model and record
its full window.

## Which one acts first

At the start of a turn, in this order (`fresh_session_due`):

1. **Idle gap**, if it applies to the bot.
2. **Start fresh before compacting** (Claude Code and Codex). With a 250K
   threshold at 70%, that is 175K. It normally fires before compaction, so this
   is the limit people notice. Raising the threshold moves it too.
3. **Expired cache**, an out-of-date prompt or an idle house (Claude Code and Codex).

Nothing resets a bot between messages: this check, when a message arrives, is the
only automatic reset.

Native compaction is the fallback for a single turn that outgrows the threshold.

Starting fresh works like a typed `/new <message>`: the old thread is summarized
and the usual recap carries over. It never happens in an explicitly opened
thread, on retries, setup or maintenance turns, when the sender chose the
session policy, or on a turn only its session can make sense of: an answered
question or a native tool approval. Who sent the message never matters. If a
limit can't be read, the session is kept.

## Expired cache

With `agent_auto_new_cache_expired` on, any message starts a new session, from a
person, a bot, a schedule or a finished job, when one of these is true. The turn
records which as `context_action_reason`:

- `cache_expired`: the cache has expired and the session is larger than
  `agent_auto_new_cache_min_tokens`;
- `prompt_stale`: the cache has expired and the bot's system prompt changed at
  least 10 minutes ago, at any size;
- `house_idle`: the bot is in a house it didn't pin and has been quiet for 5
  minutes, at any size. The reset frees the house.

A session that recorded no cache lifetime (Codex, a proxied model) counts as
expired 5 minutes after its last use. A session with no finished turn is kept. A
private or inactive bot starts fresh only for `cache_expired`, and only on a
lifetime its session recorded.

It is independent of the compact threshold. A scheduled wake-up with no card runs
in its own automation thread, so it never touches the main session.

## Size of the new session

An ordinary recap is bounded by `history_tokens` and `summary_count`
([history flow](history-context-flow.md#6-sizing-knobs--how-much-history-and-how-many-summaries)).
A sized one (`/new 7d`, `/new 300k`) may use about 40% of the model window or the
compact threshold, whichever is smaller. Agent sessions are also capped at half the
room between their own instructions (about 16K) and the compact point: about 3.5K
on a 32K window, 37K on 128K and 65K on 200K.

## Raising a limit

- Set `compact_threshold` on the model (100,000 to 1,000,000) with
  `PUT /v1/models/catalog/models/{key}`, keeping its other fields. The global
  setting changes every model that has no value of its own.
- Keep `default_context_window` at the provider's real figure.
- The cost is usage: a larger session re-reads more on every request, and much
  more after its cache expires. Work out that cost from `turn_logs` first, and
  don't raise a shared model's limit without the number. In December 2026, on an
  installation making about 19,500 calls a day, 300K more cached tokens cost
  about $0.06 per call at list price, half of sessions reached the limit, and
  the cheapest session size was about 150K to 175K. A 500K limit was reverted
  to 250K for that reason.
- If one bot really needs more, set Compact size on its page (Bots → the bot →
  Model), or `agent_compact_size` in bot scope with `PUT /v1/settings`: 100,000
  up to the model's window. Blank follows the model. Never add a second catalog
  model for this. Claude 5 and later already hold 1M tokens under the plain id;
  only Opus 4.6 and Sonnet 4.6 need the `[1m]` id for it.
- Confirm on a finished turn in `turn_logs`, not from the settings.

## Code

| Topic | File (`src/`) |
|---|---|
| Start-fresh decisions, which turns keep their session | `llm_bawt/service/session_lifecycle/auto_new.py` |
| Chat too long for its model | `llm_bawt/service/session_lifecycle/context_fit.py`, limits in `agent_bridge/context_limits.py` |
| Cache expiry | `llm_bawt/service/session_lifecycle/cache_expiry.py` |
| Resolving the threshold for a bot | `llm_bawt/service/core.py` |
| Passing it to the CLI | `claude_code_bridge/context_env.py`, `codex_bridge/context_window.py` |
| New-session size | `llm_bawt/service/routes/history_seed.py` |
| Defaults and help text | `llm_bawt/setting_definitions.py` |
