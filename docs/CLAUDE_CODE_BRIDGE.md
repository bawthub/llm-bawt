# Claude Code Bridge

The Claude Code bridge runs agent-backed bots through the Claude Agent SDK.
The entrypoint is [src/claude_code_bridge/__main__.py](../src/claude_code_bridge/__main__.py)
and the bridge logic is
[src/claude_code_bridge/bridge.py](../src/claude_code_bridge/bridge.py).

## What it does

- Consumes Redis `chat.send` commands for bots whose `agent_backend` is `claude-code`.
- Spawns Claude Agent SDK turns and streams normalized `AgentEvent`s back to the app.
- Stores each SDK session ID and its model on the BawtHub session
  (`sessions.session_metadata.agent_session_keys`).
- Supports `/new` and explicit reset RPCs by clearing the stored SDK session.
- Enforces approval-gated tool policies in the bridge before tool execution.
- Starts the Codex bridge as a child process ([CODEX_BRIDGE.md](CODEX_BRIDGE.md)).
- Can proxy non-Anthropic providers through an Anthropic-compatible local proxy.

## Model resolution

The bridge does not have a meaningful global default model. The app resolves the
bot's `default_model` alias from the model catalog and sends the resulting
`model_id` with each request.

Common shapes:

- Plain Anthropic aliases for native Claude use.
- `openai_chatgpt/<model>` for ChatGPT-subscription routing through the proxy.
- `zai/<model>` for z.ai / GLM routing through the proxy.
- `xai/<model>` for xAI / Grok routing through the proxy (e.g. `xai/grok-4.5`).
- `moonshot/<model>` for Moonshot OpenPlatform's Anthropic-compatible API.
- `kimi_coding/<model>` for the Kimi For Coding subscription's Chat Completions API.

If a bot has `agent_backend="claude-code"` but no valid `default_model`, the
turn is rejected.

## Authentication

Every credential comes from the app, which keeps the accounts and keys
connected in Providers and refreshes them. The bridge asks for one on each use,
so a reconnect takes effect without a restart. It reads no login file and no
provider key from the environment.

- Native Claude turns use the credential of the bot's endpoint: the connected
  Claude subscription, or the connected Anthropic API key. A missing one fails
  the turn; the other is never used in its place.
- Proxied models use the matching connection (ChatGPT, OpenAI, xAI, z.ai,
  Moonshot, Kimi For Coding, OpenRouter).
- The bridge authenticates to the app with the token files Compose mounts
  (`BRIDGE_BROKER_TOKEN_FILE`, `LLM_BAWT_API_KEY_FILE`), which the app writes.

## Important environment variables

Compose sets the ones marked "Compose"; set any other in a Compose override.

| Variable | Default | Purpose |
|---|---|---|
| `CLAUDE_CODE_BRIDGE_LOG_LEVEL` | `INFO` | Bridge logging (Compose) |
| `CLAUDE_CODE_BRIDGE_HEALTH_PORT` | `8681` | `/health` TCP listener |
| `CLAUDE_CODE_REQUEST_TIMEOUT` | `300` | Seconds a turn may go without output; running tools extend it |
| `CLAUDE_CODE_CWD` | `/home/bridge/dev` | The folder bots start in (Compose). On a volume, so what they save there survives an update; `/app` doesn't |
| `CLAUDE_CODE_PERMISSION_MODE` | `bypassPermissions` | SDK permission mode (Compose) |
| `CLAUDE_CODE_ADD_DIRS` | unset | Extra Claude `--add-dir` paths |
| `CLAUDE_CODE_BACKEND_NAME` | `claude-code` | Redis backend filter |
| `CLAUDE_CODE_BRIDGE_PROXY_DISABLED` | unset | Disable the local proxy. Connected Claude logins and Anthropic API keys stop working with it |
| `CLAUDE_CODE_BRIDGE_PROXY_PORT` | `0` | Pin proxy port instead of ephemeral. A model call needs a running turn's pass in its address (`/turn/<token>/…`), so a bare `curl` gets 403 |
| `LOCAL_ANTHROPIC_BASE_URL` | `http://localhost:11434` | Ollama or llama.cpp server for local models (Compose) |
| `LLM_BAWT_CLAUDE_BACKGROUND_TASKS` | `1` | `0` turns off background shells and subagents (Compose) |
| `XAI_WEB_SEARCH` | on | `0` stops Grok using xAI's own web search |
| `XAI_X_SEARCH` | off | `1` lets Grok search X |
| `XAI_BASE_URL`, `OPENAI_API_BASE_URL`, `KIMI_CODING_BASE_URL` | the provider's own | Send that provider's requests to another address |
| `CLAUDE_CODE_APPROVAL_BUNDLE_TTL` | `15` | Approval-policy bundle cache TTL |
| `CLAUDE_CODE_APPROVAL_FAIL_CLOSED` | unset | Fail closed if policy fetch breaks |
| `LLM_BAWT_HARNESS_TELEMETRY` | `0` | By default the bridge sets `DISABLE_TELEMETRY=1`, `DISABLE_ERROR_REPORTING=1`, `CLAUDE_CODE_ENABLE_TELEMETRY=0` and `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`. This also suppresses optional directory lookups and CLI update checks; keep the bundled CLI updated through bridge releases. Set `LLM_BAWT_HARNESS_TELEMETRY=1` to stop applying these overrides and use vendor and inherited settings. This is not a network firewall. (Compose) |

## SDK tool policy

The global runtime setting `claude_code_disallowed_tools` controls the base
`ClaudeAgentOptions.disallowed_tools` list. Its code default disables the
harness-only planning and worktree workflows, and Claude's own web search, which
returns no dates and can't be limited to recent news as `web_search` can:

```json
[
  "EnterPlanMode",
  "ExitPlanMode",
  "EnterWorktree",
  "ExitWorktree",
  "WebSearch"
]
```

The app resolves this setting on every Claude Code dispatch and includes it in
the Redis command, so an operator edit takes effect on the **next turn** without
another restart. Proxy-routed turns always add `WebSearch` and `WebFetch`
because those Anthropic server-side tools cannot execute through a non-Anthropic
upstream. An explicit empty list enables every base SDK tool while retaining
those two proxy transport exclusions.

Bots on a local model (Ollama or llama.cpp) also go without the tools in
`claude_code_local_model_disallowed_tools`, because a home computer reads every
prompt token at local speed. By default that is `Agent`, `AskUserQuestion`,
`ListAgents`, `ReportFindings`, `ScheduleWakeup`, `SendMessage` and `Workflow`.
They ask in plain text, and use `bots_send_message` and `schedule_wakeup`
instead. The same turns load only `web_search` up front (the `local_model` list
in `mcp_always_loaded_tools`); the other names are listed and `ToolSearch` loads
any of them. Small models don't think to look a tool up, and made up scores and
links without it. Don't add a "search first" note to their messages: with one,
granite4.1:3b searched less and claimed searches it hadn't done (TASK-4572).

## Tools always ready

The MCP tools a bot has in every message, for chat bots and Claude Code bots
(`src/llm_bawt/ready_tools/`):

    default for its kind + every one of its tags' lists + its own picks - its switch-offs

At most 30 per bot. Grants and approvals still apply. Shared lists are in the
global setting `mcp_always_loaded_tools`, a bot's own changes in `own_ready_tools`.

- `GET /v1/bots/{slug}/ready-tools`: each tool, where it comes from, on or off.
- `PATCH` it with `{add, remove, switch_off, switch_on}`; `DELETE` drops the bot's own changes.
- `GET /v1/ready-tools`: both defaults and every tag's list. `PUT`, `PATCH` or `DELETE`
  `/v1/ready-tools/tags/{tag}`, `/v1/ready-tools/defaults/chat` and `.../defaults/claude`.
- Add `/tools` to a list's path, or `GET /v1/bots/{slug}/tools`, for what it can hold, by server.

A bot does it with `bh api patch /v1/bots/<slug>/ready-tools add:='["web_search"]'` or
`bh api patch /v1/ready-tools/tags/<tag> add:='["web_search"]'`.
Tools of connected servers are named `<server>__<tool>`. Playwright and Crawl4AI
can't be picked: Claude Code loads them directly and preloads a whole server or
none of it. Codex decides for itself what to load.

Manage it in BawtHub under **Tools → Settings → Defaults & Tuning → Global**, or
through `PUT /v1/settings` with a JSON array of tool-name strings. The policy
normalizer trims names, removes duplicates, and safely falls back to the defaults
if a malformed value reaches the bridge.

## Session behavior

- Session IDs are bridge-managed and persisted on the bot profile.
- Changing the resolved model causes the bridge to drop the old session and
  start a fresh one.
- `/new` clears the saved session before the next turn runs.
- Turns for the same session are serialized by `SessionQueue`.

## Docker compose expectations

The main compose stack mounts:

- `${HOME}/dev` at `/home/bridge/dev`
- `${HOME}/.config/claude-code-bridge` at `/home/bridge/.claude`

Bootstrap links the Claude skills directory to `CLAUDE_CODE_SKILLS_PATH` in the
shared dev tree; it is not a separate skills bind.

## Trusted task-turn capability header (TASK-701)

For claude-code bridge turns, the app mints a short-lived Fernet capability
containing the resolved `session_id`, `turn_id`, `trigger_message_id`,
`bot_id`, `user_id`, and `issued_at` (6 h TTL). The bridge forwards it as an
MCP HTTP header on the `bawthub` MCP tool calls only:

    X-LLM-Bawt-Task-Turn-Context: <opaque-fernet-token>

Propagation trail (all in this repo — the bridge is a dumb executor here too):

1. `src/llm_bawt/task_turn_context.py` — `mint_for_agent_turn` mints for
   supported agent backends (`claude-code` and `codex`) with a resolved
   `session_id`. Mint failure logs a warning; the chat turn is never blocked
   over association plumbing.
2. `src/agent_bridge/subscriber.py` — capability rides as one of the
   Redis command fields (`task_turn_capability`).
3. `src/agent_bridge/chat_command.py` → `src/claude_code_bridge/send_attempt.py` →
   `send_stream.py` — reads the field and sets the per-attempt MCP HTTP header.
   The SDK child environment also receives the opaque bearer as
   `LLM_BAWT_TASK_TURN_CONTEXT` for shell helpers. Each attempt gets a fresh
   environment copy; absent context explicitly clears any inherited value.
4. `src/llm_bawt/mcp_server/task_association.py` —
   `TaskTurnCapabilityMiddleware` binds the ASGI header to a `ContextVar`;
   `open_task_turn_context()` verifies the Fernet token in the app process.

The native Codex bridge already supplies the same environment variable through
`codex_mcp_environment`; its MCP correlation also carries a signed request
context. See
[task-conversation.md](../tenant-skills/llm-bawt/reference/task-conversation.md)
for the cross-system diagrams and the internal-listener write contract.

### Git author attribution (TASK-1280)

`GET /v1/git/identity` verifies `X-LLM-Bawt-Task-Turn-Context` using the existing
capability codec. It returns only `bot_id`, `author_name` (the bot slug),
`author_email` (`<slug>@bots.bawt.local`), and `turn_id`. The canonical slug must
match `[a-z0-9][a-z0-9_-]{0,63}`; unsafe identities fail closed rather than being
sanitized. Caller-supplied bot hints are not authority. Missing, invalid, or
expired capabilities return 401; a verified but unsuitable slug returns 403.
Responses are marked `Cache-Control: no-store`.

This is **six-hour bearer attribution, not proof of an active turn**. The route
performs no live-turn or database lookup, so possession remains sufficient
within the existing TTL even after the originating turn ends. The capability
is a secret: do not log it, print it, or persist it in Git configuration. The
identity response contains neither the capability nor provider credentials;
GitHub credential and adapter behavior is unchanged.

### Shared App Git/gh configuration (both harness bridges)

The shared bridge image includes the optional account profile at
`/home/bridge/.config/bawthub-git/gitconfig` through `/etc/gitconfig`. The dev
Compose overlay mounts that profile directory read-only; it sets neither a
`GIT_*` environment variable nor a leading mounted `PATH` entry. The default
image PATH and the ops reconcile runtime guard are unchanged.

The image-owned `/usr/local/bin/gh` dispatcher preserves native `/usr/bin/gh`
when `bawthub.requireTurnIdentity` is absent or false. With opt-in true it
executes the fixed shared `gh-bawthub-app` helper, using `/usr/bin/gh` as the
real CLI and the fixed repository-scoped credential helper. Invalid Git
configuration or a missing opted-in helper fails closed. The existing App
helper still owns host/repository validation and ephemeral token delivery.

This wiring requires a rebuilt bridge image once, followed by the existing
same-image reconcile operation to prove the declared environment and mounts.
Reconcile itself never upgrades an image. A read-only file bind onto
`/usr/local/bin/gh` is not an alternative: the unchanged guard also treats
mounts nested beneath a PATH entry as mounted executable search paths.

## Related files

- [src/llm_bawt/agent_backends/claude_code.py](../src/llm_bawt/agent_backends/claude_code.py)
- [src/claude_code_bridge/proxy/app.py](../src/claude_code_bridge/proxy/app.py)
- [src/llm_bawt/mcp_server/task_association.py](../src/llm_bawt/mcp_server/task_association.py)
- [src/llm_bawt/task_turn_context.py](../src/llm_bawt/task_turn_context.py)
- [docs/approval-policies.md](../docs/approval-policies.md)
- [docs/usage-endpoint.md](../docs/usage-endpoint.md)
