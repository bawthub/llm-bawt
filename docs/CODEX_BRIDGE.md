# Codex bridge

The Codex bridge runs bots whose harness is `codex`. It has no Compose service
of its own: the main `claude-code-bridge` container starts `python -m codex_bridge`
as a child process ([codex_sidecar.py](../src/claude_code_bridge/codex_sidecar.py)),
with the same image, mounts and environment.

- The child is restarted after 5 seconds, doubling to 5 minutes, whenever it
  exits. An install with no ChatGPT connection exits at startup and keeps
  retrying at that pace. It never takes the Claude bridge down with it.
- House bridges (`BAWT_HOUSE` set) run one harness and don't start it.
- Restarting or recreating `claude-code-bridge` restarts it too.
- Harness and provider are separate choices: GPT models also run on the
  `claude-code` harness through its proxy ([CLAUDE_CODE_BRIDGE.md](CLAUDE_CODE_BRIDGE.md)).

The Codex bridge runs every turn on its own `codex app-server` process. The service entrypoint
is [src/codex_bridge/__main__.py](../src/codex_bridge/__main__.py)
and the bridge logic is
[src/codex_bridge/bridge.py](../src/codex_bridge/bridge.py).

## What it does

- Consumes Redis `chat.send` commands for bots whose `agent_backend` is `codex`.
- Uses the ChatGPT login connected in Providers, not API keys.
- Stores each Codex thread ID and its model on the BawtHub session
  (`sessions.session_metadata.agent_session_keys`).
- Serializes turns per session. A message sent mid-turn is steered into the
  running turn, and Stop interrupts it before anything is killed.
- Runs only the codex version its client was written against
  (`APP_SERVER_VERSION`, the one the image installs). There is no setting for
  another binary: `CODEX_BIN` is ignored, so an install that still sets it uses
  the packaged one.
- Gives each turn its own environment; the bridge's own is never mutated.
- Emits provider-aware native Codex tool events instead of pretending they are
  Claude tool names.
- Stages repo-managed local plugins into the Codex home when enabled.

## Authentication model

The bridge is OAuth-only. On startup it:

- scrubs `OPENAI_API_KEY` and `CODEX_API_KEY` from the environment
- materializes a container-local OAuth bundle from the app's
  `GET /v1/providers/openai_chatgpt/bundle` broker endpoint
- validates that file (`CODEX_AUTH_PATH`, default `/home/bridge/.codex/auth.json`)
- points `CODEX_HOME` at its containing directory

The host's `~/.codex/auth.json` is not used, so a working or broken Codex CLI on
the host says nothing about this bridge. When a login fails, check the ChatGPT
connection in Providers and reconnect it there. The app owns token refresh;
don't copy login files in or add a second refresher.

## Important environment variables

The sidecar sets these defaults for its child, and a value in the container's
environment wins. Compose passes none of them except
`LLM_BAWT_HARNESS_TELEMETRY`, so set the others in a Compose override.

| Variable | Default | Purpose |
|---|---|---|
| `CODEX_AUTH_PATH` | `/home/bridge/.codex/auth.json` | ChatGPT OAuth bundle |
| `CODEX_HOME` | `/home/bridge/.codex` | Codex home |
| `CODEX_MODEL` | `gpt-5.4` | Fallback model when the request omits one |
| `CODEX_BACKEND_NAME` | `codex` | Redis backend filter |
| `CODEX_BRIDGE_HEALTH_PORT` | `8682` | `/health` TCP listener |
| `CODEX_BRIDGE_LOG_LEVEL` | `INFO` | Bridge logging |
| `CODEX_BRIDGE_REQUEST_TIMEOUT` | `900` | Per-turn timeout |
| `CODEX_BRIDGE_CWD` | `/home/bridge/dev` | Codex working directory |
| `CODEX_LOCAL_PLUGINS_ENABLED` | `1` | Install repo-managed local plugins |
| `CODEX_LOCAL_PLUGINS_SRC` | `/home/bridge/dev/agent-skills/codex` | Local plugin source root |
| `CODEX_DEV_ROOT` | `/home/bridge/dev` | Repo root used for local plugin resolution |
| `LLM_BAWT_HARNESS_TELEMETRY` | `0` | `1` lets Codex send OpenAI anonymous usage metrics and feedback uploads again. Off by default: every `codex app-server` run gets `--config analytics.enabled=false --config feedback.enabled=false` (TASK-2683). |

## Trusted BawtHub MCP correlation

The app mints `task_turn_capability` for Codex agent turns and carries it through
the existing Redis command. The bridge creates a fresh subprocess environment
containing that capability plus a signed request envelope bound to
`request_id`, `session_key`, and backend. `local_plugins.py` configures Codex's
`env_http_headers` so only the BawtHub MCP request receives:

- `X-LLM-Bawt-Task-Turn-Context`
- `X-LLM-Bawt-MCP-Request-Context`

Both source environment variables are excluded from model-invoked shell
processes through `shell_environment_policy`; they remain available only to the
Codex process that materializes the MCP HTTP headers.

The MCP server verifies both headers and binds the exact tool name/arguments to
FastMCP's JSON-RPC request ID. The derived tool-use and approval-request IDs are
deterministic, so a retry returns the existing row and does not republish the
approval event. Missing, expired, forged, cross-session, or sentinel context
fails before tool execution, approval persistence, or event publication.

Raw MCP clients remain able to call tools allowed by policy. If a policy
requires approval, an uncorrelated raw request returns
`approval_context_missing` and creates no approval row.

## Session behavior

- Changing the bot's model starts a new Codex thread.
- `/new` and the explicit reset calls clear the saved thread ID.
- `CODEX_HOME/sessions` is linked to `/home/bridge/.claude/codex-sessions`,
  which is on the bridge's persisted mount, so threads survive a recreate.

## Related files

- [src/claude_code_bridge/codex_sidecar.py](../src/claude_code_bridge/codex_sidecar.py)
- [src/llm_bawt/agent_backends/codex.py](../src/llm_bawt/agent_backends/codex.py)
- [src/codex_bridge/local_plugins.py](../src/codex_bridge/local_plugins.py)
- [src/codex_bridge/mcp_context.py](../src/codex_bridge/mcp_context.py)
- [src/codex_bridge/transport.py](../src/codex_bridge/transport.py)
