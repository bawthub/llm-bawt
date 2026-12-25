# llm-bawt

`llm-bawt` is the backend behind [BawtHub](https://bawthub.com/). It keeps each bot, thread, memory, profile, and task on the server so the same conversation can continue across the web app, voice surfaces, and the `bh` CLI.

The public site describes BawtHub as "one conversation, every device." This repo is the part that makes that true: one API, one history store, one memory system, one bot registry, and optional agent bridges that let bots do real work.

## What This Repo Powers

- Persistent bot threads shared across BawtHub web, voice, and CLI
- Bot profiles stored in Postgres, including prompts, voices, tool access, and default models
- OpenAI-compatible chat streaming at `POST /v1/chat/completions`
- Per-bot history, summaries, memory, and user/bot profiles
- Agent backends for Claude Code and Codex
- Task submission/status APIs used by the BawtHub agent dashboard
- Media upload/storage routes for chat attachments and generated assets
- Local embedding and optional local model support through `local-model-bridge`

## BawtHub Architecture

```text
BawtHub surfaces
  web app          voice pipeline         bh CLI 
      \                 |                  /
       \                |                 /
        -> llm-bawt service (:8642) <----
              |- chat streaming + tool loop
              |- bot profiles + model catalog
              |- history + summarization
              |- memory + profile storage
              |- tasks + turn logs + media
              `- OpenAI-compatible API

        -> llm-bawt MCP server (:8001)
              |- memory tools
              |- profile/history tools
              `- task/self-recap tools

        -> optional bridges
              `- claude-code-bridge (Claude Code and Codex agents, all providers)

        -> ops-reconciler (runs approved service operations)

        -> backing services
              |- PostgreSQL
              |- Redis
              |- local-model-bridge
              `- Crawl4AI / Playwright MCP / provider APIs
```

## Main Runtime Pieces

### Core service

The FastAPI app on port `8642` is the system of record for BawtHub conversations. It owns chat streaming, bot resolution, model selection, memory retrieval, history persistence, profile access, task APIs, media routes, and admin endpoints.

### MCP server

The MCP server on port `8001` exposes memory/history/profile/task tools to agent runtimes. BawtHub's agent surfaces and bridge workers rely on this layer for structured tool access.

### Bridges

- `claude-code-bridge` runs Claude Agent SDK bots, including GPT bots through its Anthropic-compatible proxy. It also starts the native Codex agent (`src/codex_bridge/`) as a child process, so both harnesses live in one container. The harness does not determine the model provider. See [CLAUDE_CODE_BRIDGE.md](docs/CLAUDE_CODE_BRIDGE.md) and [CODEX_BRIDGE.md](docs/CODEX_BRIDGE.md).

### Ops service

`ops-reconciler` is a separate container and the only Compose service that holds the Docker socket. It runs approved restarts, deployments and test runs; the app only prepares them. See [OPERATIONS_RUNNER.md](docs/OPERATIONS_RUNNER.md).

### Storage

- PostgreSQL stores bot profiles, message history, summaries, memories, turn logs, tasks, and entity profiles. The app upgrades its schema at startup (`migrations/`).
- Redis carries bridge command/event traffic.
- `local-model-bridge` serves embeddings and optional local inference.

## Key API Surfaces

These are the endpoints BawtHub depends on most:

- `POST /v1/chat/completions` — streaming chat/tool execution
- `POST /v1/chat/session/reset` — reset an agent-backed bot session
- `GET /v1/models` — OpenAI-compatible model list
- `/v1/models/catalog/*` — normalized model, access-path, endpoint CRUD and
  harness cascade filters. The alias-keyed `/v1/models/definitions/*` routes
  remain as a guarded compatibility surface during cutover.
- `GET /v1/bots` and `/v1/bots/{slug}/profile` — bot registry and config
- `GET /v1/history`, `/v1/history/around`, `POST /v1/history/search_all` — thread history and message search
- `GET/POST /v1/memory/*` — memory operations
- `GET/PATCH /v1/profiles/*` — user and bot profiles
- `POST /v1/tasks` and `GET /v1/tasks/{task_id}` — agent task pipeline entrypoints
- `GET /health` — service health

## Install

To run BawtHub, use its installer. It sets up this service, the web app, a database and the secrets, on a computer with or without a GPU:

```bash
curl -fsSL https://github.com/bawthub/bawthub/releases/latest/download/install.sh | bash
```

See [Installing, updating and removing](https://github.com/bawthub/bawthub/blob/main/docs/INSTALL.md). The Compose files in this repo belong to the project's own source installation. They expect its database, secret files, skills checkout and NVIDIA GPU, so they are not a way to try BawtHub.

For a source installation, copy `.env.docker` to `.env` and fill in your values. It turns login checks on and publishes the API (8642) and the bot tool server (8001) on this computer only. Keep those lines: without them both ports are open to your whole network with no login. See [API authentication](docs/API_AUTH.md).

API keys and logins are connected in Settings → Providers and stored encrypted in the database. A provider with no stored key may still use an older environment variable such as `ZAI_API_KEY`, and logs a warning when it does. The remaining settings and their defaults are in [.env.docker](.env.docker).

## Develop

```bash
git clone https://github.com/bawthub/llm-bawt.git
cd llm-bawt
make dev           # sync .venv (needs uv and Python 3.12+)
make test          # unit tests, no services needed
make test-offline  # complete offline suite, needs Docker
make lint
```

`make test-offline` is the whole suite for an outside contributor. `make test-all` adds a check against the maintainers' private word list and stops without it. See [docs/TESTING.md](docs/TESTING.md) for targeted runs, private PostgreSQL and the safety rules.

To run the service from a checkout, give it a PostgreSQL database with the [pgvector](https://github.com/pgvector/pgvector) extension available, and Redis, in `.env` (or `~/.config/llm-bawt/.env`), then:

```bash
./server.sh start --dev --stdout
```

## Repo Map

```text
src/llm_bawt/
  service/         FastAPI app: chat streaming, routes, usage, background jobs
  mcp_server/      MCP server and its tools
  ops/             service operations; runs in its own container
  agent_backends/  the app's side of the agent bridges
  sessions/        threads and their persistence
  memory/          messages, summaries, memories
  media/           attachments, generated media, storage backends
  task_chain/      keeps assigned cards moving
  integrations/    Home Assistant, mail, notes and other providers
  utils/           config, database engines, shared helpers

src/agent_bridge/          code shared by every bridge
src/claude_code_bridge/    Claude Code bridge and its model proxy
src/codex_bridge/          native Codex backend, run by the Claude Code bridge
src/local_model_bridge/    embeddings and local models
```

A route belongs in `service/routes/`, an MCP tool in `mcp_server/`, and the logic both need in its own module below `llm_bawt/`. Bridges talk to the app over Redis and HTTP and share only `agent_bridge/`.

## BawtHub-Facing Behavior

The important design choice is that the thread does not live in the client. BawtHub surfaces are just views into server-side state held here:

- A phone voice turn and a desktop text turn can hit the same bot thread.
- A terminal `bh chat -b helper "status?"` turn can resume the same conversation BawtHub shows in the browser.
- Tool calls, summaries, memories, and task progress are stored centrally instead of inside one app session.
- Bots can hand work to other bots through bridge and MCP tooling while the UI stays attached to the same thread.

## Additional Docs

See the [docs index](docs/README.md).

## License

PolyForm Noncommercial 1.0.0 (personal, non-commercial use only) — see [LICENSE](LICENSE).
