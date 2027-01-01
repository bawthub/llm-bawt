# llm-bawt architecture map

Moved from the parent `SKILL.md` (TASK-1640). Read when you need the layout, routes, request pipeline or config names.

## Tech Stack

Python 3.12+/FastAPI (port 8642) · PostgreSQL 15+ with pgvector · Redis (agent bridge transport) · MiniLM embeddings via `local-model-bridge` HTTP (app is CPU-only) · LLM clients: OpenAI, Grok/xAI, OpenAI Responses API · Local inference: GGUF (llama-cpp), vLLM in `local-model-bridge` · Agent SDKs: Claude Agent SDK, Codex SDK · Package manager: **uv**

## Architecture

```
BawtHub Frontend (port 3000)
  ↓ /v1/chat/completions
llm-bawt (port 8642)
  ├─ Bot Manager       → personality, model selection
  ├─ Memory System     → pgvector semantic search
  ├─ Tool System       → memory, web search, home assistant
  ├─ History Manager   → conversation persistence
  ├─ Profile Manager   → user attributes
  └─ Agent Backends    → Redis → Claude Code Bridge (native Anthropic or proxy)
```

## Directory Structure

```
src/llm_bawt/
├── service/            # api.py (FastAPI app), background_service.py (chat entry point),
│                       #   turn_stream_worker.py and turn_terminal_*.py (one turn's run and end),
│                       #   scheduler.py, routes/, jobs/, providers/ (connections), usage/
├── delivery/           # Bot-to-bot messages: send, claim, steer, retry, settle
├── core/               # base.py (one model call), prompt_builder.py, prompt_sections.py
├── clients/            # One client per model API; agent_backend_client.py goes through Redis
├── memory/             # Messages and summaries, session search, companion memory
├── recall/  retrieval/ # History search behind context_recall and messages_find
├── working_memory/     # Each bot's short todo list
├── mcp_server/         # server.py (port 8001, runs INSIDE app container) and one *_tools.py per area
├── ops/                # Service operations: admission, jobs, reconciler
├── search/             # Brave, Tavily, DuckDuckGo, Reddit
├── media/              # Media library (arr integration, object store)
├── approvals/          # Tool approval rules, requests and their results
├── prompts/            # Prompt registry and shipped prompt texts
├── task_chain/  sessions/  bot_tags/  bot_access/  integrations/  playground/
├── agent_backends/  adapters/  models/  tools/  shared/  utils/
├── bots.py             # Bot personality system (DB-driven)
└── profiles.py  runtime_settings.py  setting_definitions.py

src/agent_bridge/       # Shared bridge package (approval engine, events, publisher,
                        #   subscriber, session queue)
src/claude_code_bridge/ # Claude Agent SDK bridge
    └── proxy/          # Anthropic-compat proxy → reference/anthropic-proxy.md
src/codex_bridge/       # Native Codex backend; runs as a child process of the Claude bridge container
src/local_model_bridge/ # GPU inference + embeddings (ports 8683/8684)
```

## API Endpoints

Direct calls need a caller key (TASK-2380): prefer MCP tools and keyed helpers such as `bawt-upload`; for raw curl/urllib, send `X-LLM-Bawt-Key: $(cat "$LLM_BAWT_API_KEY_FILE")`.

| Route | Method | Purpose |
|-------|--------|---------|
| `/v1/chat/completions` | POST | OpenAI-compatible chat (streaming/non-streaming) |
| `/v1/chat/abort` | POST | Abort in-flight generation by turn ID |
| `/v1/chat/session/reset` | POST | Reset agent backend session |
| `/v1/bots` · `/v1/bots/{slug}/profile` | GET/POST/PUT/PATCH | Bot list + personality management |
| `/v1/models` | GET | List available models |
| `/v1/memory/*` · `/v1/history/*` | GET/POST | Memory + history |
| `/v1/tasks` · `/v1/tasks/{id}` | POST/GET | Background tasks (`?wait=true&timeout=30`) |
| `/v1/personas` · `/v1/personas/{id}` | CRUD | Persona registry → `reference/personas.md` |
| `/v1/admin/*` | POST | Reload bots, models, settings, tool-approval policies |
| `/v1/usage` | GET | Subscription/plan usage → `reference/claude-credentials-usage.md` |
| `/v1/uploads` · `/v1/uploads/{id}[/full|/thumb|/preview]` | POST/GET/DELETE | Content-addressed media store on Garage S3 — **any file type** (TASK-847): images → WebP at most 1568px (what models read) + variants, plus the picture at its own size at `/full` when it came from the user or was generated; everything else verbatim. Response carries `public_url` (BawtHub `/api/chat/uploads/<id>`). Agents: `bawt-upload <path>` prints the user-clickable link — paste it as a markdown link; `http://app:8642/...` URLs are curl-only |
| `/v1/inter-bot-deliveries*` | POST/GET | Durable deliveries → `reference/inter-bot-deliveries.md` |
| `/v1/turn-changed-files*` | GET/POST | Turn-time file snapshots → `reference/task-conversation.md` |
| `/health` | GET | Service diagnostics |

## Chat Request Pipeline

Every `/v1/chat/completions` request: 1 Pre-process → 2 Context build (system prompt from bot config + profile) → 3 Companion memory (if `augment_memory`) → 4 History filter (token budget) → 5 Message assembly → 6 Execute (LLM client + tool loop, or agent bridge) → 7 Post-process (history persist, turn log).

Request extensions beyond OpenAI spec: `bot_id`, `augment_memory`, `include_summaries` (dead legacy — see below), `tts_mode`, `user` (memory/history scoping), `session_id`.

## Agent backend routing

```
App → AgentBackendClient → Redis command queue → bridge → external agent
                                              ↘ Redis event stream → app
```
Current mansion: Redis → claude-code-bridge → Claude Agent SDK (stdio),
using native Anthropic or the in-process proxy for GPT/other providers.
GPT model choice does not imply a Codex harness. The `codex` harness is a
supported option for OpenAI models: the mansion claude-code-bridge runs
`python -m codex_bridge` as a supervised child process (no separate service),
and optional Codex houses remain. Both harnesses use the shared `AgentEvent`
format.

### Bridge incident routing

"Claude bridge bots not responding" → check the llm-bawt Claude bridge path first (bridge container health/logs, Redis flow, app routing) — NOT legacy `ask-llm`/webhook docs.

### Reading logs

Containers log one line per event in logfmt: `<UTC ISO ts> <LEVEL> <component> <event> req=… bot=… task=… <fields>`, e.g. `2026-11-14T09:11:07.692Z INFO bridge tool_end req=req_delivery_… tool=Edit tool_use=toolu_… session=<bot>:<user> ms=52 error=False`. Grep the event name or a correlation field (`grep 'req=req_delivery_7f95'`, `grep ' ERROR '`), not prose. INFO means a state change worth having in an incident; per-poll, per-chunk and successful token/health checks are DEBUG. 2xx/3xx on polling paths are not access-logged; 4xx/5xx always are. Tokens, headers and message bodies are never logged. `LOG_FORMAT=json` switches to JSON. Older prose messages (`startup recovery check`, `quiesce control`, `cancel notice`) are still greppable as written. `docker logs` only covers the current container and is lost on recreate; where a deployment keeps copies, its local-infrastructure skill says where.

## Agent Task Execution

BawtHub owns task state; llm-bawt is the execution engine. Dispatch = BawtHub calls `/v1/chat/completions` with the task prompt → bot resolved → agent bridge (or direct LLM) → SSE stream back → agent PATCHes step status to BawtHub's `/api/tasks/*` during work → turn log records everything.

## Memory System

Everything is namespaced by `(bot_id, user_id)` and never crosses bots. Companion memory (`memory/companion_*.py`) keeps significant moments and digests; each turn offers at most two moments, chosen from the user's message, a due follow-up or an anniversary. Working memory is the bot's own short todo list (repo `docs/WORKING_MEMORY.md`). Older history comes back through `context_recall` and session search. All of it is exposed as MCP tools on port 8001 (the server runs inside the app container). Embeddings come from the local model bridge (`memory/embeddings.py`).

## Tool System

Native function calling (OpenAI/Grok) or ReAct text mode (GGUF/vLLM). Tools: `memory`, `history`, `profile`, `search`, `web_fetch`, `home`, `model`, `time`.

## Key Config

`LLM_BAWT_SERVICE_PORT=8642` · `LLM_BAWT_POSTGRES_*` · `LLM_BAWT_REDIS_URL` · `LLM_BAWT_DEFAULT_BOT` · `LLM_BAWT_DEFAULT_MODEL_ALIAS` · `LLM_BAWT_SCHEDULER_ENABLED` · `OPENAI_API_KEY` · `LLM_BAWT_XAI_API_KEY`
