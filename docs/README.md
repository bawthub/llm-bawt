# Docs index

Each page describes how something works now. Plans, dated test results and rollout
notes belong on their task card, not here. `tests/test_docs_index.py` fails when a page
is missing from this list.

## API and tools

- [API_AUTH.md](./API_AUTH.md): who may call `/v1/*`, keys and rollout
- [MCP_SERVER.md](./MCP_SERVER.md): the tools bots use
- [MCP_TOOL_DESIGN.md](./MCP_TOOL_DESIGN.md): rules for adding or changing a tool
- [MCP_BOT_ACCESS.md](./MCP_BOT_ACCESS.md): which bots' data a bot may read
- [MESSAGE_RETRIEVAL.md](./MESSAGE_RETRIEVAL.md): finding messages and reading around them
- [ISOLATED_RECALL.md](./ISOLATED_RECALL.md): answering questions about the past
- [TOOL_CALL_LOOKUP.md](./TOOL_CALL_LOOKUP.md): looking up recorded tool calls
- [approval-policies.md](./approval-policies.md): which tool calls need approval

## Chat, turns and deliveries

- [INTER_BOT_COMMUNICATION.md](./INTER_BOT_COMMUNICATION.md): messages between bots
- [MESSAGE_ROUTING.md](./MESSAGE_ROUTING.md): letting BawtHub pick the bot
- [CHAT_ABORT_LIFECYCLE.md](./CHAT_ABORT_LIFECYCLE.md): stopping a turn
- [CHANGED_FILE_COMMIT_RECONCILIATION.md](./CHANGED_FILE_COMMIT_RECONCILIATION.md): matching a turn's file changes to commits
- [COMMIT_AUTHORSHIP.md](./COMMIT_AUTHORSHIP.md): linking a commit to the turn that made it
- [TURN_DURATION_STATS.md](./TURN_DURATION_STATS.md): turn timing figures

## Memory, sessions and context

- [WORKING_MEMORY.md](./WORKING_MEMORY.md): a bot's own to-do list
- [MEMORY_OWNERSHIP.md](./MEMORY_OWNERSHIP.md): whose history a message belongs to
- [AGENT_CONTEXT_CONTROL.md](./AGENT_CONTEXT_CONTROL.md): resetting and compacting a bot's context
- [COMPACTION_POLICY.md](./COMPACTION_POLICY.md): what a compaction summary keeps
- [COMPACTION_MAINTENANCE.md](./COMPACTION_MAINTENANCE.md): messages sent during a compaction
- [SESSION_CONTINUITY_VIEWER.md](./SESSION_CONTINUITY_VIEWER.md): seeing what a new session carried over

## Agent bridges and model proxy

- [CLAUDE_CODE_BRIDGE.md](./CLAUDE_CODE_BRIDGE.md) and [CODEX_BRIDGE.md](./CODEX_BRIDGE.md)
- [AGENT_BRIDGE_NODE.md](./AGENT_BRIDGE_NODE.md): Node and pinned versions in the bridge image
- [HOUSES.md](./HOUSES.md): extra bridges with their own checkout, and previews
- [REA_INTEGRATION.md](./REA_INTEGRATION.md): optional reverse-engineering tools
- [CHATGPT_RESPONSES_TRANSPORT.md](./CHATGPT_RESPONSES_TRANSPORT.md): how the proxy talks to ChatGPT
- [chatgpt-proxy-concurrency.md](./chatgpt-proxy-concurrency.md): parallel requests and cache identity
- [OPENAI_PROXY_REASONING.md](./OPENAI_PROXY_REASONING.md): carrying OpenAI reasoning between turns
- [PROXY_TEXT_RECOVERY.md](./PROXY_TEXT_RECOVERY.md): resuming a reply after a dropped stream

## Bots, prompts and background work

- [BOT_TAGS.md](./BOT_TAGS.md): tags and the abilities they give
- [BOT_PURGE_PREVIEW.md](./BOT_PURGE_PREVIEW.md): permanently deleting a bot
- [PRODUCT_DEFAULTS.md](./PRODUCT_DEFAULTS.md): shipped prompts and an install's own edits
- [PROMPT_SCHEDULING.md](./PROMPT_SCHEDULING.md): scheduled prompts and wake-ups
- [BACKGROUND_SCHEDULER.md](./BACKGROUND_SCHEDULER.md) and [SCHEDULER_PARAMETERS.md](./SCHEDULER_PARAMETERS.md): maintenance jobs
- [MAINTENANCE_MODEL_FALLBACK.md](./MAINTENANCE_MODEL_FALLBACK.md): the backup maintenance model

## Integrations, media and voice

- [INTEGRATION_CONNECTIONS.md](./INTEGRATION_CONNECTIONS.md): connected accounts
- [X_INTEGRATION.md](./X_INTEGRATION.md): searching X
- [usage-endpoint.md](./usage-endpoint.md): provider usage and limits
- [HOME_AUDIO.md](./HOME_AUDIO.md): speaking on Google speakers and displays
- [VOICE_CREDENTIAL.md](./VOICE_CREDENTIAL.md): the voice service's own key
- [GPU_RESOURCE_HANDOFF_CONTRACT.md](./GPU_RESOURCE_HANDOFF_CONTRACT.md): sharing one GPU between voice and video

## Running and testing

- [OPERATIONS_RUNNER.md](./OPERATIONS_RUNNER.md): restarts, image updates and other operations
- [OBJECT_STORE_MIGRATION.md](./OBJECT_STORE_MIGRATION.md): changing the storage bucket, endpoint or key
- [CRAWL4AI_REKEY.md](./CRAWL4AI_REKEY.md): changing the Crawl4AI key
- [APP_EVENT_LOOP_METRICS.md](./APP_EVENT_LOOP_METRICS.md): finding what blocks the app
- [TESTING.md](./TESTING.md): the test suites
- [GENERAL_USE_CONTRACT.md](./GENERAL_USE_CONTRACT.md): keeping one install's details out of the product
