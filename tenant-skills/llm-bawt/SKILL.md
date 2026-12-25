---
name: llm-bawt
description: Work in llm-bawt, the orchestration backend for bots, memory, tools and agent bridges. Routes to relevant architecture, testing, deployment and runtime references.
---

# llm-bawt

LLM orchestration, bots, memory, tools and agent bridges. In the llm-bawt checkout, the default ports are app port 8642, MCP 8001. Canonical branch `master`.

Workflow: [git-commits](../git-commits/SKILL.md), [agent-system](../agent-system/SKILL.md), [bawthub-ops](../bawthub-ops/SKILL.md).

Configuration lives in the DB. Bots resolve pinned endpoint IDs and tags/capabilities. Agent prompts are pinned per session; edits take effect at the next supported boundary. The app owns OAuth refresh; do not add another refresher. Read the specific subsystem reference before changing a sensitive boundary.

Prompt DB edits are tenant overrides, not automatic product releases. For default inheritance, reset, selected approved fixture export and drift, use [product defaults](reference/product-defaults.md); never hand-maintain a second prompt body.

## Stopping jobs safely

On the host or inside the bridge, never stop jobs by name/pattern with `pkill`, `killall`, or `pkill -f`: bot processes carry skill words in their argv and can match. Use the PID or process group recorded at launch, or the queue's own cancel command. If the PID is unknown, list candidates with `pgrep -a` and read their command lines before selecting a target.

## Long-running work

The Claude bridge ends a turn after 300 s with no SDK output, and a turn holding its result for its own background shells or subagents after 900 s. Before either kill it checks the turn's processes and extends while they use CPU or start new children, up to one hour past the limit. A message that arrives while a turn holds its result ends that wait, and the next turn kills the held shell. Never hold a turn open for a long test suite: start it the way [testing](reference/testing.md) says, then end your turn. Don't block a turn on a scrub, VM push or bootstrap either: launch it as a durable host job (`systemd-run --user --collect` or `nohup`, with a log and receipt; `--collect` stops a failed run lingering as a failed unit that pages echo's alert), read its state once, record it on the card, and set a callback for the result. An SDK background shell can't carry such work. After an abort, check with `pgrep -a` for a surviving run before starting another.

## Technical references

| If your task touches… | Read first |
|---|---|
| Layout, directory map, API routes, request pipeline, request extensions, bot types, memory/tool systems, config names, task dispatch, "Claude bridge bots not responding" | `reference/architecture.md` |
| Houses, assigning a bot to one | `reference/houses.md` |
| Running tests, long test suites, where a given test or UI check runs, timing-test rules | [reference/testing.md](reference/testing.md) |
| Shipping a code change, what to restart vs rebuild, worktree-to-shared integration, release tags, self-deploy | reference/deploying.md (not included in this install) |
| Ops catalog, executor, ops approvals, any service mutation | `../bawthub-ops/SKILL.md` + `reference/ops-actions.md` |
| Anthropic-compat proxy (`claude_code_bridge/proxy/`), adapters, ChatGPT-OAuth 401/400s | `reference/anthropic-proxy.md` |
| Claude credentials, `/v1/usage`, Reconnect | `reference/claude-credentials-usage.md` |
| Personas / `prompt_override_id` | `reference/personas.md` |
| Prompt product defaults vs tenant overrides, promotion, seeding and drift | `reference/product-defaults.md` |
| Task capability, non-activating sessions, MCP task tools, `/v1/turn-changed-files*` | `reference/task-conversation.md` (cross-stack: `agent-system/task-conversation-architecture.md`) |
| `<mcp>bots_send_message`, deliveries, `agent_context_*` | `reference/inter-bot-deliveries.md` |
| Agent persona loss, prompt change not taking effect, cache cost, `agents.global_prompt` edits | `reference/agent-system-prompt.md` |
| Prompt assembly order, every bot flag's prompt impact | `reference/system-prompt-generation.md` |
| History, summaries, session seeding | `reference/history-context-flow.md` |
| Context limits, compaction, why a bot started a new session, expired prompt cache, raising a model's limit | [reference/session-limits.md](reference/session-limits.md) |
| Conversation storage, session scoping, tool-call rendering, model catalog | `reference/data-model.md` |
| Anything that runs on a timer, "is X running" | `reference/background-jobs.md` |
| Security findings | `reference/security-model.md` |
| "This action requires user approval" | `reference/approval-policies.md` |
| OOP/ABC, monolith split, slug-literal decisions | reference/code-standards.md (not included in this install) |
