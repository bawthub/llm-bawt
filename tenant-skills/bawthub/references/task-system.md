# Agent task system: models, dispatch, API routes

> Part of the bawthub skill. Moved verbatim from `bawthub/SKILL.md` (TASK-1640); the rules stay in the parent.

Task pipeline: humans direct → bots plan, execute and verify → a coordinator closes; the operator is asked only for what needs them. Every bot work interaction goes through this.

**Data models** (Prisma): `AgentTask` (`shortId` TASK-N, status QUEUED → PLANNING → REFINED → IN_PROGRESS → REVIEW → COMPLETED/FAILED, NEEDS_USER, `coordinatorBotId`, relations steps[]/project/activities[]/uploads[]) · `AgentStep` (`orderIndex`, PENDING → RUNNING → COMPLETED/FAILED, typed PLAN/READ_FILE/EDIT_FILE/RUN_COMMAND/…) · `AgentProject` (groups tasks; `contextPrompt` injected into agent docs; optional PM bot) · `AgentActivity` (audit log via `recordActivity()`).

**REVIEW goes to the card's coordinator, who BawtHub notifies once per entry. NEEDS_USER is only for a step or decision that needs the operator** ([what qualifies](../../agent-system/SKILL.md)): set `check_links` (app-relative pages with plain steps, required for bots; open each first). For everything else, UI included, a coordinator checks peer-review (Tier 0: self-check), attributable pushed commit and test/live-check receipts, then closes complete tasks as COMPLETED. Never close incomplete work or clear BUG. Steps MAY be COMPLETED by agents.

**Dispatch:** every button uses the one route, `POST /api/tasks/tasks/[id]/dispatch` `{botId, userId, mode: execute|plan|review, note, freshContext, reopen}`. The server claims the task, builds the prompt (`server/lib/taskDispatchService.ts`), sends it to llm-bawt and answers once the bot has the message. A send that definitely failed is a 502 `dispatch_failed` with the reason, and the task reads FAILED. `POST …/dispatch/prompt` `{mode, note}` returns the same prompt unsent (Copy Prompt). Never build a dispatch prompt in the client.

### API routes (all under `/api/tasks/` — old `/api/agents/*` paths are gone)

`tasks` (GET/POST) · `tasks/[id]` (GET/PATCH/DELETE) · `tasks/[id]/steps[/[stepId]]` · `tasks/[id]/dispatch[/prompt]` · `tasks/[id]/promote` · `tasks/[id]/regenerate` · `tasks/[id]/dependencies` · `tasks/reorder` · `projects[/[id]]` · `projects/[id]/context` · `activity` · `docs` (`?task=ID`) · `grid`

Live API reference: `GET /api/tasks/docs` on the configured frontend origin. The `DOCS_TEMPLATE` in the docs route is a fallback — llm-bawt's `agents.docs` prompt may shadow edits. `shortId` is server-generated; don't let callers set it.
