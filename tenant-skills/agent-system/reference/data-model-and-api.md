# Agent system: data model, API and file locations

> Part of the agent-system skill. Moved verbatim from the parent SKILL.md (TASK-1640).

### Data Models (Prisma)

**AgentTask** — the core work unit
- `id`, `shortId` (e.g. "TASK-42"), `title`, `description`, `imageUrls`
- `status`: QUEUED → PLANNING → REFINED → IN_PROGRESS → REVIEW → COMPLETED;
  `REVIEW` is the coordinator's check, `NEEDS_USER` when the operator is needed, `BLOCKED` for concrete internal or external
  dependencies (lifecycle and one-task-per-bot rule: parent agent-system skill;
  also FAILED, BUG, CANCELLED, DELETED)
- `priority`: URGENT | HIGH | MEDIUM | LOW | NONE
- `coordinatorBotId` — the coordinator told when the card reaches REVIEW. Picked when a bot is assigned
  (fewest open cards, then least recently given one: `coordinatorSetAt`) unless one is named
- `response` — agent's summary when done
- `modelId` — which model worked on it
- `planned` (boolean) — whether a project manager has spec'd it out
- `projectId`, `agentBotId`, `position` (for ordering)
- Relations: steps[], project, activities[], uploads[]

**AgentStep** — sub-units of work within a task
- `taskId`, `orderIndex`, `title`, `output`, `filePath`
- `status`: PENDING → RUNNING → COMPLETED | FAILED | SKIPPED
- `type`: PLAN, READ_FILE, EDIT_FILE, CREATE_FILE, DELETE_FILE, RUN_COMMAND, SEARCH, ASK_USER, REVIEW

**AgentProject** — groups tasks with shared context
- `name` (unique), `description`, `contextPrompt` (injected into agent docs)
- `color`, `icon`, `agentBotId` (optional project manager bot)
- Relations: tasks[], activities[], uploads[]

**AgentActivity** — audit log
- `type` (e.g. task.created, task.status_changed, step.status_changed, task.dispatched)
- `actorType`: user | bot | system | cron
- `actorId`, `taskId`, `projectId`, `meta` (JSON)

**Upload** — files attached to tasks or projects
- `sha256` (unique), `filename`, `mimeType`, `sizeBytes`, `width`, `height`
- Can belong to a task or project

### API Endpoints

All under `/api/tasks/` (renamed from `/api/agents/` — old paths no longer exist):

| Route | Methods | Purpose |
|---|---|---|
| `tasks` | GET, POST | List/Search/Create (see query params below) |
| `tasks/[id]` | GET, PATCH, DELETE | Single task CRUD |
| `tasks/[id]/steps` | POST | Create steps (single or batch) |
| `tasks/[id]/steps/[stepId]` | PATCH, DELETE | Update/delete a step |
| `tasks/[id]/dispatch` | POST | Start a bot on a task: `{botId, mode: execute\|plan\|review, note, freshContext, reopen}` (`review` needs a note) |
| `tasks/[id]/dispatch/prompt` | POST | The prompt that dispatch would send, unsent: `{mode, note}` |
| `tasks/[id]/promote` | POST | Convert task into a project |
| `tasks/[id]/regenerate` | POST | AI-regenerate title + steps from description |
| `tasks/[id]/dependencies` | GET, POST, DELETE | Task dependency management |
| `tasks/reorder` | POST | Reorder tasks (update positions) |
| `projects` | GET, POST | List / Create projects |
| `projects/[id]` | GET, PATCH, DELETE | Single project CRUD |
| `projects/[id]/context` | GET | Plain-text project context for agents |
| `activity` | GET | Activity log (filterable by type, actorId, taskId, projectId) |
| `docs` | GET | Agent-readable docs (optionally with `?task=ID`) |
| `grid` | GET | Grid view data |

### GET /api/tasks/tasks Query Params

| Param | Description |
|---|---|
| `q` | **Full-text search** across title, description, and shortId (case-insensitive substring) |
| `status` | Filter by status (QUEUED, IN_PROGRESS, REVIEW, NEEDS_USER, COMPLETED, FAILED, etc.) |
| `projectId` | Filter by project ID, or `"none"` for unassigned tasks |
| `agentBotId` | Filter by assigned bot |
| `sort` | `"position"` (default if projectId set) or `"updated"` (default otherwise) |
| `limit` | Pagination limit (default 50) |
| `offset` | Pagination offset (default 0) |

### File Locations

- API routes: `frontend/server/routes/tasks.ts` and the `task-*.ts` files beside it
- Prisma schema: `frontend/prisma/schema.prisma`
- Activity helper: `frontend/server/lib/agentActivity.ts`
- Frontend pages: `frontend/src/app/(app)/(dashboard)/tasks/`
- Dispatch and its prompt: `frontend/server/lib/taskDispatchService.ts`
- Task edits from the UI: `frontend/src/app/tasks/taskEdits.ts`
- Docs endpoint: `GET /api/tasks/docs` in `frontend/server/routes/tasks.ts`

## When Enhancing This System

- **New endpoints**: Add a focused `frontend/server/routes/task-*.ts` module registered in `tasks.ts`, follow the existing pattern (prisma queries, JSON responses, activity recording).
- **Schema changes**: Edit `frontend/prisma/schema.prisma`, and commit a migration for it ([how](../../bawthub/references/architecture.md)). Never run `prisma migrate dev` or `db push` on a shared database.
- **New activity types**: Use `recordActivity()` from `lib/agentActivity.ts`. Follow the `noun.verb` naming convention (e.g. `task.created`, `step.status_changed`).
- **Docs updates**: If you add new endpoints or change the workflow, update the `DOCS_TEMPLATE` in the docs route so agents stay informed.
- **Frontend**: Agent UI lives in `frontend/src/app/(app)/(dashboard)/tasks/`. Uses TanStack Query for data fetching. Every task edit goes through `useTaskMutation` in `taskEdits.ts`, which updates all open views at once; don't patch caches or refetch by hand.
