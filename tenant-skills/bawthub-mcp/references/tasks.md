# Tasks, steps, projects

Use `agent-system` for implementation lifecycle and the trusted association
architecture. MCP names below are stable; harnesses may prefix `mcp__bawthub__`.

## Normal workflow

1. Look up cheaply. `<mcp>tasks_board(q=<keyword>)` answers "is X started / who
   has it" in one small call. `<mcp>tasks_list` filters literal `q`, status,
   project (`project_id="none"` means unassigned). `<mcp>tasks_search_semantic(query)`
   finds conceptual matches when keywords miss.
2. `<mcp>tasks_get_context(task_id)` loads the task/project briefing. `<mcp>tasks_get`
   returns the full structured record. Both accept a cuid or `TASK-N`.
3. Begin actual work with `<mcp>tasks_associate_current(task_id)` or
   `<mcp>tasks_update(..., status="IN_PROGRESS", bot_id=<self>, associate_current_turn=true)`.
   Mentioned/quoted task text alone does not authorize linking.
4. Maintain steps and record review (Tier 0: self-check), attributable
   commit (pushed only where the work [ends there](../../agent-system/SKILL.md)), and test/live-check receipts in `response`; set `outcome` to the
   plain-language change. Verify objective UI acceptance yourself on dev
   (Playwright, phone and desktop width), record it and attach the screenshots
   (`add_image_urls=[<asset_id>, ...]` from each screenshot result). Then set `REVIEW`:
   BawtHub tells the card's coordinator, who checks the receipts and closes it
   `COMPLETED`, look/feel included, their own reviewed work too; don't message them as well.
   The operator reopens it if needed.
   Only when a step needs the operator (their hands on a device, their login, a product
   call their words leave open; not a device bots reach over SSH or adb), submit `NEEDS_USER`
   with `check_links` ("Where to look", required for bots): the pages to open,
   each `{label, path, steps}` with an app-relative path ("/tools/approvals",
   no host) and 1-4 plain steps saying what to check. Open every link yourself
   first and confirm the named controls are on the page.
   Incomplete work stays open. Agents cannot leave `BUG` (human-only transition).
   Moving an unowned card to PLANNING, IN_PROGRESS, WAITING, REVIEW or
   NEEDS_USER makes you its owner unless agent_bot_id is explicit.

For new work use `<mcp>tasks_create(title, description, bot_id=<self>,
status="IN_PROGRESS", associate_current_turn=true)` when starting now; you own
it. A QUEUED follow-up stays unassigned, linked or not. The server generates shortId and correlation identifiers. Callers
without trusted request-local context fail closed for association. A mutation
may succeed while its returned `currentTurnAssociation` fails: inspect both;
do not create the task again to repair a link.

## Fields and states

- Task status: QUEUED, PLANNING, REFINED, IN_PROGRESS, REVIEW, NEEDS_USER, BLOCKED,
  WAITING, COMPLETED, FAILED, BUG, CANCELLED, DELETED. An agent may flag BUG but cannot
  clear it (human-only transition). BLOCKED is an open status, not a terminal
  outcome; the blocked-reason field clears when the task leaves BLOCKED.
- WAITING needs `waiting_on` (RESTART, RELEASE, DECISION, EXTERNAL) and
  `waiting_reason` (400 without; either is rejected outside WAITING). BawtHub
  stamps `waitingSince` on entry and clears all three on exit. The kanban
  shows WAITING cards in Doing with a "Waiting · kind · age" chip; the status
  view gives them their own lane. `<mcp>tasks_board(waiting=...)` keeps one kind.
- Follow `agent-system` for the one-executable-task-per-bot rule and task
  lifecycle. BLOCKED includes internal and external dependencies when no useful
  next step can proceed. Set `blocked_reason` to the concrete dependency, its
  responsible owner and release condition; identify decisions reserved to the operator rather
  than presenting bot-owned blockers as the operator's action items. An empty reason or a
  reason without BLOCKED is rejected (400). Surplus deliberately paused or
  unstarted work belongs in QUEUED, not IN_PROGRESS or an invented blocker.
- REVIEW means the card's coordinator checks it first. Each entry sends them one System
  notice with the title, response, outcome and reviews; sending it back and re-entering
  sends another. `coordinator_bot_id` names who. Leave it out unless the operator or
  the card names one: when a bot is assigned, BawtHub picks the coordinator with the fewest
  open cards, whoever assigns it, and that one stays (`""` picks again).
- NEEDS_USER is for what only the operator can do (see step 4), never sign-off, and a bot, cron or system caller entering
  it must send `check_links` (400 without; people moving a card are exempt).
  Links show at the top of the task popup and as a pill on NEEDS_USER cards;
  `check_links` replaces the list. A link to a Playground item is also a row on Home's
  Look at list: keep its label to a few words naming the subject, and end its steps with
  the one short question you want answered (the row shows the last question, or with none
  the longest step). Paths are app-relative and open on whatever
  origin the reader is on, so for dev-only changes add a step saying to open it
  on the dev site. Do not park
  non-visual work, or UI a bot can verify, in NEEDS_USER.
- Priority: URGENT, HIGH, MEDIUM, LOW, NONE.
- `<mcp>tasks_update` patches provided non-null fields; do not assume null clears a
  field. `model_id` is the actual execution model; `agent_bot_id` assigns owner.
  To keep the preloaded schema small, rarely used fields are not listed in
  its schema but are still accepted: `title`, `description`, `priority`,
  `project_id`, `focus`/`focus_position`/`focus_anchor`, `archived`,
  `planned`, `model_id`, `hold`, `remove_image_urls`, `attach_turn_images`
  (and on `<mcp>tasks_create`: `check_links`, `hold`, `attach_turn_images`).
  `<mcp>tasks_create` has no `release` or `response`; set them with `<mcp>tasks_update`.
- `release` on `<mcp>tasks_update` tags a card to a planned release (`"next"` or its
  name). Naming a different planned release moves the card there with its
  components; `"none"` takes it off. Shipped releases keep their cards as history.
- Three text fields, three audiences — keep them separate:
  - `description`: the request plus technical spec (engineer-facing, may be long).
  - `response`: the technical receipt — what was done, verified, risky.
    Writing it replaces the whole field, and activity keeps no copy. To add a
    close-out or addendum to someone else's receipt, read the current
    `response` first and write it back with your text appended.
  - `outcome` is the user's "What changed": 1–3 plain sentences, at most 400 characters; no task IDs, receipts, tests or file names. Technical notes go in `response`; NEEDS_USER instructions go in `check_links.steps`, never `outcome`.
    Draft the intended outcome when planning; overwrite it with what actually
    shipped when moving to REVIEW. Example: "Tasks now show a plain-English
    'What changed' summary above the technical notes, and search finds it."
- Lists and update receipts are compact. Use `<mcp>tasks_get` for full description,
  outcome, response, checklist and dependencies. Semantic search reports fallback `mode`.

## Images

Attach every relevant image from the conversation (screenshots, mockups, error
captures). Images reach every bot that works the task; don't make them
re-capture with Playwright.

- `<mcp>tasks_create(image_urls=[...])`, `<mcp>tasks_update(add_image_urls=[...],
  remove_image_urls=[...])`. Name an image by chat upload id (`ma_…`) or any
  upload URL (`/api/chat/uploads/<id>`, `/v1/uploads/<id>`, a task-UI upload);
  chat uploads are stored as `/api/chat/uploads/<id>`. Unknown or non-image
  ids are refused and nothing is written. Adding or removing twice is a no-op.
- Roles group the card's images: `image_role="requirement"` (spec, reference,
  bug capture; the default on create), `"result"` (current acceptance
  evidence) or `"history"`; unlabelled images show as Unsorted.
  `image_captions={ref: "Task card, phone 390 px, dev"}` says what and state;
  never call a house preview dev acceptance. Naming an attached image relabels
  it. A new acceptance round passes `replace_current_results=true` with its
  shots: the previous results move to History, nothing is removed. Without it
  a new result joins the current set. Never delete images to tidy a card.
- `associate_current_turn=true` also attaches the images on the message that
  triggered this turn. `turnImagesAttached` lists what it added; drop an
  irrelevant one with `remove_image_urls`. Pass `attach_turn_images=false` when
  the turn's images don't belong on the task. Re-linking the same turn adds
  nothing; `turnImagesError` reports a lookup failure without blocking the write.
- An update sends only what to add and remove; BawtHub applies it to the list
  under the task's row lock, so an image someone else attaches meanwhile is
  kept. A BawtHub release without this answers "BawtHub doesn't support image
  edits on update yet; the images were not changed" (the other fields still
  apply). Attach the images later, after a BawtHub release; don't fall back
  to replacing the whole list.
- Upload URLs must be on BawtHub's domain or an internal service name (`app`);
  an upload-looking path on any other host is refused.

### Acceptance screenshots

- On a device or install bots can reach, verify with its logs, its API or DB and in-container tests.
- Dev requires sign-in: first call `<mcp>browser_check_session` and open its link
  ([how](ops-media.md)).
- Take them with `browser_take_screenshot` and no `filename`, or no `asset_id` comes back.
  Attach each `asset_id` with `add_image_urls`, `image_role="result"` and a caption: what,
  width, preview/dev. A new round adds `replace_current_results=true`.
- For a local image file you produced (adb screencap, rendered frame; not a chat attachment),
  get its `asset_id` with the call below. Both headers are required; a missing one returns 401.

```sh
curl -sF file=@<path> -H "X-LLM-Bawt-Task-Turn-Context: $LLM_BAWT_TASK_TURN_CONTEXT" \
  -H "X-Entity-Id: <you>" "$LLM_BAWT_API_URL/v1/uploads?source=agent_attachment"
```

## Design spec

An approved mockup, or one whose hour is up, goes on the build card with
`<mcp>tasks_update(add_spec_artifacts=[{id, revision, caption}])`; `revision` is the one
approved or last sent. Attaching a revision records it as approved by you; add
`approved_by: "user"` only when they said yes to it themselves, in chat or on a call.
`<mcp>playground_read` shows who approved which revision: check there before asking for a yes.
The builder pulls that exact file with `bh-playground pull`.

## Links for the operator

Any link for them (`check_links`, Look-at, `<mcp>ui_navigate`) opens the exact thing. Phones get a link.

- A card: its popup, `<mcp>ui_navigate(task="TASK-N")` with no path. It opens over whatever page
  they are on; not `/tasks/tasks/TASK-N`.
- A Playground item: `/media/playground?open=pg_…`, e.g. a mockup sent with `<mcp>playground_send`.
  Pass `task_id` there when it belongs to a card, so their replies name it.
- A message: `/chat/<bot>?message=<message_id>`, never a bare `/chat/<bot>`.
- Any other page: `<mcp>ui_navigate(path=...)`.

## Chain check

When a bot's turn ends and one of its `IN_PROGRESS`/`WAITING` cards has no next event, the owner
gets a chain notice. If its next idle turn end leaves the card chainless, one coordinator is told.
A next event is a running turn, queued delivery, card-tagged wake-up, ops job, pending approval,
or a `WAITING` status naming its event or who acts. A succeeded release or restart operation wakes
the owner of every card `WAITING` on that kind of event; check it is yours before resuming.

## Board focus and archive

Any bot or user may change these; BawtHub records who did.

- Focus is the operator's ranked list. `<mcp>tasks_list(focused=true)` returns it in rank
  order (`focusRank` 1 first); `focused=false` returns the unfocused backlog.
- `<mcp>tasks_update(focus="on"|"off", focus_position, focus_anchor)`. `on` alone
  appends an unfocused task at the bottom and leaves a focused task in place.
  `focus_position` is `top|bottom|before|after` and implies `on`; `before`/
  `after` need `focus_anchor` (TASK-N), which must itself be focused.
  Finished tasks can't be focused (409), and finishing clears focus. A 409
  returns `focused`, the current order: re-anchor from it, don't blind-retry.
- Archive takes a finished task off the board: `<mcp>tasks_update(archived=true)`
  only when the task is or becomes COMPLETED, FAILED or CANCELLED (DELETED is
  not archivable). It combines with status in one call
  (`status="COMPLETED", archived=true`). A non-finished status returns 400;
  409 means the status changed meanwhile, so re-read first. `archived=false`
  restores; reopening or deleting a task unarchives it.
- `<mcp>tasks_list` includes archived tasks unless `archived=false`;
  `archived=true` lists only archived ones. Filters combine with each other.
  Rows are lean by default (shortId, title, status, priority, owner,
  updatedAt, project name, plus BLOCKED/REVIEW/focus/archive fields);
  `detail=true` returns the fuller rows. `limit` defaults to 10 (max 25);
  `more: true` means `total` exceeds the rows returned, so narrow the filter.
- `<mcp>tasks_search_semantic` returns 10 rows by default (max 25), each with
  `descriptionChars` instead of the description; open one with
  `<mcp>tasks_get_context`.
- `<mcp>tasks_board` reads the board as `/tasks/board` draws it, in one call. Its
  args are the board URL's: `view` (`kanban`|`status`), `updated`
  (`1h|6h|24h|48h|7d|30d|all`, default `7d`), `bot`, `q`, `project`,
  `priority`, plus `limit` rows per lane (default 5, 1-50) and `rows`.
  Each lane gives `shown` and `older` (left out by `updated`) counts,
  `active`, and compact rows (no descriptions; null and empty fields left
  out, `waitingReason` cut to about 120 characters); a drawer lane names its
  column in `in`. Every column is returned, including ones the page hides by
  default. `rows` defaults to `active`, with or without `q`: only the open
  columns carry cards, while Backlog, Done and Archived keep their counts and
  say `rowsOmitted`; pass `rows="all"` for cards in every lane. Any other `updated` value is
  rejected, and a `view`/`updated` the board did not apply returns an error
  instead of a different board. A note saying the BawtHub build ignores
  `rows` means every card came back (older BawtHub).
- "What did you all do today", or any recap of finished work:
  `<mcp>tasks_board(rows="finished")`, never SQL. It returns every card finished
  in the last 24 hours (or `updated=`), archived ones included, one lane per bot
  with `shortId`, `title` and `finishedAt`, and no open lanes. `total` less
  `archived` is the board's Done count. `finishedAt` is when the card entered its
  finished status; `approximate` marks one with no recorded change, which uses its
  last update. A page holds 200; when `note` says INCOMPLETE, repeat the call
  with `cursor` set to `next`. Tell the user the themes, not the list.
- An error saying the server "does not support focus/archive" means it wasn't
  applied (older BawtHub); `updated` names the fields that were. Never report
  such a change as done.

## Checklists

- `<mcp>steps_add(task_id, steps)` appends; each needs `title`. Defaults: PLAN/PENDING.
- Types: PLAN, READ_FILE, EDIT_FILE, CREATE_FILE, DELETE_FILE, RUN_COMMAND, SEARCH,
  ASK_USER, REVIEW. States: PENDING, RUNNING, COMPLETED, FAILED, SKIPPED.
- `<mcp>steps_update(task_id, step_id, status, output)` patches one step.
  Nonempty `updates` selects batch mode, overriding scalar args. Each entry needs
  `step_id` (also accepts `stepId`) plus status/output/title/type/file_path
  (`filePath` alias). IDs outside the task are ignored; inspect returned steps.
- `<mcp>steps_set` atomically replaces the ENTIRE checklist; [] clears it. Entries
  support title/type/status/output/file_path or filePath. Do not use to update
  progress unless you intentionally want to delete/recreate step identities.
- `<mcp>steps_delete`: nonempty step_ids wins over step_id; outside-task IDs are
  ignored. Prefer SKIPPED to retain the audit trail.

## Reviews

Peer reviews are an append-only history on the task, separate from `response`
and from task status `REVIEW`. The workflow (who reviews, request contract,
severities, verdict meaning, re-review) is the `peer-review` skill.

- `<mcp>tasks_reviews_add(task_id, stage, verdict, body, bot_id)` appends one
  review. `stage` is `DESIGN` or `IMPLEMENTATION` (a plan review is `DESIGN`).
  `verdict` is `APPROVE`, `APPROVE_WITH_CHANGES`, `REQUEST_CHANGES` or
  `COMMENT`. Pass `target_revision` (local commit SHA; for r2 include its
  follow-up fix SHA; for a catalog-only review use the canonical catalog ref
  below) and a stable `idempotency_key`, conventionally
  `<bot>:task<N>:<stage>-review:r<N>`. An exact retry replays; reusing a key
  with different content returns 409, so each round needs its own key. It never
  changes status, description, response or assignee.
- IMPLEMENTATION `FIXED` needs `revision`; DESIGN `FIXED` also accepts no
  revision with a required 1–2000 character `note` explaining the design fix.
  When provided, `FIXED.revision` accepts a bare 7–64 hex Git commit SHA or
  `ops-catalog:<slug>@v<positive-version>#sha256:<64-hex-command-script-hash>`.
  Use **exactly the same tagged form** for catalog-only `target_revision` and
  `FIXED.revision`; old free-text targets remain valid. The case-sensitive slug
  grammar is `[A-Za-z0-9][A-Za-z0-9._-]{0,127}`; only hex is lowercased.
  This validates format, not existence in Git or the live ops revision store.
  Unknown `FIXED` revision kinds return 400. Blockers still require a signed
  reviewer's one r2; direct resolution is for non-Blockers only.
- `<mcp>tasks_reviews_list(task_id)` returns reviews newest first; follow
  `nextCursor` for older pages.
- Recording a review does not notify the author. Call back with
  `<mcp>bots_send_message`.

## Initiative state

`<mcp>initiative_state(task_id, action)` keeps a recurring task's checkpoint with
one expiring owner, so a fresh session or a callback resumes instead of racing.
Writes use the trusted turn identity; private or inactive bots are refused.

- `get` returns the snapshot plus the latest 50 events. 404 just means no
  run has started on that task.
- `acquire(snapshot, lease_seconds=900)` takes the lease (60–3600 s) and
  returns `leaseToken` and `state.runId`, which every later write needs. It
  returns 409 while another run's lease is live, and an expired lease can be
  taken over. Pass `expected_generation` to make sure you resume the state
  you read.
- `checkpoint(snapshot, run_id, lease_token, expected_generation, event?,
  release_lease?)` replaces the snapshot and bumps `generation`. A stale
  generation, a wrong token or an expired lease all return 409; re-read and
  reacquire rather than retrying. `release_lease=true` ends the run.
- `snapshot` needs `mandateVersion`, `objective`, `acceptanceCriteria`,
  `currentTaskRef` and `nextAction` (strings). Optional fields:
  `completedEvidence`, `blockers`, `operationIds` and `pendingCallbacks`
  (arrays), and `unresolvedUncertainty`. A missing field returns 400.
- `event` is `{kind, operationKey?, operationId?, outcome?, detail?}`.
  Before a side effect, record its intent under a stable `operationKey`;
  record the result under the same key afterwards. A successor that finds
  an intent with no result must check what actually happened before it
  retries. This is not exactly-once.

## Projects and other actions

- `<mcp>projects_list` is compact; `<mcp>projects_get` includes context and tasks.
  `<mcp>projects_get_context` reads just the name/instructions briefing.
- `<mcp>projects_create`/`<mcp>projects_update`: context_prompt is shared instruction text;
  agent_bot_id assigns the project bot. Use bot_id for attribution.
- `<mcp>tasks_add_dependency(task_id, depends_on_id)` makes the first wait for the
  second; cycles/self-links fail. `<mcp>tasks_remove_dependency` removes that edge.
- `<mcp>activity_get` reads task/project changes, bounded at 100 entries.
- `<mcp>tasks_delete` permanently removes task + steps; prefer CANCELLED.
  `<mcp>projects_delete` removes the project but leaves tasks unassigned.
