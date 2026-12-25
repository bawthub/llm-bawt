# Working memory

A bot's own short list of what it is doing and what comes next. It survives `/new`,
resets, compaction and model switches. Each bot is opted in with the bot-scoped setting
`working_memory_enabled`, off by default.

Comments in `src/llm_bawt/working_memory/` cite the section numbers below. Exact limits
and field rules live in the code: `contracts.py` (validation), `store.py` (tables, locks),
`policy.py` (who may use it), `render.py` (prompt text) and `notice.py` (change notice).

## 1. Problem

An agent bot's continuity is its harness's own transcript, so a reset drops what it was
doing. The Claude Code CLI also freezes the system prompt for a session: live state
rendered into a later prompt is ignored until a compaction or a new session. The
prompt pin (section 8.2) keeps track of which prompt is in effect.

## 2. Goals and non-goals

- Each (bot, user) has one structured list that outlives sessions.
- After a boundary the prompt shows the open items as short summaries.
- No extra prompt-cache cost on a warm turn: the section changes only at boundaries.
- A change the session didn't make produces a one-line notice, which asks the bot to
  read the list. It doesn't carry item text, and nothing checks that the bot reads it.
- Identity comes from the signed turn. The model can't choose whose list it writes.
- A bot that isn't opted in gets a byte-identical prompt.

It never changes a live pin mid-session, never scrubs turn logs or transcripts, and
doesn't replace initiative state or a harness's in-turn todo list.

## 3. Why a pinned section plus a notice

Tools alone leave a reset bot with no cue that the list exists. Rendering every turn
does nothing on Claude Code and grows the transcript elsewhere. So the section is
frozen with the prompt, and a notice covers outside edits until the next boundary.

## 4. Initiative-state boundary

Working memory is a bot's own direction across tasks. An initiative is leased run state
for one task. An `initiative_link` item points at a task and still holds the bot's own
`next_action` and `blockers`; it doesn't copy initiative fields.

## 5. Data model

Tables are in the llm-bawt database and created by its migrations.

### 5.1 working_memory_items

One row per item, always looked up by id, bot and user together. `kind` is `personal` or
`initiative_link`. A link resolves its task against BawtHub, stores the canonical task id
and caches the short id, title and status, so rendering uses the stored copy. `status` is
`planned`, `active`, `blocked`, `done` or `cancelled`; the last two set `archived_at`.
`revision` guards edits. `removed_at` is a soft delete and is final.

### 5.2 working_memory_changes

An append-only log with no item text: which item changed, how, by whom, in which session
and turn, and the namespace version. A `create` row also holds the optional idempotency
key (a UUID) and a hash of the create payload.

### 5.3 working_memory_namespaces

One row and one `version` per (bot, user). Every write locks this row, runs its checks,
and bumps the version only if it really writes. A refusal, conflict or replay changes
nothing. A later version therefore always commits after an earlier one.

### 5.4 Session state

`sessions.session_metadata.working_memory` holds:

- `mode`: `pinned` or `suppressed`; absent means pinned (10.1).
- `notice`: `{version, compaction_gen, pin_turn_id, at}` (9.3).
- `compaction_gen`: counts successful compactions; absent means 0 (9.4).
- `unverified_floor`: `{min_version, may_be_missing}` while the pin is unverified (9.2).

The pin pointer stores the rendered section's `{v, version, state}`. The prompt text is
in the prompt registry: `agents.working_memory.section`, `.section_empty`,
`.section_unavailable`, `.notice` and `.scheduled_note`. The last tells a scheduled
turn not to act on working memory.

## 6. Tool and REST contract

### 6.1 MCP tools (`mcp_server/working_memory_tools.py`)

`working_memory_list`, `working_memory_create` and `working_memory_update`.

- Bot and user come from the signed turn, for reads too. The one exception is
  `working_memory_list(bot_id=...)`, which reads another bot's list, read-only, and is
  refused for a private bot.
- An update sends the revision it read. A stale one returns the current item and writes
  nothing. `current + 1` counts as current, and an update that changes nothing succeeds
  with `changed: false` whatever revision was sent.
- A field both set and listed in `clear` keeps the set value.
- Repeating a create with the same key and the same content returns the item as it is
  now with `replayed: true`, even at the open-item cap. Different content is an
  `idempotency_conflict`. A deleted item answers `removed` and is never recreated.
- Refusals are tool errors carrying `{"error": code, ...}`. An over-length refusal gives
  the actual length and the limit. A storage failure is "unavailable", never an empty list.

### 6.2 REST owner path

Under `/v1/working-memory`:

- `GET /{bot}/{user}`: every item, archived and removed included. Hard-deleted items
  appear without content.
- `PATCH /{bot}/{user}/{item}`: edit or cancel; needs `expected_revision`.
- `DELETE /{bot}/{user}/{item}`: soft delete; `?hard=true` purges. Repeats are safe.
- `GET /health`: section 14.

There is no create. These need an API credential like any other route
([API_AUTH.md](API_AUTH.md)). A bot's credential may write only its own list and read
other lists except a private bot's.

## 7. Who may use it

`WorkingMemoryPolicy` reads the opt-in and backend from the database, never from model
input. The tools, section and notice need an opted-in bot on `claude-code` or a plain chat bot.
The owner's REST path also works for a bot that isn't opted in, for cleanup.

- **Private bots** ([BOT_TAGS.md](BOT_TAGS.md)) use it like any other bot. No other bot
  can read or write their list, and they never appear in `/health`. An unreadable tag
  counts as private.
- **The setting** is bot-scoped; a global value is refused, and so is `true` for an
  unsupported backend. An unreadable policy means not enabled.
- **Toggling** affects tools and notices at once. The section appears or disappears at
  the next boundary; enabling mid-session produces one notice.

## 8. Delivery by harness

### 8.1 The section (claude-code)

`render.py` reads the version and the open items in one snapshot. Each item is one line
of JSON data, so its text can't pass as instructions: objective, a next step cut at
`NEXT_ACTION_CAP`, and `more`, which names what was left out and its size.
`working_memory_list(item_id=...)` returns the full item. Items are ordered active,
blocked, planned, then by priority. Whatever doesn't fit `CHAR_BUDGET` is counted as
omitted.

A render's state is `ok`, `empty`, `unavailable` (storage failed; no version) or
`suppressed` (nothing rendered).

### 8.2 The prompt pin (`service/system_prompt_pin.py`)

The session points at the turn whose prompt is in effect, and every turn resends those
bytes. The pin moves only at a boundary: a cold start, the first turn after a successful
manual `/compact`, or a missing or damaged pin. A move is staged and becomes the
confirmed pin on the turn's first real model output.

Cold starts and compactions are verified. For any other move the pointer is
`snapshot_unverified`: the harness may hold the old prompt (`sections`) or, once it
auto-compacts, the new one (`candidate_sections`). Working memory reads both
cautiously (9.2). Archiving a session doesn't affect its pin.

### 8.3 Other harnesses

- **Plain chat bots** get the tools, a guidance section and their list in the note that
  marks a gap in the conversation (`render_gap_list`). They get no pinned section or
  change notice.
- **Codex** and other agent backends are refused: the prompt isn't pinned there.
- GPT bots on the claude-code bridge behave like Claude ones.

## 9. Notice

### 9.1 Eligibility

A notice can ride any newly started, non-boundary turn. It never goes on `/compact`,
`/new` or `/clear`, a scheduler turn (identified by its delivery record), a bare reset,
a suppressed session, or a message steered into a running turn. It then waits for the
next eligible turn.

### 9.2 When it fires

- `S` and `C` are the pin's `sections` and `candidate_sections` entries; `F` is the
  session's unverified floor.
- `P` is the lowest version among them, or -1 if none has one.
- `missing` is true if any snapshot the harness might hold lacks the section.
- `N` is the last notice's version, counted only for the same pin turn and when no
  compaction has happened since.

It fires when another session or the owner made a change newer than `max(P, N)`, or when
`missing` is true and `N` is unset.

`F` folds in `S` and `C` on every unverified turn, because a second unverified move
overwrites the first candidate while the harness may still hold it. It is cleared on a
kept turn with a verified pin. Every uncertainty costs an extra notice, never a lost one.

### 9.3 Recording it

The line is appended to the outbound user message. It isn't saved in chat history but is
in the turn log. The session's notice state is written in its own transaction after the
pin's and before the turn is published. A turn that dies after that loses its notice
until the next outside change or boundary. A failed check is logged and never blocks the
turn.

### 9.4 After an auto-compaction

Auto-compaction can summarise a notice away while the pinned section stays as it was. Turn
finalization therefore adds one to `compaction_gen` after every successful compaction,
opted in or not, and a notice from an earlier generation no longer counts. A counter is
used because turn timestamps don't order these events. If a turn dies before it records
its compaction, that re-notice is missed.

### 9.5 Cost

One short line on the user message, so the cached prefix is untouched. At most one per
burst of outside changes, plus one per compaction while the pin is behind.

## 10. Reset and compaction

### 10.1 Resets

`SessionResetLineage.rotate` requires a `working_memory_mode` and writes it on the new
session in the same transaction. There is no default, so every caller states its choice.
Resets pin unless asked otherwise: suppression comes only from
`include_working_memory=false` or a bot delivery with `reset_without_history`. It lasts for
that session.

### 10.2 Compaction

A successful manual `/compact` moves the pin, so the next turn carries a fresh section.
Auto-compaction doesn't move it; section 9.4 covers that.

## 11. Deletion and privacy

### 11.1 Live prompts

A delete never changes a live pin or a prompt in flight, because that would break the
session's prompt cache. The item leaves the prompt at the next boundary, and other
sessions get a notice.

### 11.2 Turn logs

Turn logs record prompts as sent and aren't scrubbed. The delete confirmation says so:
"Removed from working memory. The bot's current session may still show it until its next
/new, or the turn after its next manual /compact. Earlier prompts recorded in turn logs,
and transcripts already on disk, still contain it."

### 11.3 What a delete touches

- A soft delete sets `removed_at` and keeps the content.
- A hard delete removes the row, clears the create hash and logs a `purged` change. Change
  rows without content stay, including the idempotency key.
- Removing a linked item also stores a keyed digest of its task id, so task sync doesn't
  add it back. If a purged link's task can't be identified, new links for that bot and
  user are refused until someone checks it (`task_link_audit_pending`).

## 12. Caps

20 open items per (bot, user), and a reopened item counts. The field limits are the
constants at the top of `contracts.py`; the prompt limits are in `render.py`.

## 13. Concurrency and lock order

- Writes lock the namespace row, then the item. They lock no session or turn row.
- Renders take no locks.
- The notice mark and the compaction count each lock only the session row, in their own
  transaction.
- A rotation writes the mode on the session row it is already creating.

Nothing holds a working-memory lock while taking a session or turn lock, or the reverse.

## 14. Observability and health

`GET /v1/working-memory/health` lists every opted-in bot except private ones: whether the
policy allows it (with a warning if not), item counts, versions, failure and notice
counts since start, and how many active sessions have a pinned section behind the store.
It has no item text. A storage failure answers 503.

## 15. Turning it off for a bot

Tools and notices stop at once; the section leaves a live session at its next boundary.

## 16. Owner decisions

- A delete never alters a live pin or an in-flight prompt, and turn logs aren't scrubbed.
- N1: resets keep working memory unless asked not to.
- N2: a soft delete is final. Only a hard delete purges.
- The notice goes on the next started turn, not on steered messages.
