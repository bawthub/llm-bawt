# Memory, history, profiles

For history, use `<mcp>context_recall` with messages and `tasks`, then
`<mcp>messages_find`. Long-term memory of the user is companion memory (below).

## Selection and scope

- **Active work:** `<mcp>tasks_board` shows compact lanes and counts; open only the
  relevant task with `<mcp>tasks_get_context`. See [tasks.md](tasks.md#board-focus-and-archive).
- **How to run something:** look in the relevant skill or reference first. Recall is
  for what was said, decided or reported.
- **Past decisions or conversation:** `<mcp>context_recall(request={"query": "…"})`
  uses a separate utility-model context and returns bounded cited quotes, not a
  transcript. Its default `sources` are messages and `tasks`. Use `tasks` for shared task evidence and optionally narrow with `task_ids`.
  Opt-in sources: `task_details` (reviews and step outputs) and `tool_args` (the
  commands bots ran and the files they read, wrote or edited; attempted, not
  proof it worked).
  Inspect the coverage for every requested source. `no_match` is meaningful
  only with complete successful coverage; `insufficient_evidence` and unavailable
  sources are not absence. `partly_answered` lists what is still `missing`; ask
  again for that part. A historical owner quote does not prove current WIP.
  Follow-ups repeat `sources`/`task_ids`, retain intent and refresh evidence.
- **Locate a literal, identifier or time window across permitted bots, browse
  recent history, or follow up insufficient recall:** `<mcp>messages_find` returns
  compact session cards with best/recent matches and bot/age/speaker facets.
  Narrow with `bot`, `speaker`, `since` or `until`; a `handle` alone pages.
  It is not permission to read a protected namespace.
- **Expand only what is relevant:** `<mcp>messages_context` expands one find card
  using its `handle` and `card_ref`, or a permitted bot plus message ID.
  `<mcp>messages_get_by_id` finds a UUID/unique prefix (minimum 8 characters) with
  optional before/after neighbors; a missing message returns null. Use bounded
  `<mcp>messages_get` (one thread) or `<mcp>messages_search_all` for exact text/IDs, full
  context or diagnostics — these return bulky history, not search cards.
- `<mcp>context_get_recent` reads a bot's recent messages. It does not accept
  user_id/max_age_seconds arguments.

Time formats differ intentionally: `<mcp>messages_find` since/until accept bounded
relative `Nh`/`Nd` (e.g. `24h`, `7d`), ISO date/datetime or Unix seconds;
invalid values return `unavailable` with `invalid_request` and accepted formats.
`<mcp>messages_search_all` since/until accept ISO dates, ISO datetime or Unix seconds;
naive timestamps are UTC. `messages_get.since_seconds` is a look-back window. Message search sort_by is
relevance or recent. Bound results.

`<mcp>messages_get(session_id=...)` scopes a durable thread. summaries_only selects
summary records. exclude_summarized prevents repeating raw text already covered
by summaries. Without session_id the existing summary-aware history path applies.

## History writes

The app writes conversation history itself; no tool adds or deletes messages.

Preview before bulk changes:
- <mcp>messages_preview_recent / <mcp>messages_preview_since_minutes show affected windows.
- <mcp>messages_ignore_recent / <mcp>messages_ignore_since_minutes move history to ignored
  storage; <mcp>messages_ignore_by_id targets one message.
- <mcp>messages_preview_ignored reads ignored history;
  <mcp>messages_restore_ignored restores ALL ignored messages for the bot.

## Working memory (TASK-1281)

`<mcp>working_memory_list` / `<mcp>working_memory_create` / `<mcp>working_memory_update` keep
your own short todo list for the current user. Spec:
llm-bawt `docs/WORKING_MEMORY.md`.

- **Off by default.** Each bot needs the bot-scope runtime setting
  `working_memory_enabled=true`, and only claude-code bots qualify. Otherwise
  you get `not_enabled`; protected bots get `protected_bot`.
- **Identity comes from the signed turn capability.** Outside a trusted turn
  every call, reads included, returns `unauthorized`. You write only your own
  items. `working_memory_list(bot_id=...)` reads another bot's list
  (read-only; private bots return `protected_bot`), with `in_prompt`
  (`shown`/`omitted`/`no`) saying whether that bot's prompt shows each item.
- **Prompt lines are summaries.** Your prompt shows each item as one short
  line: objective, a next_action cut at 120 chars, and `more` naming the
  fields left out with their size (`{"checkpoint": 549, "blockers": 2}`).
  `working_memory_list(item_id=...)` returns that one item with every field.
  Put long detail in `checkpoint`: it is kept but never fills the prompt.
- **create:** `idempotency_key` must be a canonical UUID. Use a fresh one per
  new item and reuse it only to retry the same create. A same-key retry returns
  the existing item (`replayed: true`); the same key with different fields is
  `idempotency_conflict`; once that item has been deleted by the owner, the
  key returns `removed`. 20 open items (planned/active/blocked) at most
  (`cap_exceeded`). `kind=initiative_link` needs `initiative_task_id`.
- **update:** pass `expected_revision` from your last read, not the next
  number. A stale revision returns `revision_conflict` with the current item
  and writes nothing; retry with that item's revision. Omitted fields stay as they are; to clear next_action,
  checkpoint or priority, list them in `clear`. `done`/`cancelled` archives.
  There's no delete tool: the operator deletes via REST `/v1/working-memory`.
- **Refusals are tool errors** with `{"error": code, ...}` JSON text. `unavailable` means storage
  failed. It is NOT an empty list: don't conclude you have no items.

## Companion memory

A chat bot's memories of its user. Once a night, after 3 AM on the user's clock,
the bot's own model reads what was said that day and adds, revises or retires
memories. It never uses another model, so bots on a subscription sign-in get no
nightly update. On by default for chat bots (`companion_memory` setting); both
tools answer `companion_memory_off` when it is off, and neither takes a bot
argument.

- `<mcp>companion_memory_search(query, since, limit)`: read-only word search over
  active memories, including those that didn't fit in the prompt. An empty query
  lists the most important. Muted, retired and forgotten ones never come back.
- `<mcp>companion_remember(what, follow_up_after)`: keep one sentence right now,
  when the user asks or it can't wait for the night.

Forgetting a memory never deletes chat history.

## Dreams

`<mcp>dreams(action, id)` covers only the calling bot's own dreams with its own user.

- `list` / `read` (`id`, default `latest`): saved night dreams, newest first.
- `dream_now`: a new one, only when the user asks, whether or not the Dreams setting
  is on. It can take a minute or more. Nothing is saved: it never appears in `list`,
  in later turns or in place of tonight's dream. A bot on a subscription sign-in gets
  the writing prompt back and writes the dream in its reply.

## Profiles and maintenance

`profile` handles structured attributes, not semantic facts. entity_type is
user or bot; entity_id is the corresponding identifier. Actions:
summary/list/get/set/delete. category/key select attributes; set requires value.
Only set/delete mutate. Use your own bot for bot profile changes.

`<mcp>system_stats` reads message counts. Tool availability does not authorize
deleting someone else's state.
