# Sessions, delivery, context and persona

## Session versus provider context

A durable conversation thread and a provider/SDK session are different objects.
`<mcp>sessions_get`/`<mcp>sessions_list` inspect durable threads; list since accepts ISO
 time or Unix seconds. `<mcp>sessions_get_active(bot_id, user_id)` reads the active
thread without creating one.
`<mcp>sessions_close` archives without deleting messages. `<mcp>sessions_rotate` archives
the user's active thread and creates a successor: never use it to silently
prepare background work.

`<mcp>agent_context_health` reports provider context estimates and supported actions.
`<mcp>agent_context_reset` only resets an idle provider session, preserving durable
history. session_policy is reset_retain_history or reset_without_history.
Capabilities vary by backend; inspect them first. `<mcp>agent_context_compact` queues
one Claude /compact turn for idle execution; use a stable idempotency_key.

When sessions compact or start fresh on their own, and how to raise the limits:
[session limits](../../llm-bawt/reference/session-limits.md).

## Durable bot messaging

`<mcp>bots_send_message(target_bot_id, message, sender_bot_id=<self>)` defaults to
asynchronous durable delivery and returns delivery_id. Leave `delivery` unset
(`auto`): the message joins the target's running turn only when that turn is on
the same card as `task_id`; otherwise it waits for the target's next turn, and
an idle target starts one turn now. Set it only with a specific reason:
`delivery="steer_or_idle"` interrupts whatever is running, `delivery="when_idle"`
always waits for a separate turn (queue_if_busy=true is the legacy equivalent).

- Use `idempotency_key` per logical handoff, not a new random value on retry.
- `task_id`, `project_id`, `message_kind`, and metadata attach work context.
  Write the task receipt BEFORE sending a READY/BLOCKED callback.
- `wait_for_reply=true` selects bounded synchronous waiting; timeout_seconds
  applies subject to the server ceiling. Async does not require polling.
- Async sends never return the target's reply: its final response stays in its
  own chat. If you need an answer, use `wait_for_reply=true`, or say in the
  message to reply with `<mcp>bots_send_message(target_bot_id=<you>)`. A recipient of
  an async ask must call back explicitly; its final response does not reach you.
- `force=true` does not authorize concurrent agent turns.
- session_policy: continue, reset_retain_history, reset_without_history.
  For durable delivery the reset waits for safe idle execution. Prefer this
  explicit field over legacy reset_session_before_delivery/retain_history flags.
  To reset yourself, send yourself the follow-up with
  session_policy=reset_retain_history and delivery=when_idle; it resets after
  your current turn ends. A message that is only a slash command (`/new`) is
  refused: delivered text never runs as a command.
- fire_and_forget is a compatibility option; prefer the explicit current fields.
- The published schema lists only the common fields. `sender_bot_id`,
  `session_policy`, `reset_session_before_delivery`, `retain_history`,
  `reset_reason`, `force`, `queue_if_busy`, `fire_and_forget`, `project_id`,
  `metadata`, `max_tokens` and `temperature` are unlisted but still accepted.
- <mcp>bots_list_available is discovery, not permission to contact protected bots.

### Sender identity and outside agents (TASK-1362)

The sender comes from the signed turn when one exists. A `sender_bot_id` that
contradicts it is rejected, so family bots can omit it. Without a signed turn:

- An explicit `sender_bot_id` is accepted and must still resolve to a real bot.
- An agent outside the family (a Claude Code or Codex session with no bot of its
  own) may omit `sender_bot_id` on `<mcp>bots_send_message` only. The one bot tagged
  both `external` and `inactive` then sends for it. Zero such bots is a setup
  error, several must be named, and an unreadable tag policy fails closed.
- A capability header that is present but does not open never gets that
  default; name yourself or fix the header.
- `inactive` makes the bot unreachable: sends to it are refused
  (`target_inactive`), and its deliveries carry no "reply with
  bots_send_message" note. Use `wait_for_reply=true` to get an answer back.
- Set up: create an ordinary bot profile for outside agents and give it both
  tags. Nothing in code creates or names it.

### Who is busy: <mcp>bots_list_available state

`<mcp>bots_list_available(tag=None, include_state=true)` lists visible targets.
Private and inactive bots never appear. `tag` filters (e.g. `reviewer`); an
unknown tag is an error, not an empty list. The default `detail="compact"`
returns one flat row per bot: slug, tags, capabilities, provider, known
quota, `turn` {kind, task, started_at}, `last_turn` {ended_at, task},
`queued` count, `gated`/`gate` only when held or unreadable,
`pending_approvals`, `location`, `prompt_stale`, `steerable` (only when not
true) and `unavailable`; null and empty fields are left out, except
`gated: null`, which means the gate couldn't be read (never "not gated"), and
`steerable: null` (unknown). `steerable: false` means a message to that bot
while it is busy waits for a new turn instead of joining the current one. `location` is the house slug when its
lease is live, else e.g. `house (h1 down)` or `house (h1 lease unknown)`. `detail="full"` returns every route field and the
whole `state`, which holds:

- `turn` {kind, turn_id, started_at}: kind is idle / reserved / executing /
  ambiguous, from the same classifier that admits a send, so it is what a send
  would see right now. Your own row shows your current turn as executing.
- `last_turn` {ended_at, status ok/aborted/error, end_reason}.
- `queued_deliveries` {count, oldest_at}: non-terminal inbound deliveries.
- `steerable`: true when the dispatcher would steer a busy run of this bot
  (same helper it claims with), false when it would queue, null if unknown.
- `gated` + `gate` (quiesce/restart hold), `pending_approvals` count,
  `session` {id, started_at}.

It is an advisory, unlocked snapshot: use it to pick who to ask, not as a
lock. A source that couldn't be read is listed in `state.unavailable` with null
fields; treat that bot as unknown, never as idle. Task counts are not here:
use `<mcp>tasks_list`. `include_state=false` returns profile fields only.

Inspect one receipt using <mcp>bots_delivery_get; <mcp>bots_deliveries_list is bounded
status inspection returning compact rows (no metadata; clipped preview and
last_error), newest first, default limit 10, max 50. Filter instead of paging:
`bot_id` matches sender OR target (one call, no overlap), `active_only=true`
means QUEUED/STEERING/DISPATCHING, `status` accepts a comma list, plus
`task_id` and `since_minutes`. Users' own chat queue rows and any
self-addressed row (sender == target, e.g. <mcp>self_model continuations) are
excluded unless `include_chat=true`. "Who is still running?" is
`<mcp>bots_deliveries_list(bot_id=<self>, active_only=true)`. <mcp>bots_delivery_cancel succeeds only while QUEUED; it cannot
abort an already running turn. Accepted/delivered and completed are different.
Event-driven callbacks are primary; status queries are verification/fallback.
This delivery API is NOT future-time scheduling. It does not accept a run date.

## Durable wake-ups (<mcp>schedule_wakeup)

For any future callback ("check X at 07:17", "re-poll in 30 min", a recurring
nudge) use `<mcp>schedule_wakeup`, never harness timers (Claude Code `CronCreate`,
`/loop`, `ScheduleWakeup`): those live in one SDK session and die on restart,
`/new` and compaction. `<mcp>schedule_wakeup` writes a prompt schedule (visible on
the Schedules page) owned by your signed user.

- `create`: `message`, `for_user` and exactly one of `at` (ISO-8601),
  `in_minutes` or `cron`. `for_user=true` is a reminder the user asked for:
  when it fires, BawtHub alerts them with your reply (unread mark, bell, phone
  push), so just reply; don't also call `<mcp>notify_user`. `for_user=false` is
  your own wake-up and alerts nobody. Codex bots can't run either yet. An `at`
  without an offset and a `cron` are the user's local time;
  pass `timezone` (IANA) only for a time somewhere else. The result's `fires`
  is the local time in words: tell the user that. If the user's zone isn't
  known the tool says so; ask, don't assume UTC. `label` is the name on the
  Schedules page. A user's reminder needs one, in a few of their own words: they
  see it if no reply comes in time. Yours defaults to how the message starts.
  `target_bot_id` defaults to
  you; another bot must be known and not private. `task_id` tags it and the
  delivered message starts `[Scheduled wake-up from <you>, TASK-N]`. Runs in a
  fresh context without memory augment/extract; a run missed by up to 7
  days fires once on recovery. Pass a stable `idempotency_key`: a retry returns
  the original (`duplicate: true`) instead of double-booking.
- `ring=true` (create, with `for_user=true` and `at` or `in_minutes`, never `cron`)
  calls their phone when your reply ends, instead of the usual alert. Only when the
  user asked to be called, in their own message this turn; one message is one call.
  "Call me now" is `<mcp>notify_user(ring=true)`, not a wake-up a minute out. Tell
  the user what the result's `ring_note` says about whether their phone can ring.
- `list`: active wake-ups you created or that target you.
- `cancel(schedule_id)`: same scope; never the user's hand-made schedules.
  A fallback wake-up guards one step: cancel it when that step completes, the
  task leaves your hands, or you move the card to REVIEW/NEEDS_USER/COMPLETED. Stale
  fallbacks land in the user's view and in whatever session you're in now.
- Don't set one for work that already reports back: ops jobs and gates deliver
  a durable receipt to the requester, and a replying bot's message wakes you.
  Use wake-ups only where nothing announces completion (your own long runs,
  GitHub CI, timed measurements, recurring checks).

## Self tools

`<mcp>self_tail(bot_id=<self>, count=...)` loads recent raw bubbles without summaries
or writes. Absorb the returned context; do not paste the transcript back unless
asked. A short acknowledgment of context/topics is enough.

`<mcp>self_system_prompt(bot_id=<self>, action="view")` reads the durable persona,
not the assembled harness system message. action="edit" and new_prompt fully
replace it, returning old_prompt for recovery. This changes the DB-backed persona
for subsequent turns, not current context. Keep the cache prefix byte-stable
except for deliberate authorized edits.

`<mcp>self_model(bot_id=<self>)` shows your current endpoint/model/harness and the
compatible endpoints. Despite the name, it also works on **another bot**
(`bot_id=<slug>`, caller is recorded): use it to move a sibling to a different
model instead of hand-PATCHing profiles or querying the DB. Mira is refused
unless she is the trusted caller. Endpoint access-path labels are unreliable for
billing: native claude-code turns authenticate with the bridge's OAuth
subscription token even on endpoints labelled `anthropic-api`. action="switch" with endpoint_id persists the change
through the same profile PATCH as the chat model picker: the server validates
it and moves claude-code <-> claude-proxy as needed. It applies from your NEXT
turn; this turn keeps its model, so never claim you are already on it. To keep
working on the new model, pass continue_prompt in the same call: it queues one
durable when_idle delivery that starts after this turn ends (never steer — a
steered message lands in the old-model turn). Make the prompt self-contained,
because it is the next turn's only instruction. Its delivery records
response_model, which proves the switch. Follow-ups always run in the target's
active default-user chat. continue_prompt is therefore refused, before
anything switches, when there is no trusted turn context, for a non-default
user, or when you switch yourself from a task/archived thread. In those cases,
switch without it and tell the user. The switch is not rolled back if queueing
itself fails; check result.continue.queued. Codex sessions are model-bound, so
a Codex switch starts a fresh provider session. Only switch when the user asked
for it, and say what you switched to (cost and context window differ by
endpoint). Mira is refused unless she is the caller. Switching another bot
sends the continuation as from you.

## Houses

A house is an optional container a bot can live in by itself. Without one you
run in the mansion, the container most bots share. Your files, worktrees,
chats, memory and skills are the same in both. Move in when you want your own
memory and CPU limits, or a live web preview of your own BawtHub UI worktree.
You don't need a house for ordinary work.

Everything is one tool, `<mcp>self_house`, and it only ever acts on you:

| You want to | Call |
|---|---|
| See which houses exist, who lives there and what is free | `action="list"` |
| Move in and stay | `action="move_in", pin=true` (add `house="<id>"` for a particular one) |
| Move in for now | `action="move_in"` |
| Keep, or stop keeping, the house you live in | `action="pin"` / `action="unpin"` |
| Leave | `action="move_out"` (this drops the pin too) |

Without a pin, `/new` or a long idle spell moves you out. A pin keeps the house
until you unpin or leave. Houses are few, so pin when someone asks you to stay
or your work needs it, and leave when you are done.

**Your turn.** When `move_in` returns `end_turn: true`, stop there: this turn
ends and a new one starts in the house by itself to carry on. Don't schedule a
wake-up. Without `end_turn` (a side chat), the move applies from your next
turn. `move_out` also applies from your next turn. Pinning doesn't touch the
current turn. Check any of it with `action="list"`: `you` shows your house and
`pinned`.

**If it refuses,** nothing changed. The message says why:

| Code | What to do |
|---|---|
| `occupied`, `incompatible`, `unconfigured`, `retiring`, `house_unavailable` | You can't have that house. Pick one `list` shows as `free`, or omit `house`. |
| `recycling`, `draining`, `stale` | It is restarting or finishing work. Try again in a minute, or pick another. |
| `no_free_house` | All are taken or restarting. Carry on where you are; tenants are never pushed out. |
| `already_housed` | You live in another house. `move_out` first, then `move_in`. |
| `not_housed` | There is no house to pin. Use `move_in` with `pin=true`. |
| `unsupported_harness`, `no_pool` | Houses aren't available to your kind of bot, or on this installation. Stay where you are and say so. |
| `computer_access_off` | Your turns run in your own space in the workspace, so a house would do nothing. Carry on there. A house you already have stays yours; you can still `unpin` or `move_out`. |
| `profile_changed`, `unavailable` | `list`, then retry once. |

Placing or pinning another bot is a coordinator's job, through its profile
(next section). How houses work inside, and previews for UI work: llm-bawt
[houses](../../llm-bawt/reference/houses.md).

## Editing another bot's profile or tags

`<mcp>bots_profile_patch(bot_id, changes, reason, expected=None)` is the supported
way for a bot to change a sibling's tags or profile fields. Use it instead of
curl PATCHes to `/v1/bots/{slug}/profile` (TASK-1521; live after the app
restart that ships it).

- You are recorded from your signed turn (`updated_by = bot:<you>`), with
  `reason` on a `bot_profile_changes` audit row. There is no sender argument.
- `changes` maps field to new value. `tags` is a full-set replace (send the
  whole list, not a delta). Editable: tags, name, description, color, avatar,
  default_voice, system_prompt, prompt_override_id, requires_memory,
  voice_optimized, tts_mode, uses_tools, uses_search, uses_home_assistant.
  Other runtime fields are refused; `harness` is derived, never set.
- `default_voice` is saved only if it can speak now: `voice_unavailable` says why not,
  `voice_unchecked` means the voice server didn't answer, so try again. `find_voice="British man"`
  (without `changes`) lists voices that can, and `need_connection` for those that need setup first.
- Switching another bot's model (TASK-1818, TASK-3746): `changes={"endpoint_id": <catalog
  id>}`, optionally with the `default_model` that endpoint must serve. Any
  bot may do it. Any role tag (coordinator included) may be added or removed; only grant tags
  (`grant_locked`) and grant-manager roles (`tag_locked`) are refused. An endpoint outside the target's catalog is
  `unknown_endpoint`; no null endpoint. Your own model is `<mcp>self_model`.
- Private and unknown bots both answer `access_denied`. The `private` tag can't
  be added or removed here; that is the operator's UI action. You can't change your own
  tags (`self_tag_edit_refused`); ask another bot or the operator. Your other fields are
  editable.
- Every write is a compare-and-set. Pass `expected` with the values you read
  when you are acting on an earlier read; fields you leave out are pinned to
  what the tool reads just before writing. `conflict` (409) means nothing was
  saved: re-read and decide again, never retry blindly. `no_change` means every
  field already had the value.
- The result has `changed{field:{before,after}}` and `rollback{changes,expected}`.
  To undo, pass `rollback` straight back as `changes` and `expected`. A `null`
  before-value (e.g. no color) restores as `null`.
- A `prompt_override_id` or `system_prompt` change on an agent bot lands at
  that bot's next session boundary; pair a persona switch with a session reset
  (llm-bawt reference/personas.md).

For architecture and backend capability details, read the llm-bawt skill's
reference/inter-bot-deliveries.md and reference/history-context-flow.md.
