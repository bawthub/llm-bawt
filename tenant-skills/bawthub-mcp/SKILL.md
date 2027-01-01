---
name: bawthub-mcp
description: Use BawtHub MCP tools for tasks, companion memory, message history, bot callbacks/deliveries, sessions, ops, media and search. Load the relevant reference for advanced arguments or workflows; also use when designing or reducing MCP tool context.
---

# BawtHub MCP

Use MCP for normal tool operations. Do not substitute direct HTTP/DB writes or
shell scripts when a supported tool exists. If the tool is unavailable, report
that failure; an approval denial is never permission for a fallback.

**User asks for a password:** if your skill list has one for this installation's password
vault, load it and run its show command by itself, with no check first. Otherwise run
`some-command | bawt-secret --show LABEL [USERNAME]`. Then say the card is up.

## No tool for it: bh api before pgq

When no MCP tool covers what the UI can do, call the API with `bh api`
(already pointed at this installation; auth handled, runs as you with your
existing permissions). Find the endpoint with `bh api endpoints <word>`,
inspect it with `bh api describe`, see `bh api --help`. pgq is for reads no endpoint covers, never for writes
an endpoint exists for. If an endpoint refuses you, report that gap.

Admin and signed-in-only routes (voices and voice settings, the user's
preferences, models, skill sources, updates and more) answer `needs_approval`
unless the operator has "Let bots change admin settings" ticked under Ops →
Approvals; it is off by default. Then call `<mcp>admin_change` with the same
method, path and body: the user approves that one change on a card in the chat
and you are woken with the result. Don't ask them to turn the setting on. You
act only for your turn's user, and each change is logged under your name.
Approvals, sign-in settings, saved credentials and that switch always stay
closed to bots: ask the operator, never work around them.

## What the database keeps, and what only session files have

BawtHub's database has the whole record of ordinary chats: messages, replies,
reasoning, and every tool call with its arguments and full output. The harness's
own session files (Claude Code's `~/.claude/projects/**/*.jsonl`) repeat that and
add only what it needs to resume: message order, compaction summaries, prompt
snapshots and before/after copies of edits. They are not a history source, and
together they run to gigabytes, so don't search across them. For what was said or
which commands ran, use `<mcp>context_recall`; for a call's output,
`<mcp>tool_calls` (list by bot and time, then `id` with `include_result`).
Private chats are left out of the database on purpose; don't go looking for them.

## Tool names: `<mcp>` is your harness prefix

Skills write BawtHub tools as `<mcp>tasks_update`. `<mcp>` stands for the
prefix your harness gives the server's tools, which your MCP Tool Context
names (`mcp__bawthub__` in Claude Code and Codex). Call the full name; the
bare name fails with "No such tool available".

## Tool availability: loaded is not deferred

Before declaring a tool unavailable:

1. Check the callable tool definitions already supplied to this turn. If its
   schema is loaded, invoke it directly using its exact exposed name.
2. Only for a deferred tool, use ToolSearch with the fully qualified advertised
   name, e.g. `select:mcp__bawthub__ops_list_operations` (not the bare operation).
3. A `No matching deferred tools found` result is NOT evidence that loaded tools
   are missing or that MCP is down. Distinguish an absent schema from a connection
   failure, an operation disabled in the catalog, and an approval denial.
4. Verify a suspected outage with an available read-only call when possible.
   Never request an SSH/HTTP fallback solely because deferred search missed.

## When a tool needs setup

If a requested capability is blocked by a missing or broken connection, say
what did not run and why. Check error fields even when the tool returns zero
results; that is not a successful empty search. Give the specific BawtHub setup
path and what the user needs, and help with authorized non-secret setup when
possible. Direct credentials to the app's secure entry form, never chat.

Only name a setup path that [bawthub-setup](../bawthub-setup/SKILL.md) lists or
you have seen.

**Their calendar:** read it with `<mcp>calendar_events`. If it answers
`not_connected` or says the link stopped working, do the rest of the request, say
the calendar wasn't included, and point an admin to **Settings › Integrations ›
Calendar**. It is read-only: you can't add or change events. With no such tool
(v0.1.234 and older), say you can't read it yet and don't offer to connect one.

Offer a useful fallback without hiding the blocker. If the user asked for a
specific source, label any fallback separately and explain what it cannot
verify. Do not bypass approvals, billing controls, or access restrictions.

## Choose a reference, not the whole manual

| Work | Read when needed |
|---|---|
| Tasks, steps, projects, activity | [references/tasks.md](references/tasks.md) |
| Memory, messages, profiles, recall | [references/memory-history.md](references/memory-history.md) |
| Sessions, inter-bot delivery, context, persona, houses (moving into one, pinning, leaving), editing another bot's profile/tags | [references/sessions-delivery.md](references/sessions-delivery.md) |
| Ops, monitors ("tell me if X goes down"), media library, image generation, search | [references/ops-media.md](references/ops-media.md) |

Tool descriptions supply the selection rule and immediate hazards. Typed schemas
supply fields/defaults. These references supply workflow and advanced options.
Load only the relevant reference, using the skill loader or reading this skill's
files in the installed skills directory. No additional MCP documentation tool is
needed. If a reference is absent on this harness, report the missing skill;
do not invent arguments or bypass MCP.

## Shared rules

- Pass your own bot slug for memory/history scope and activity attribution;
  defaults such as `default` or `unknown` are not identity discovery.
- Respect protected-bot boundaries even when list/search tools expose them.
- Check structured errors and partial outcomes. Queued, approved, or delivered
  does not mean an execution completed successfully.
- Use stable idempotency keys where supported; do not retry mutations blindly.
- Prefer bounded lists/searches; fetch full detail only for selected records.
- Durable future callbacks use `<mcp>schedule_wakeup`, never a harness timer
  (`CronCreate` dies on restart, `/new` and compaction). A recurring wake-up
  is only for a real recurring event (the daily release), never to poll for
  work: handoffs, receipts and replies already wake you.
- Preserve history. Delete/clear/replace tools are not synonyms for cancel,
  archive, append, or patch.

## Designing tools

Authoring contract and measurement command:
`llm-bawt/docs/MCP_TOOL_DESIGN.md`.

Keep the catalog concise without hiding required fields or hazards in a skill.
Do not add one tool per timing/filter variation. Do not combine reads and
mutations behind an untyped catch-all. Renames/consolidations require migration
of callers, approvals, discovery and documentation before old names are retired.
