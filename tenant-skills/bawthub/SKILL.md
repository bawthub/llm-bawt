---
name: bawthub
description: Work in BawtHub, the chat, voice and task dashboard. Routes to frontend, Hono, Prisma, voice, authentication and deployment references.
---

# BawtHub

User-facing chat, voice and task dashboard. Vite/React + Hono + Prisma; Python voice backend.

This system is for geeks and idiots, please code accordingly.

Installed tenants: updating BawtHub updates the bundled skills (installer `update`, see deploy/README.md); never send an installed owner to upstream authoring.

## Development

This section is for changing BawtHub itself, when the user asks for that. An app, site or tool they want for themselves is never built in this checkout: make it a [Playground page](../bawthub-mcp/references/ops-media.md#playground), which can save what they enter, or a [project of its own](../bawthub-setup/SKILL.md), and say which in any brief you hand on.

Use the BawtHub checkout configured for your environment. Canonical branch `main`.

Workflow: [git-commits](../git-commits/SKILL.md), [agent-system](../agent-system/SKILL.md), [bawthub-ops](../bawthub-ops/SKILL.md).

Test placement: [testing](../llm-bawt/reference/testing.md#where-tests-run). Visual changes: screenshots in a stressing state (long label, badge, open menu); [UX review](../peer-review/SKILL.md) only for a new screen, a redesign or a new kind of control. Integrated `main` reaches the dev surface as the installation configures it (HMR or a loaded build); confirm dev is on your commit before acceptance. Production is a separate ops release with live verification. Prisma uses the BawtHub PostgreSQL database; use pgq for live queries. Inspect actual client errors instead of asking users to clear browser state.

Data refreshes from events, never timers: no polling `refetchInterval` or data `setInterval`. Refresh from the feature's server event on the existing app stream (add one there if missing, never a second app-wide SSE) plus `app:resync` (`onAppResync`/`useLiveRefresh` in `frontend/src/app/chat/stream/`). The stream controller alone detects wake, network return and reconnect; features add no raw `visibilitychange`/`focus`/`pageshow`/`online` listeners. `noPolling.test.ts` enforces this; its allowlist is only for UI clocks, animation, transport and recorded exceptions, each with a reason.

Streaming first (the operator's mandatory rule): after the initial page load the client gets state from the app stream only. REST reads happen only on page load, `app:resync` (a real reconnect or wake, never a stream's first open), or an explicit user action (opening a view or thread, scrolling back, a refresh button). A server event carries the changed data itself (the row, delta or verdict) and the client writes it into its cache; an event that only says "X changed" so every window refetches is a violation, as is any history, tool-call, usage or model refetch at send or turn end. Turn state comes from `turn_complete`, never from re-reading history.

Repos prompt bodies come from the backend's canonical product-default catalog and shared tenant seeder, not frontend seed copies. Prompt saves remain tenant overrides; follow [product defaults](../llm-bawt/reference/product-defaults.md) for approved export, reset and provenance.

To mock up a BawtHub UI change in chat, use a ```html-card title="…" styles="app"``` fence and copy the component's real markup from source, never your own CSS look-alike ([ui-ux-guidelines](../ui-ux-guidelines/SKILL.md)); only classes the app already uses are styled. A full-page mockup sent with `<mcp>playground_send` gets the same app CSS from `<meta name="bawthub-styles" content="app">` in its HTML ([ops-media](../bawthub-mcp/references/ops-media.md#playground)).

## Technical references

| Task | Read |
|---|---|
| A requested tool needs an account, credential, or other setup | [BawtHub MCP: When a tool needs setup](../bawthub-mcp/SKILL.md#when-a-tool-needs-setup) |
| Dev vs prod surfaces, host Make commands, Traefik/edge map, directory layout, voice pipeline, chat proxy routes, environment/tooling, MCP memory `bot_id` | [references/architecture.md](references/architecture.md) |
| Shipping to prod | [Service operations](../bawthub-ops/SKILL.md); use the installation’s private release runbook for local activation |
| New hostname or frontend-owned `/api/*` prefix | [Architecture and routing](references/architecture.md) |
| Chat module | [references/chatui-architecture.md](references/chatui-architecture.md) |
| Notifications/toasts, shared dispatcher and Events history | [references/design-system.md — Shared notifications](references/design-system.md#shared-notifications--one-system) |
| UI design treatments, menu layers (section bar, page header row), workspace surfaces, `TaskTag` | [references/design-system.md](references/design-system.md) |
| Relay pills / bot-bar delivery feedback | [references/inter-bot-relay.md](references/inter-bot-relay.md) |
| Task data models, dispatch, `/api/tasks/*` routes | [references/task-system.md](references/task-system.md) |
| Task ↔ conversation association | references/task-conversation.md (not included in this install) |
| Auth headers, user switcher, Playwright's default identity, Personas UI (backend is llm-bawt) | [references/auth-and-personas.md](references/auth-and-personas.md) |
| Prisma schema change: tenants apply only committed migrations, so a change needs its migration and a regenerated `tenant-expected-catalog.json` (`--write-catalog`); run `check-tenant-migrations.mjs` against an empty DB before handoff | repo `deploy/README.md` (tenant migrations), `frontend/scripts/check-tenant-migrations.mjs` |
| Mobile keyboard/scroll/layout | [references/mobile-troubleshooting.md](references/mobile-troubleshooting.md) |
| Dictation, call speech or review countdown writing into the composer | [references/voice-input.md](references/voice-input.md) |
| Replies spoken twice, call audio jumping headset/speaker, who plays what | [references/call-audio.md](references/call-audio.md) |
| Any other symptom | [references/pitfalls.md](references/pitfalls.md) |
