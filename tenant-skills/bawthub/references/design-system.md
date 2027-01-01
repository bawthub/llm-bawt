# Design elements — icon systems, launcher tiles, floating glass surfaces

> Part of the bawthub skill. Read before touching home/tools launcher tiles, nav icons, any floating surface (drawer/popover/overlay/menu), or any UI that picks/shows a bot. The #1 visual regression is picking the wrong icon treatment.

### Shared notifications — one system

**All user-facing notifications use the shared notification system unless the operator
explicitly approves an exception.** Do not add component-local toast state,
portals, stacks, dismissal/expiry timers, or a second notification library.
Refactor an existing custom result popup through the shared system when touching
that notification; do not copy its separate lifecycle into another component.

Use `notify` from `@/app/notifications` (`notify.success`, `.warning`, `.error`,
`.info`; `notify.update` for an evolving result). The shared
`notifications/useNotificationStore.ts` and global `NotificationHost.tsx` own
presentation, lifetime, deduplication and Events history. Pass the existing
`action` option for task links/buttons and the appropriate tone and duration;
keep queued, confirmed and failed outcomes distinct. Do not show a second toast
for an event already surfaced by its shared handler.

A local submission confirmation needs no invented backend event or persistent
bell entry. `task_changed` refreshes task data; it is not a notification receipt.
For durable system events and established specialized surfaces (ops, approvals,
inter-bot relay pills), reuse their existing event handlers and shared history
integration rather than adding a parallel notification path. Form-field
validation and ordinary inline content are not toast notifications.

### Desktop uses the space

Responsive means each width gets its own layout, not the phone layout stretched.
At desktop widths, put related groups side by side (multi-column forms and
cards, inline sections instead of drill-in panels, pickers inside the open
popup instead of a second one), size controls to their content (short fields
and buttons are not full width) and use compact desktop controls rather than
touch tiles. Status strips, pills and banners work the same way: size them to
their text and grow them as more detail fits; never stretch one across the
column with sparse left-aligned text, and use the extra room for real detail
(what, which, who, how long). Phone keeps the single column and drill-ins. Visual acceptance for
a desktop-facing change includes a 1440 px screenshot showing no large empty
areas or oversized controls.

### Actions are quick links, settings are buried

An action the user takes (start a call, attach, schedule) gets a top-level
control, such as a chat-menu action tile, at every width. Section tabs and
drill-ins hold settings only; never make an action reachable only from one.

### Design elements — the three icon systems

BawtHub uses **three** distinct icon treatments. Picking the wrong one is the
most common visual regression; they are not interchangeable.

| Surface | Treatment | Source of truth |
|---|---|---|
| **Launcher tiles** — home grid | **Color emoji**, no frame | `lib/navigation/home.ts`, `HomeNavTileCard.tsx` |
| **Nav pills / sub-nav** — `AppMainNav`, `SecondaryNav` | lucide stroke icon + per-tone color | `AppMainNav.tsx` `TONE_ICON_COLORS` |
| **In-page controls** — buttons, rows, menus | lucide stroke icon, `white/60`–`white/90` | component-local |

**Launcher tiles are emoji, not line icons.** When "main menu" / "home tiles"
comes up, the operator means the **emoji launcher**, not the nav pills. Twelve thin
monochrome strokes at tile size read as one texture and force you to read the
label to find anything — which defeats a launcher. A color pictograph is
identifiable pre-attentively. Do NOT "upgrade" a launcher to lucide icons, and
do not wrap the emoji in a dark disc/badge (framing only shrinks it; the disc
existed to give a thin stroke something to read against).

Launcher tile recipe (copy it, don't reinvent):
- emoji at `text-5xl`→`text-7xl`, `select-none`, `filter: drop-shadow(0 4px 12px rgba(0,0,0,0.4))`
- hover: `scale(1.1–1.12)` + `-rotate-3`; per-tile hover float keyframes live in
  `home-clock.css` (`float-<label>`), gated behind
  `@media (hover: hover) and (prefers-reduced-motion: no-preference)` — an
  idle `infinite` animation over `backdrop-blur` pinned the page at 60fps, so
  **hover-only, never idle**
- card: `rounded-2xl border border-white/10 bg-slate-900/60 backdrop-blur-sm`,
  a per-tile `gradient` wash at `opacity-0 group-hover:opacity-[0.07]`, and a
  `glow`/`hoverGlow` shadow pair
- press feedback is app-wide: tapped tile scales up + spinner, siblings dim to
  `opacity-30`, then navigate on a ~240–350ms timer

**Reuse the same emoji across launchers for the same concept** (💬 Chat, 🐳
Docker, 🧑‍🎤 Avatar appear on both home and `/tools`) so the two launchers teach
each other. Within one grid, make every glyph differ in **both silhouette and
dominant color** — no two whitish documents side by side.

**Home must mirror `AppMainNav`.** Home tiles are the launcher for the same
destinations as `NAV_ITEMS`; when a route is added to the nav, add a tile too
(this drifted once — Repos and Media were nav-only and invisible on home).
Rows are `3 / 3 / 2` via a single `NavTileCard` with a `TILE_SIZES` variant —
add to an existing array rather than copying markup for a new row.

### Bot display suite — bots are never a plain list

Bots are the product, so every place a bot is chosen or shown gets the full
identity treatment (avatar, palette color, agent/chatbot grouping). A text-only
bot dropdown is a design violation, even in an admin form. All components live in
`frontend/src/app/chat/`:

| Need | Use | Notes |
|---|---|---|
| Choose a bot | `BotSelect` | Glass popover with avatar rows. `groupByKind` splits Chatbots/Agents, `placeholder`, `size="md"` + `className="w-full justify-between"` for form fields. Inside a modal, raise `zClassName` above the modal layer (e.g. `z-[1100]` over a `z-[1000]` dialog). |
| Show "this bot" (name + avatar) | `BotChip` | One indivisible unit; variants `tint`/`outline`/`solid`/`plain`. Never hand-wire `BotAvatar` next to colored text. |
| Avatar alone | `BotAvatar` | Self-hosted render → emoji → letter. Never fetches from a CDN. |
| Picker/rail tile identity | `BotPickerAvatar` | Aura, selection rim, activity pip. |
| Message author | `MessageAuthorHeader` | |
| Data | `useBots()` → `BotRecord[]`, `useBotColors()` + `getPalette()` | One cached query. Never add a private `/v1/bots` fetch with a slimmed `{slug,name}` type, because it strips avatar/color/agent_backend and forces a plain list. |

**Size: big bots in work surfaces.** Where bots are the content (assignment boards, model/tag rosters, drag targets) use `BotChip size="md"` (13px+ name, readable avatar). `xs`/`sm` are only for dense inline metadata. Data-dense settings pages (e.g. `/tools/settings/models`) are full width (`isWide` in `settings/layout.tsx`); no centered `max-w-5xl` column leaving dead space. Moving a bot = drag the chip with the overlay rules in `ui-ux-guidelines` § Drag and drop (reference: `tools/botModelDrag.tsx`).

**Bot-to-bot feedback:** `notifications/InterBotRelay.tsx` composes `BotChip`s into the delivery pill; `BotRelayPulse.tsx` adds send/receive effects to rail avatars. Both share the delivery handler and `useRelayParty()` identity/color resolution. See [inter-bot-relay.md](inter-bot-relay.md) for lifecycle rules, expiry ownership, motion, rail clipping constraints and verification.

**Banned for bots:** native `<select>`/`<option>`, `@/lib/ui` `Select` with
`bots.map(b => ({value, label}))`, bare name text lists.

**Bot-derived defaults:** anything created *for* a bot defaults to that bot's
identity. Example: Home/Tools nav tiles added from the Bots library take the bot's
avatar emoji (`botEmoji()` in `settings/navigation/editorState.ts`, which uses
`isEmoji` from `BotAvatar.tsx`; image avatars fall back to the catalog emoji).

Sweep before shipping bot UI:
`grep -rniE "<option[^>]*(bot|\.slug)" src --include=*.tsx` and
`grep -rn "bots\.map((\w*) => ({ value" src`. Both should return nothing.

### TaskTag — task identity is its own tag (TASK-1528)

A task's short ID (`TASK-N`) is its identity and gets a single, consistent
treatment everywhere a task appears. Components are in
`frontend/src/app/tasks/TaskTag.tsx`:

| Need | Use | Notes |
|---|---|---|
| Show which task this is | `TaskTag` | Mono sky pill. It looks the same in every status. Use `size="xs"` (default) everywhere it sits beside badges, and `"sm"` only for a standalone larger heading. Pass `children` to render a search-highlighted ID. |
| Show the task's state | `TaskStatusBadge` | `STATUS_META` badge + icon + **text label**. Status is never shown by colour alone. |

Rules:
- **Order:** TaskTag first, then the title, then the status badge and metadata. Never merge ID and status into one pill.
- **No repeats:** a row that shows the TaskTag and status badge must not repeat `TASK-N` or the status in its subtitle or snippet. Spotlight's `toTaskSearchResult()` subtitle is the outcome or description only, and its badge is the project only.
- **Don't shrink it away:** the tag is `shrink-0 whitespace-nowrap`. Long titles wrap or clamp instead, so the ID stays readable at 375px.
- **Not a bot tag:** bot taxonomy tags are a separate system (`BotChip` and tag pills). Don't reuse TaskTag colours for them.
- **Where it's used:** Spotlight task results, the task modal header (`TaskDetailView`, whose `pr-8` keeps the badges clear of the modal's ×), and `AllTasksMobileList`. New task surfaces should use it rather than a gray mono span.

### Menu layers: section bar and page header row (TASK-2168)

Navigation has three layers, each with one component and one overflow rule:

1. **Sections**: the app top bar (`AppMainNav`).
2. **Pages**: the section bar (`SecondaryNav` via `MainMenuSubNav`), holding
   the section's tabs and nothing else. Tabs that don't fit go behind
   "More ▾"; the current page always shows and the tabs never collapse into a
   lone picker (`SectionTabStrip`). Settings' section bar shows its groups as
   plain items that drop down on hover, click or tap; never raised buttons.
3. **Views** of one page: `ViewTabs` (`lib/ui/ViewTabs.tsx`). A narrow view
   row scrolls sideways, fades its clipped edge and keeps the active view in
   sight. Views never become a dropdown.

**Page controls are not a layer.** Search, filters, sort, counts, refresh and
New share the **page header row** with the views: `[ views ] …… [ controls ]`.
`SecondaryNavRows` puts it on the tabs' own row when the measured pane (pinned
chat included) fits every tab and control at normal size. Otherwise it is a
second row under the tabs that scrolls sideways while they stay put. Both slide
together on phones. A page with neither views nor controls has no header row.

Rules:
- **Register, don't render in the body.** Tools-family pages publish with
  `useToolsPageControls(path, …)` and are listed in `ToolsToolbar.tsx`
  `TOOLBARS`; mark the page's view choice `view: true` and it renders as
  `ViewTabs` at the start of the row. Tasks pages register `{ label, Controls }`
  in `TasksToolbar.tsx`. Don't put a filter row, search box or
  view toggle above the content, in a `PageHeader` action slot, or in a
  phone-only filter panel. Controls inside one card, row or pane stay there.
- **Under Bots, faces pick the bot.** A page there that shows one bot at a time
  leads its content with `BotRosterStrip` (`app/_components/`), the sliding bar
  of every bot's face, and has no other bot picker. Elsewhere, the header row's
  `bot` drop-down picks it.
- **State the row can reach.** The layout renders the row, so page-option state
  lives in the URL or a small store shared with the page, never in the page
  component's local state.
- **Scroll, never wrap or fold** (TASK-3777). Header-row controls keep their
  labels and natural width (`shrink-0`, 32px box, `touch-hit` for the 44px tap
  area); none shrink to icons or move into a menu to fit. If a filter can sit
  past the row's edge, lead the controls with `FilterCount`.
- **Tabs read as menus.** `globals.css` gives `[role="tablist"]` the shared
  `--tab-track`; segmented menus without tab semantics use `tab-menu-track`.
- `ViewTabs` is real ARIA tabs. Arrow keys, Home and End move focus; Enter or
  Space opens the view. Pass `panel={false}` when there is no `ViewTabPanel`
  (header-row views). Views that are separate routes keep link semantics.
- Hold a view in the URL where it matters (`useUrlView`, `lib/useUrlView.ts`),
  so Back, reload and deep links work.
- **Actions are raised, choices are flat** (TASK-4959). A header-row button that
  does something (Refresh, Restart, New, Reset, Columns, previous/next) uses
  `headerAction`; an on/off filter or pick-one switch uses `toolButton`.
- **Reuse the controls:** `headerAction`, `toolButton` and `SearchControl` from
  `tasks/board/BoardViewControls.tsx`, `Select size="sm"`, `BotSelect`, and
  `AnchoredPopover` + `floating-glass-surface` for menus.

### Chat frame — three layers, nothing else

The chat page has exactly these layers, top to bottom. Any change that adds or
moves a frame element must fit one of them:

1. **Top bar**, fixed height, nothing below it, in three zones:
   `menu | activity | search, bell, account`.
   - **Menu**: no chevrons, dropdowns, favorites star or hide-navigation
     toggle. Pinned pages are icon-only buttons with a tooltip. The menu must
     leave activity at least 480 px at 1440 and 360 px at 1024.
   - **Activity**: live calls, jobs and bot-to-bot relays, in that priority,
     relays newest first. Each item shows whole or not at all, never truncated
     or avatars-only ("[avatar] Builder → [avatar] Reviewer", "● Gate tests · 5:12",
     a dot colour for state, no repo or SHA). Phone uses short forms ("Builder →
     Reviewer", "Tests · 1:49"). Items that don't fit collapse into a "+N" chip,
     with no sideways scroll. An item stays at least 4 s. Pills have no
     dismiss button.
   - **Activity panel**: tapping "+N" or an item drops one panel from the bar,
     over the page only while it's open. It lists every live item in full, then
     the last 10 finished ones greyed with their age, with a link to Events.
     Dismissing happens here.
   - No permanent or come-and-go row under the bar: the bar, rail and page
     top never move.
2. **Transcript**: messages only. Nothing floats over it; reasoning sits
   inside its reply.
3. **Composer**: this chat's own state ("Thinking · 0:06"; it never appears
   in the activity zone), the agents and changes chips, and the call controls.

Before shipping a frame change, check it on dev with the other layers live at
once (a job running, a relay live, a turn thinking, a split pane) at 1024,
1440 and 390 px, and attach those screenshots. Each piece passing alone is
not acceptance.

### Floating glass surfaces — reuse, do not recreate

Drawers, popovers, floating inspectors, docked overlays, and transient menus use
`floating-glass-surface` from `frontend/src/app/globals.css`. It intentionally
matches the top-menu glass: cyan edge, 40–48% dark fill, 12px backdrop frost,
inset highlight, and restrained shadow. Apply geometry separately:

```tsx
<div className="floating-glass-surface rounded-xl border">
  {/* rows/content must stay transparent or lightly tinted */}
</div>
```

Rules:
- **Do not copy the gradient/filter/shadow inline.** Reuse the class; change the
  shared class when the product-wide floating treatment changes.
- Keep direct child surfaces `bg-transparent` or very lightly tinted. An opaque
  `bg-slate-900/*` child paints over the backdrop and kills visible bleed-through.
- Avoid `transform` on ancestors of backdrop-filtered UI. A transformed wrapper
  creates a stacking context that can disable or corrupt descendant backdrop blur
  in Chromium; position with `top/left/right/bottom` when possible.
- Do not nest backdrop filters. Blur once on the outer floating surface; inner
  rows use translucent fills/highlights only. Nested filters add GPU work and can
  produce white fringes while content streams underneath.
- Use solid `bg-slate-900/95` only when transparency would hurt legibility (dense
  forms, destructive confirmations, or full-screen work surfaces), not as the
  default for floating chrome.

### Workspace surfaces — the Repos page pattern (TASK-918)

Reference implementation for dense, multi-pane work surfaces (file lists, diff
documents, grouped rails): `repos/page.tsx`, `repos/workspace/GroupedFileRail.tsx`,
`diffs/DiffDocumentSection.tsx`, `diffs/ContinuousDiffViewer.tsx`. The operator iterated
on this directly; these are their calls, not taste to relitigate.

**Separation = wireframe + space, never colored rails.** Distinguish items (a file,
a group) with a thin faint-sky outline box plus a gap of page background:
`rounded-lg border border-sky-200/[0.14]` + `mt-2`/`mt-4`. Rejected: colored
left-edge rails by change type, glows, drop-shadow cards, neutral hairline dividers.

**Panes are inset rounded cards, not flush rectangles.** Each pane gets
`WORKSPACE_PANE` (`overflow-hidden rounded-xl border border-sky-200/[0.12]`
+ soft `0 6px 18px` shadow) inside a `p-1.5 gap-0.5` flex row. The resize
separator's line is transparent at rest and appears only on hover/focus — a
permanent line in the gap between two cards reads as boxy.

**Glass lives on sticky chrome only.** Sticky group headers and the diff's
floating position bar use `floating-glass-surface` so content blurs beneath
while scrolling. A floating sticky bar is inset (`sticky top-2 mx-2 mt-2 sm:mx-3
rounded-lg border`), aligned with the cards below, radius matching them. When a
sticky element gets a `top` offset, scroll-landing math must add it
(`useDiffDocumentNavigation` `stickyOffset`) or targets tuck under the bar.
Document headers (the per-file band) stay mostly solid for contrast against code:
`bg-slate-800/70` + `from-sky-300/[0.08]` sheen + inset top highlight.

**"Selected/active" = background lift, never a border.** *the effect is
applied to the background within the element* — do not add solid/bright borders
or rings to show state. Active group/file: `bg-sky-400/[0.055]` (the operator halved it
from 11%; subtle is the target). Siblings of an active scope dim to
`opacity-70 hover:opacity-100` — the dimming does most of the work. Derive
"active" from the page's single source of truth (`scope.groupId`), never a
component-local copy.

**Clickable headers signal with a hover lift, not an icon.** A header title that
opens something (task modal, `/chat/<bot>/<session>`) is marked
`data-title-action`; the header's `::before` overlay (`bg-sky-200/[0.08]`) fades
in via `has-[[data-title-action]:hover]`. Rejected: a separate "open" (⤢) icon
button. Split hit areas: chevron collapses, title acts.

**Scrub, don't hover-navigate.** Press-and-drag over the file rail scrolls the
diff to the row under the pointer (`useRailScrub`), with edge auto-scroll and one
history entry per drag; a press without movement is still a click. Plain hover
must never navigate — crossing rows en route to the diff would jump around.
Mouse only; touch keeps native scroll.

### App UI conventions — what a UX review checks against (TASK-2996)

Paths are under `frontend/src/`; `(dash)` is `app/(app)/(dashboard)`. A new control copies the nearest existing pattern below; a deliberate departure is named in the delivery.

- **Composer** (`app/chat/Composer.tsx`): row is avatar, toggles, `/` (desktop), textarea (`flex-1`), then a right-anchored action group (`ml-auto flex justify-end gap-1`). **Send is always rightmost**; then call, mic, `+`/`...` to its left. Controls that appear mid-turn (voice stop, Stop) enter at the **left** end of the group so nothing under a thumb moves (TASK-2462). Buttons `h-9 w-9` (36 px): an intentional compact exception to the 44 px rule so the bar wastes no height; keep every composer button, the history button included, at 36 px and don't bump them (TASK-2995); icons `h-5` for send, `h-4` otherwise. Textarea grows with `[field-sizing:content]` to 160 px, then scrolls; on narrow panes the action group wraps to its own right-aligned row. Phone attach lives in the `+` popover (`ComposerNewChatButton.tsx`).
- **Call bar** (`app/chat/VoiceCallBar.tsx`): `auto-fit` grid, **hang-up last** (red-600, `PhoneOff`) spanning leftover columns; round `bg-slate-700` buttons, amber/sky when active; icons scale with bar height. Pending-text card: Cancel (red), Edit, **Send now (sky) on the right**, `min-h-11`.
- **Sheets and dialogs** (`lib/ui/PopupShell.tsx`, `lib/ui/FormSheet.tsx`): bottom sheet with grab handle on phone (`rounded-t-2xl`), centred `sm:` and up; title left, **close X top-right**, `h-11 w-11` with an `h-4` X. Footer (`lib/ui/ConfirmDialog.tsx`, `(dash)/tasks/_components/TaskCreateDialog.tsx`): `flex justify-end gap-2 border-t`, **Cancel left, primary right**, both `Button` (`lib/ui/Button.tsx`) with `min-h-11`.
- **Menus** (`app/AnchoredPopover.tsx`, `floating-glass-surface rounded-xl p-1`): items `min-h-11 gap-2 px-3 rounded-lg` with a leading `h-4` icon.
- **Headers and toolbars** (`(dash)/tools/_components/PageHeader.tsx`, `app/tools/toolsPageControls`): toolbar right-aligned `gap-1.5`, actions `h-8` with `touch-hit`; when space runs out, actions **fold into a `MoreHorizontal` overflow menu**, never vanish.
- **Buttons and icons**: lucide only, sized `h-3.5` (dense rows, toolbars), `h-4` (general), `h-5` (primary send, labelled call buttons). Radius: buttons `rounded-lg`, panels `rounded-xl`, dialogs/cards `rounded-2xl`, voice controls `rounded-full`. Touch: 44 px via `min-h-11`, `.touch-target`, or `.touch-hit` around a smaller visual (`app/globals.css`). `lib/ui/Button.tsx` has the variants (primary emerald, secondary slate, danger red, warning amber, accent blue), all raised; `ghost` is only for the unpicked half of a two-way switch. For a plain `<button>`, use `border btn-raised`, or `btn-raised btn-edged` when it has no border, plus one tone if needed (`btn-lead` cyan, `btn-go`, `btn-info`, `btn-danger`, `btn-warn`, `btn-violet`). These set the fill, edge, shadow, text colour, hover and disabled look, so add no `bg-*`, `text-white/*` or `hover:bg-*` beside them. The page shows through the fill; add `btn-floating` (solid) to a button that lies over a picture or scrolling content, or its label gets lost.
- **Phone width**: `sm:` is the phone/desktop split; components inside panes use container queries (`@container`, `@md:`). Touch-only behaviour is gated on `isTouchDevice`, not width. Narrow rows wrap (`flex-wrap`, right-anchored action group) or fold into overflow; they do not drop labels or controls.

### Saving and form controls — one way everywhere (TASK-3089)

- **When a change takes effect.** A switch, segmented control or dropdown saves at once and shows a quiet inline "Saved" (or the error) beside it. A text field saves on Enter or blur.
- **Save button.** Only on multi-field forms whose fields must apply together (bot, endpoint, prompt, schedule). One label, **Save**, as `Button variant="primary"`, at the bottom right of the form; on long forms use `StickyActionBar` (`(dash)/tools/settings/_components/`) with Save on the right and Discard to its left.
- **Delete is never beside Save.** It goes at the bottom of the form in its own block, or in the row's overflow menu, and asks through `confirmAction()` (`lib/ui/confirmAction.tsx`). Bots' Delete section (`(dash)/tools/bots/_components/BotDeleteSection.tsx`) is the model.
- **Confirm only destructive or irreversible actions**, with `confirmAction({ title, description, confirmLabel })` or `lib/ui/ConfirmDialog.tsx`; the button names the action ("Delete host", "Disconnect"), never OK. Add `confirmPhrase` only for the worst cases (purge, wipe). Never the browser's `confirm()`; `lib/ui/noBrowserConfirm.test.ts` enforces it.
- **Message boxes** are `Notice` (`lib/ui/Notice.tsx`): `tone` error, warning, info or success; `size="sm"` beside a control; `action` for a button; `onDismiss` for the X. Errors and successes are announced, warnings and tips are not; pass `live` when that is wrong. Red is for something that failed, amber for something to know first. Not for chat replies, tool cards, the call UI, or anything over the avatar. `lib/ui/Notice.test.tsx` finds hand-made boxes.
- **What opens on top** uses the named layers in `globals.css` (`z-notice`, `z-popup`, `z-notice-front`, `z-call`), never a number from 100 up. Popups share `z-popup` and portal to `<body>`, so the last one opened is on top; menus use `AnchoredPopover`. `lib/ui/layers.test.tsx` enforces it.
- **Requests, dates, copying** go through `lib/apiClient.ts` (`requestJson`, `readJson`, `apiError`), `lib/dates.ts` and `lib/clipboard.ts`.
- **Which control.** On/off is `Switch` (`lib/ui/Switch.tsx`), a 36×20 track with a 44px press area, never a hand-made one. Where the whole row toggles, the row is the `role="switch"` button with `SwitchTrack` drawn inside. Show/hide eyes, the speaker button and dot pills stay as they are. Two to four choices: `SegmentedControl`. More: the shared `Select` (`lib/ui/Select.tsx`), never a native `<select>`. Bots are still chosen with `BotSelect`.
- **Add** is the primary button at the right of the list's header, opening the form; never an always-open add form.
- **No Refresh buttons.** Data is live from events (see SKILL.md); a manual refresh means a missing event, so fix that instead.

### Tool call cards (TASK-3605)

Chat tool cards (`app/chat/ClaudeToolCallCard.tsx`, bodies in `app/chat/toolResults/`) are read in a ~560 px pane as often as at full width. Approved look: Playground `pg_01MA8MRJ2ZJ1N79BMC02V3YKD9`.

- **Header**: outcome icon, tool chip, one human subject with its outcome or count, then duration and actions. Only the subject truncates; raw IDs, providers and request dumps never go in the header.
- **Outcome is honest**: a result that is only `{"error": …}` is a failure (red, opened), never a green check above an error. A job's state (Failed) is separate from the lookup succeeding.
- **Fields run horizontally**: short facts are muted-label/bright-value pairs on one wrapping row (`FieldPairs`, `ToolReadableRequest`); only long text gets its own block.
- **Rows, not records**: a list item is one line (name, owner/status, count or time), at most 6 rows before "Show N more". Reference material (catalogs, schemas, trees, full output, generated code) folds into a disclosure.
- **Excerpts, not walls**: opened messages, transcripts and outputs show an excerpt with "Show all (N characters)".
- **Nothing twice, no defaults**: a value appears once (request or response, not both); internal IDs (delivery, turn, job UUIDs) stay in Raw; off-by-default filters, paging and budgets (`offset`, `max_chars`, `output_tail_bytes`) aren't shown.
- **Widths**: a collapsed card is always one line; below the `@[32rem]/tool-card` breakpoint it drops extras to make room (a described Bash hides its command, one copy icon, the approval badge is only its lock), and `make ci-tool-card-line` fails if a header wraps at 390 or 375. In an open card pairs wrap at 390; at 560 and desktop everything stays on rows; no width scrolls sideways.

Known inconsistencies (don't copy, don't flag a change for following either side): mixed composer radii. `DispatchNoteDialog`'s confirm keeps a hand-rolled per-mode colour (plan violet), which `Button` has no variant for.

## UI hot rules (moved from SKILL.md, TASK-1640)

Building/modifying UI components → load the **`ui-ux-guidelines`** skill (UX principles, layout mechanics, evidence and the UX review checklist). Design treatments → **`references/design-system.md`** before touching launcher tiles, nav icons, or floating surfaces. Hot rules:

- **Three icon systems, not interchangeable:** launcher tiles (home) = **color emoji, no frame** (when the operator says "main menu"/"home tiles" they mean the emoji launcher — do NOT "upgrade" to lucide or add a disc); nav pills = lucide + per-tone color (`AppMainNav.tsx`); in-page controls = lucide `white/60`–`white/90`.
- **The top menu** (`AppMainNav`) is fixed `NAV_ITEMS` + the user's toggleable favorites (bookmark icon / Settings → Appearance) — never hardcode extra links there (TASK-866 wrongly pinned Approvals/Models; removed in TASK-940).
- **Views and page controls go in the page header row, not the section bar.** The section bar holds only the section's tabs (overflow into More). Views (`ViewTabs`, never a dropdown) and controls join the tabs' row when everything fits, else share one sideways-scrolling row under it. No in-page toolbar rows or phone-only filter panels. See § Menu layers.
- **Floating surfaces reuse `floating-glass-surface`** (globals.css) — never copy the gradient/filter inline; children stay transparent; no `transform` on ancestors of backdrop-filtered UI; never nest backdrop filters.
- **Close X is always top right.** Every popup, panel, sheet, drawer and dialog puts its close X last in its header (or absolutely at the top-right corner); settings, filters and actions sit to its left. One close per surface, no extra bottom or phone-only close. A back arrow (navigation) may stay left. `FormSheet` and `PromptModal` already do this; `PopupShell`/`EditorDialog` callers draw the X themselves, so put it last.
- **Home tiles must mirror `AppMainNav` `NAV_ITEMS`** — new nav route ⇒ new tile.
- **Bots are never a plain list.** Bots are the product: every place a bot is chosen or shown uses the shared bot-display suite in `src/app/chat/` — choose = `BotSelect` (avatar + palette, `groupByKind`, `zClassName` inside modals), label = `BotChip`, avatar = `BotAvatar`/`BotPickerAvatar`, data = `useBots()` (`BotRecord`) + `useBotColors()`. **Never** a native `<select>`, `@/lib/ui` `Select`, or a private `/v1/bots` query for bots. Bot-specific defaults come from the bot too (e.g. a new bot tile's emoji = the bot's avatar). Inventory: `references/design-system.md` § Bot display suite.
- **Task identity = `TaskTag`.** Any `TASK-N` shown on a task surface uses `TaskTag` from `src/app/tasks/TaskTag.tsx`, placed first with a separate `TaskStatusBadge` (text label, not colour alone). Never put a gray mono ID span there, and never repeat the ID or status in the row snippet. See `references/design-system.md` § TaskTag.
- **Bot-message feedback:** relay pills and bot-bar send/receive pulses share one delivery handler. Read **`references/inter-bot-relay.md`** before changing lifecycle mapping, expiry, animation, or rail placement; never add a second event source or duplicate bot-color lookup.
- **One save bar per page (TASK-3230).** Editable settings/editor pages never draw their own Save buttons per field or section. Each section calls `useSaveSection({ dirty, save, discard })` from `@/lib/ui` (`save` resolves `false` or throws on failure, so edits stay); the page's `SaveBarScope` shows one "Unsaved changes · Discard · Save" bar pinned to the bottom of the routed pane, saves every dirty section, and asks before leaving (unload, in-app links, `useUnsavedChanges().confirmLeave()` before switching the edited record). `ToolsPageShell` opens a scope for every tools page; a page that needs `confirmLeave` above its shell wraps itself (inner scopes join the outer bar). Exceptions keep their own buttons: instant-apply toggles, dialogs/sheets/modals (they cover the bar), create forms, and list rows that add/edit one item inline.
- **Dense work surfaces (Repos pattern):** wireframe outline + spacing for separation, inset rounded pane cards, glass only on sticky chrome, active state = subtle background lift (never a border), clickable headers lift on hover — see `references/design-system.md` § Workspace surfaces.
