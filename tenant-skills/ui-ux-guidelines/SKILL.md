---
name: ui-ux-guidelines
description: "BawtHub UX rules for building, mocking up or reviewing any screen: design every width on purpose, status first, one control per job, live content that only grows at the bottom, plain words, and the evidence a UX review needs. Also covers layout mechanics, overlays in split screen, drag and drop, motion and touch. Use for any visible UI change, mockup or UX review."
---

# BawtHub UX guidelines

The operator judges a screen by using it, not by whether it renders. Most rejected UI work looked fine at one width and in one state, and failed in the others. Build for how it is used.

Component patterns (composer, call bar, sheets, menus, toolbars, buttons, saving) live in [BawtHub's design system](../bawthub/references/design-system.md#app-ui-conventions--what-a-ux-review-checks-against-task-2996). Follow [agent-system](../agent-system/SKILL.md) for mockup approval. Wording, labels and chip text alone ship on your own check, without a mockup or UX review, including in chat. Check that the meaning, behavior and layout stay intact at every width. UI the operator didn't ask for and any change to message width, spacing or height need their own yes first (agent-system lists the chat changes that don't); a major design change they asked for needs an approved mockup. Link a mockup by its exact Playground item (`/media/playground?open=pg_…`) or message (`/chat/<bot>?message=<message_id>`), never a bare chat. Data refresh rules are in [bawthub](../bawthub/SKILL.md). This skill is the *why* and the checks.

**Mockups use the app's real components.** In a Playground page, write [mockup tags](references/mockup-tags.md) (`<bh-page>`, `<bh-message>`, `<bh-tool-card>`…), which draw them for you. For a component without a tag, or in an inline card, open its source, copy its JSX as HTML with the class strings unchanged (icons are the real lucide paths), and turn on the app's CSS: an inline ```html-card styles="app"``` fence, or `<meta name="bawthub-styles" content="app">` in a Playground page. The tag alone does nothing for markup that has its own class names. Your own CSS is only for the mockup page's scaffolding (widths side by side, a state picker), or for the one thing the mockup proposes to change, named in its note. For an avatar or a filled chat, use [real pictures of the app](references/mockup-tags.md#avatars-and-whole-screens), never your own renderer, lighting or test setup. Before saying a mockup is ready, look at it once with `<mcp>playground_read(id, picture=true)` and compare it with the real screen.

**Menus and buttons, mockups included.** Before drawing either, read [Menu layers](../bawthub/references/design-system.md#menu-layers-section-bar-and-page-header-row-task-2168).

- Copy the control already on that screen, or the nearest one in the app, before inventing one.
- An ordinary button (it does something: Save, Cancel, Refresh, Delete) always looks raised at rest, never bare text or a faint outline. Use `Button` or the [`btn-raised` classes](../bawthub/references/design-system.md#app-ui-conventions--what-a-ux-review-checks-against-task-2996). Chips, filters, tabs, pick-one switches, cards, rows, menu items, text links and the chat's icon-only controls stay flat.
- The section bar (a section's pages, under the top bar) holds plain items, never raised buttons. In the page header row, the actions (Refresh, Restart, New) are raised; its filters, tabs and search are flat.
- A group of pages in it drops down on hover, click or tap.
- Every menu is an `AnchoredPopover` with `floating-glass-surface`.

## Principles

1. **Design every width; don't just keep it unbroken.** Phone (360–430), laptop (~1024), desktop (1440) and wide (1920+) each get the layout that is best for that width, plus the pane width when chat is pinned beside the page. A wide screen uses its space (a second column, items side by side), never a stretched phone column; very wide screens cap line length. A phone shows the same controls in the same order, folded or wrapped on purpose.
2. **Status first, detail on demand.** Lead with what matters now: is anything wrong, is the bot working, did my message go. Fold healthy or routine things to one line (a name, status dots, a count); anything with a problem opens itself and says why and since when.
3. **One control per job, in one place.** No two buttons that look alike and do different things, and no two that do the same thing (two Stops, a floating pill plus a row button). Controls keep their position in every state; mid-turn controls appear without moving anything under a finger.
4. **Live content only grows at the bottom.** Streaming text, thoughts and tool steps are added below what's there; nothing pops in above what someone is reading. Scrolling up holds its place. A reload looks the same as the finished live view.
5. **Hard rule: BawtHub shows exactly what is happening.** “You guys are leaning more towards handholding and changing things away from what they really are into something believed to be more aesthetic. I built the site to be showing you exactly what's happening.” Never hide, rename or soften real names, states or values to look friendlier. Add a plain explanation if useful; never substitute it for the facts. An approved one-line system notice must open the full original text in one tap. Never invent numbers or show contradictory states.
6. **Organise by what things are, and link to where they're managed.** Group like with like, not by history. A section title links to the page that manages it, even when single items can't be deep-linked. Things of the same kind share one layout and width; more or less data changes only the height. Never pick a layout per item to fill space.
7. **Every element earns its space.** No new rows when an existing row can carry it (a lightbulb in a reply's action row, not a thought bar). Rarely used tools go behind one button. Don't add chrome, labels or features nobody asked for.
8. **Make the outcome obvious.** Sent, thinking, speaking, saving, failed: each is visible, distinct and reversible, and an error says what to do next.

**Chat tool cards always stay on one line.** “Nope, that's a hard rule. Never, never never do cards turn into two lines.” Every tool header stays on one line at every width, including phones and narrow pinned panes, while running, finished or reloaded. Keep the real tool name on the chip. A task number or a friendly description of the result is detail, not a substitute for the tool name. Keep full details and costs available on expansion; only the detail body may wrap.

**Bots show their icon.** Any list, picker or label naming a bot shows its icon beside the name, through the shared components (`BotSelect`, `BotChip`, `BotAvatar`, `useBotIcon`). Text alone is fine only in sentences, tooltips, aria labels and terminal previews.

## Layout mechanics

- **Count before you lay out.** Know the narrowest container (chat bubble ~350 px, dialog ~500 px, pane in split screen) and whether the children fit. If they may not, choose the fallback up front (stack, fold into overflow, scroll) and design that state; never accidental `flex-wrap`, never `justify-between` on a row that wraps.
- **Uneven boxes go in independent columns.** A CSS grid sizes each row by its tallest box, so a long box beside short ones leaves holes. For sections of different lengths, use column stacks that grow independently; use grid only for uniform items.
- **Pages use container variants.** In the routed app tree, `@md:` follows the pane, `md:` the viewport; `splitScreenRatchet` fails new viewport-variant layout classes. `sm:` is the phone/desktop split for components; touch-only behaviour is gated on `isTouchDevice`, not width.
- No horizontal scroll on phones; `min-h-dvh`, not `100vh`; fixed bars reserve space for the content under them; avoid nested scroll areas fighting the page.
- Render each element once and reflow it; no `hidden sm:flex` + `sm:hidden` duplicates.

## Overlays and split screen

BawtHub can pin a chat beside any page (`WorkspaceSplitLayout`). The routed pane is a CSS container, which makes it the containing block for `position: fixed`, so an inline `fixed inset-0` overlay lands inside the pane, under the chat (TASK-1407).

- Anything positioned against the viewport (modal, fullscreen view, viewport drawer) portals to `document.body`. New modals use `ViewportOverlay` or `EditorDialog` from `@/lib/ui`.
- Modals: the backdrop covers both panes, the panel centres on the viewport, Escape and a backdrop click close it, focus returns to the trigger. A visible guard (in-flight action, unsaved changes, a nested widget using Escape) may defer the close; never a silently ignored key.
- Popups use `PopupShell` (or `EditorDialog` / `FormSheet`): content drives the width, header and actions stay visible while the body scrolls. Anchored popovers and menus stay attached to their trigger and close on Escape.
- Expandable rows: the whole header row is the toggle (`button`, `aria-expanded`); row actions sit outside it.
- One editor per record: full-form editing opens the shared `EditorDialog`; an inline edit replaces the value in place. Never a second editor appended to a rendered form.

## Touch and accessibility

- Targets 44 px with gaps (composer buttons are the documented 36 px exception); never hover-only.
- Every button answers the tap at once, before any work starts. The pressed look is global (`lib/pressFeedback.ts`), so add no `active:` classes. Slow work also shows as busy and ignores repeat taps: its own disabled state, or `onClick={(event) => busyClick(event, () => save())}` (`busyButtonRule.test.ts` checks).
- Action icons show a short word under the icon by default (Reply, Archive, Delete); a hover tooltip alone is not a label. Icon-only exceptions: the chat composer (compact by design at every width, including its call and audio controls; never add words there), a universal close X in tight space, and dense per-row controls.
- Icon-only buttons get an accessible label; visible focus rings; keyboard order follows the screen; status never by colour alone.
- Text contrast 4.5:1; tabular figures for timers, counts and money; ellipsis only with the full text reachable.

## Drag and drop

A lifted copy of the item follows the pointer in a `DragOverlay`; the source dims and the valid target highlights. On touch, press-and-hold starts a drag and a tap keeps its normal action; Escape cancels. Playwright drag tests intercept writes first.

## Motion and state colours

Idle slate-400, busy/live emerald-400, attention amber-400, error red-400, offline slate-500, always with a text or icon cue; keep action colours (red Stop) and bot palettes. Animate only transform and opacity, 150–300 ms, interruptible, honouring reduced motion. Live work may loop; attention and errors animate once, then settle. Pause loops when hidden or offscreen. Use `.motion-breathe`, `useMotionVisibility` and `useStateChangePulse` (`docs/ui-motion.md`).

## Evidence

Screenshots are the proof, so they must show the hard cases:

- Every width from principle 1 that the change affects, at least 390 and 1440, plus split screen at 1440 for pages.
- Every state the change touches: empty, populated with realistic long content, open menu, running, finished, after reload, error. A live sequence shows rows arriving at the bottom.
- For a new or restyled control, one picture of it next to the nearest existing one, both in the same state (two menus, both open). Compare shape, join, spacing and headings; fix any difference nobody asked for before calling it done.
- Judged against the approved mockup (the card's Design spec) and the operator's words for each width, not "nothing overlaps".
- Name any visible change the card didn't ask for in the delivery.

## UX review (reviewer checklist)

For the UX review in [peer-review](../peer-review/SKILL.md). Judge the operator's words and the screenshots, not the diff. One round; each finding names the screenshot, the element and the fix. Missing widths or states, or empty/default screens instead of realistic ones, are the first finding.

1. **The operator's goal, end to end.** Walk the task on the screenshots. A primary control hidden behind an extra click when there's room to show it is a finding.
2. **What was asked, nothing else.** The operator's exact words first; flag unrequested visible changes.
3. **Each width designed** (principle 1): wide screens use the space, phones fold on purpose.
4. **Existing pattern.** Same order, placement, size, icon and fold-up as the nearest surface in the design system; an unexplained departure is a finding.
5. **Status first and visible** (principles 2 and 8).
6. **No duplicates, stable positions** (principle 3): nothing jumps when typing, streaming, opening a menu or raising the keyboard.
7. **Grows at the bottom** (principle 4) for anything live.
8. **Faithful to the facts** (principle 5): compare names, states and values against the source. Explain unfamiliar terms alongside them, never instead of them.
9. **Nothing lost to make room.** No control, label or state clipped, overlapped or silently dropped; action icons carry a visible word unless they are a listed icon-only exception.
10. **Reachable and recoverable.** Targets in thumb reach and clear of the keyboard; every mode has a way out.
