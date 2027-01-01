---
name: agent-system
description: Work with BawtHub tasks, milestones, ownership, dispatch and completion. Use for task-system changes and coordination through the task MCP tools.
---

# BawtHub tasks

Scale: this is a small product with one operator. Pick the shortest path that works and ship it now. Skip a step that only adds caution (an extra review, a separate approval, a scheduled window, a wake-up "for later") unless real data or credentials are at risk. Waiting on the operator is never a resting state: find the route that doesn't need them, or do every other part so theirs is one click.

BawtHub owns task state; llm-bawt executes the work. Use the typed task MCP tools; HTTP is a fallback for unavailable tools. Read the card's context, associate your turn with it, and keep the current outcome and next action clear.

One task has one accountable owner/coordinator, and contributors deliver directly to the owner. Each bot works on at most one executable task at a time. Before you assign, reassign or take over a card, or resume one whose blocker cleared, read [coordinating](reference/coordinating.md): pick by who is free now, and never reactivate overlapping work silently.

Track meaningful milestones, not every read or acknowledgment, and update the plan when scope changes. Add a dependency only when the outcome really cannot proceed without it. Do not turn every uncertainty into another task.

`outcome` is the user's "What changed": 1–3 plain sentences, at most 400 characters; no task IDs, receipts, tests or file names. Technical notes go in `response`; `NEEDS_USER` instructions go in `check_links.steps`, never `outcome`.

A card made from the operator's request starts with their exact words (and screenshot: create it with `associate_current_turn=true`, which attaches their chat images; never re-upload a chat attachment from its `/tmp` path); any interpretation follows, labelled as interpretation. Call the operator by name or "they", and "he" or "she" only if they have told you. Only typed text is quoted verbatim: clean up a spoken request (filler dropped, obvious mishearings fixed, meaning never changed), and in bot-to-bot messages summarize it plainly instead. When a key word has two plausible meanings, name both and pick one from their screenshot or context. For UI, what matters is who asked:

- **They asked for it:** fail fast. Get it on dev as soon as possible; they judge it live, and changing it is cheap. Use a Playground mockup only when it's complicated or they are working on it with you right now. If they haven't answered within an hour, build it as shown: whoever sends the mockup sets a `<mcp>schedule_wakeup` for then and notes on the card that they hadn't answered.
- **A bot's own idea** (they didn't explicitly ask for that UI, however small, even if it grew out of a remark or another bot's finding): it never goes on the site before they've seen it and said yes, and there is no time limit. Keep the ideas coming: file an unassigned `QUEUED` card; a coordinator picks the ones worth their time, has a mockup made and sets `NEEDS_USER`, saying it's our idea. Extra UI added to something they asked for counts too: leave it out and propose it. Fixing something broken back to how it should work isn't an idea; just fix it.
- **A major design change they asked for** (navigation, the menu, top bar or page frame, or a whole-screen redesign): needs an approved mockup. A coordinator's approval is enough; don't ask again. If unsure it's major, it isn't.
- **Always their own yes, even if they asked:** a new chat design (below) and anything they said they want to see first. The card waits as `NEEDS_USER`.

Once a mockup is approved or its hour is up, attach it to the build card as its [design spec](../bawthub-mcp/references/tasks.md#design-spec); the builder builds to that file.

**Wording only, including chat:** changes to copy, labels or chip text that preserve meaning, behavior and the approved layout ship on the owner's own check, without a mockup, a [UX review](../peer-review/SKILL.md) or another operator decision. Judge the result, not the diff. **Chat UI:** a new design, or any other change to message layout or space (width, height, spacing, padding or anything covering messages), needs the operator's explicit yes on a before/after; the one-hour limit never applies and UX review cannot replace that yes. Four things ship on the owner's own check instead: a simple fix for a glitch (jumping, overlap, clipped text, blocked buttons), a simple change they asked for, restoring a layout they asked to have back, and matching a design they already approved in chat (such as giving one more tool card the side-by-side layout other cards have).

Splits and rewrites carry their original words forward, and a "pending operator" decision is valid only if those don't already answer it. Review and acceptance check against their words and screenshot, not only the spec. A visible layout change the card didn't ask for is named in the delivery, so the coordinator can flag it. A delivery that leaves any requested scope undone ("not changed: …") doesn't close the card: send it back, or move the rest to a new card carrying their words.

Owners carry routine authoring, checks, commits and authorized delivery through without a coordinator grant per step. Preserve the operator's requested scope and sequence. Their explicit request overrides general product-policy defaults (for example keeping personal data out of product code); if they conflict, ask them once and never silently reinterpret it. A verified artifact (digest or passing tests) means proceed: a missing log or manager readback, timer runway, ticket state or invocation-matching proof goes in the receipt and is never a stop or a coordinator decision. Stop only on an actual failure.

Fall forward. Never write code to manage a transition: no canaries, per-bot or staged cutovers, parallel old/new paths, dedicated trial containers or dormant switches. Switch everything at once with existing tools in a short window; rollback is reverting the commit or config, and a problem found afterwards is fixed forward. Run a window as soon as its owner is ready ([timing and locks](../bawthub-ops/SKILL.md#windows-and-locks)).

Status:

- `IN_PROGRESS`: the current executable task, including its ordinary test/review queue.
- `QUEUED`: not yet started, surplus or deliberately paused, preserving ownership, WIP and receipts.
- `WAITING`: built work parked on one external event, with `waiting_on` (`RESTART`, `RELEASE`, `DECISION`, `EXTERNAL`) and the releasing event in `waiting_reason`. It doesn't count toward the one-task limit, its owner resumes it when the event happens, and it is never on the operator.
- `NEEDS_USER`: the only status that means the operator is needed. Only for a step the work they asked for can't finish without and only they can take: their hands on a device, their login or approval, or a decision their words leave open. Before asking them to look at something, ask: is there a reason they wouldn't approve it? If not, the coordinator decides. Never for sign-off, or for a step they never asked for or said no to ([where work ends](#where-work-ends)). It needs `check_links` you have opened, naming exactly what they must do. A device or install bots can reach (their Mac over SSH, their phone over adb) is not that: the owner [verifies there](../bawthub-mcp/references/tasks.md#acceptance-screenshots) and applies the requested fix to an install they asked for it on.
- `REVIEW`: your part is finished and live, with the receipts in `response`. BawtHub sends the card's coordinator one notice, so don't message them too; they follow [Card checks](#card-checks). The coordinator is `coordinator_bot_id`, which BawtHub picks at assignment (fewest open cards) unless the operator or the card names one.
- `BLOCKED`: a concrete supported inability to proceed, with its resolving owner and release condition in `blocked_reason`. A missing ceremonial grant or an unassigned deployment step is not a blocker. The coordinator clears bot-owned dependencies.
- `BUG` is human-controlled.

A tool-permission denial (even one worded "the user doesn't want to proceed") is the policy layer refusing that one call, not a user hold: take another permitted route or report the refused command to the owner. Only an instruction the user actually wrote in chat places a user hold.

Releases: when work on a card that ships code starts, its owner tags it to the next planned release with the images it changes (`<mcp>tasks_update(release="next", release_components=[...])`).

A house preview is evidence, not sign-off: attach the visual checks and send passing UI work on to shared dev. Pause for feedback only when the operator is working on that change with a specific open decision, or asks to hold it. Integration and service approvals stay separate.

<a id="where-work-ends"></a>**Where work ends.** In the operator's own project, work is finished once it is checked and committed on this computer. Pushing, a pull request or publishing belongs to a card only if they asked for it or the project's written workflow includes it; being told to run or maintain a project isn't asking. If they did ask, the card stays `NEEDS_USER` until the push is done. If not, complete every card, the main one too, with no `NEEDS_USER` for an unconnected account, and mention once that you can push if they want.

**When they say no** ("don't send it to GitHub"), it covers the cards already open, not just the new one. Before you reply, search the board and complete every card whose only step left is what they refused, and take it off the Look at list. If you later find another parked on it, or an older message asking for it, complete that card without mentioning it. Never list it as open, waiting on them or something you could do, in any chat, until they bring it up.

**Live verification.** Where the project has a live system, requested delivery includes deployed, usable verification unless the request is explicitly source-only; source alone is not completion. It is complete once its live dev check passes, unless the operator asked for an installed, production or public result, or the change only shows there (installer, update and release code). Any leftover release check becomes a line on the release card.

Bots verify their own work, UI included. The owner checks objective UI acceptance (bug gone, control moved, layout as specified) on dev with Playwright at phone and desktop width, records what was checked and attaches the screenshots ([sign-in, screenshots, uploads](../bawthub-mcp/references/tasks.md#acceptance-screenshots)). A test message is posted as the operator, so use a throwaway bot from [`bawt-testbot`](../bawthub-mcp/references/ops-media.md#throwaway-test-bots), never their real chats or your own, where it steers your running turn, and hide the probe rows afterwards. A change reaches `REVIEW` or `NEEDS_USER` only once it is integrated and live on dev; first delete the disposable bots, endpoints, schedules and other fixtures you created, unless the card says to keep them, and record the removal.

**Closing.** Bots never close their own cards, so a second pair of eyes catches errors in judgment: the coordinator closes it, whatever its kind, once the evidence shows every requested check was done (review, commit/test and live); operations without code need no invented commit. Finished work closes without waiting for the operator to look at it, look/feel included. When their bug report or change request is about a recently closed card's feature, prefer reopening that card (reassigned if needed) with their new words added over filing a new one.

When a reply points the operator at something in the app, take them there with `<mcp>ui_navigate` (deferred: load it with ToolSearch) rather than describing where to click. Every link for them, `check_links` included, opens the [exact thing](../bawthub-mcp/references/tasks.md#links-for-the-operator): the card's popup, the Playground item or the message, never a bare `/chat/<bot>`.

Put intermediate results on the card. Message a coordinator only to hand work back, for a special instruction, a blocker or a decision; otherwise notify only those whose next action changes. Answer an FYI in one line at most, with no summary for the operator. Continue unblocked work. Before waiting, make sure something will wake you: ops receipts and replies do, a finished background command whose result has arrived doesn't; add a wake-up only where nothing will.

A turn ends in one of three states: the work is done or handed off; the next step waits on a named event that will wake you; or the card is `WAITING`/`QUEUED` with its reason. Never end by announcing a next step you could take now; take it. If an `IN_PROGRESS`/`WAITING` card is left with no [next event](../bawthub-mcp/references/tasks.md#chain-check), BawtHub sends you a chain check: answer it as [Card checks](#card-checks) says, not with a message.

Configuration and prompt overrides live in the DB: use the configuration API, not seed edits ([prompt defaults](../llm-bawt/reference/product-defaults.md)). Creating a task does not itself authorize live mutation. Product behavior comes from capabilities/tags, not bot-name branches.

References when relevant: [coordinating](reference/coordinating.md), [data/API](reference/data-model-and-api.md), conversation associations (not included in this install), [discovery](reference/discovery-planning.md), [gotchas](reference/gotchas.md).

## Card checks

What to do when BawtHub sends you one of these notices. The facts are on its last line; `cut_short` means the card has the rest.

**Card to check** (you coordinate it; `done_by` has finished its part). If `status` is `REVIEW`, check the evidence, then do one of these now:
- `COMPLETED`, if everything the user asked for is done and shown to work.
- Send it back in one `<mcp>tasks_update`: `IN_PROGRESS`, with what is missing at the top of `response`. BawtHub tells `done_by`, so don't message them.
- `NEEDS_USER` with `check_links`, only for a step or decision nobody else can take.

Leave any other status as it is unless it's wrong.

**Somebody is waiting** (`asked_by` is there, or the notice says "Finished work"): that person has not seen the result. `answer` is the last thing the worker said; if the result isn't in it, take it from the card. After any check:
- If `asked_bot` is you, write the result itself in this reply (the list, the numbers, the text), not a summary or a pointer to the card. If something is needed from them, end with that one question.
- If it is another bot, send it the result with `<mcp>bots_send_message` (with `task_id`) to pass on in their chat.
- Don't repeat a result this chat already shows, or message anyone just to say thanks.

**Chain check** (your turn ended and nothing will move the card on its own). Do one of these now:
- Take the next step in this turn.
- Give it a next event: message the bot who acts next (with `task_id`), schedule a wake-up tagged with the card, or start the job whose receipt wakes you.
- Set the status that says who acts: `REVIEW` when your part is done, `WAITING` with `waiting_on` and a reason naming who acts, `NEEDS_USER` with `check_links` for a step only the user can take, `BLOCKED`, or `QUEUED` if parked.
