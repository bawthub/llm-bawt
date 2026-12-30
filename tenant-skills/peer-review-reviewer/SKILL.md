---
name: peer-review-reviewer
description: Review code or maintenance procedures against their actual scope, record evidence and a concise verdict, and verify fixes without expanding the assignment.
---

# Reviewing work

Review the exact revision or executable operation against the requested outcome, using the operator's own words when the card has them. Read each touched file in full, not only the diff, and follow what the change depends on outside it: callers, invariants, concurrency, migrations and configuration. Run targeted checks when they settle a concrete concern; reuse valid receipts. Use the [technical checklists](../peer-review/references/checklists.md) for the risks that apply, including reward hacking in agent-written tests: a regression test must fail without the fix. Keep the review proportional to the actual scope.

Before recording a finding, try to disprove it: read the caller, run the test or query. Each finding gives file:line, the input or sequence that triggers it and what goes wrong. If you can't confirm it, record a `QUESTION` saying what would settle it, not a `BLOCKER`. Report only what changes the outcome or the code; skip style, theoretical risks that need unlikely preconditions, and filler. "No findings" is a valid result.

Apply the [reviewer selection and provider fallback policy](../peer-review/SKILL.md): do not decline or hold an independent review solely because you share the author's provider when another provider is unavailable. Record the availability fallback with your verdict; do not require a user exception.

Use `BLOCKER` for a concrete failure in supported conditions: explain the state, wrong result, and evidence. Use `SHOULD_FIX`, `NIT`, `QUESTION`, or `PRE_EXISTING` for findings that do not prevent this change from working.

Check every code change for a second copy: search for existing code that already does what the new code does, and for the old version it should have replaced ([rule](../git-commits/SKILL.md)). A new duplicate, or an old path left behind with no card to remove it, is a `REQUEST_CHANGES`; name the file:line of the other copy. Duplication that was there before the change is `PRE_EXISTING`.

Record `APPROVE`, `APPROVE_WITH_CHANGES`, or `REQUEST_CHANGES` with `<mcp>tasks_reviews_add`, pinned to the reviewed revision. For implementation spanning repos, set `targetRevision` to every reviewed pin (for example, `bawthub:<sha>; llm-bawt:<sha>`); release intake does not look for SHAs in the body. State what you checked: the paths you traced and the commands you ran with their results, plus any material limit. An approval without that is not a review. List every blocker in round one; a recheck covers only those and what the fix touches ([later findings](../peer-review/SKILL.md)). Preserve review history using supported recheck or linked-review records; do not invent resolved evidence.

For an IMPLEMENTATION review of code, set `targetRevision` to the exact full Git commit SHA(s) you approved; put packet or patch digests in the review body.

When reviewing, do not edit the change you are judging. If you help implement a fix, another reviewer checks those lines. This restriction applies to the review assignment, not every other job held by a reviewer-capable bot.

Recording the review delivers it to the card's owner. Send your own message only to a requester who isn't the owner, once. See [peer-review](../peer-review/SKILL.md) for selection and escalation.
