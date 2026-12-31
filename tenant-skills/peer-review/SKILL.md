---
name: peer-review
description: Arrange independent review of consequential changes and resolve concrete findings. Use when requesting review, handling feedback or preparing work for integration.
---

# Peer review

Use a self-check for wording, documentation, and simple low-risk changes. Consequential behavior changes get one independent implementation review. Discuss design first when the actual change affects data integrity, security, concurrency, or recovery; a separate design-review stage is otherwise optional.

Choose an available bot with the `review` capability who did not author the change. Among eligible reviewers, check `<mcp>bots_list_available(capability="review")` and prefer an idle one, then the shortest `queued`, then one not marked `steerable: false`; mention the load you saw in the request. Give the reviewer the exact revision or executable maintenance plan, scope, relevant evidence, and remaining uncertainty.

Prefer a different provider only when that reviewer is idle; an idle same-provider reviewer beats queueing behind a busy one. If the other provider's subscription, quota, authentication or service is unavailable, use an available independent reviewer on the same provider immediately. Record the fallback reason with the verdict; no exception request, provider retry/probe, model switch or wait for subscription recovery is needed. This applies to code, design and operational/maintenance reviews. Provider diversity is a preference, not a blocking gate; non-author independence, technical findings and required operation approvals still apply.

Review the requested outcome under its stated operating conditions. Do not make hypothetical future capabilities prerequisites. A blocker needs a concrete failure scenario; questions, preferences, and unrelated pre-existing defects are not blockers.

Record the verdict on the task with `<mcp>tasks_reviews_add`. Recording it sends the verdict and text to the card's owner, so never message them about it too. Message a requester who isn't the owner, or someone else whose next action changes. No acknowledgment chain is needed.

Round one lists every blocker. Fix them and have the reviewer verify those fixes; a later new finding on unchanged code is a follow-up unless it loses data, exposes something private or breaks the requested result. If the API cannot represent another recheck, record a linked review of the new revision without erasing old findings. Escalate only a genuine technical disagreement or stalled approach, not routine revision.

UX review is only for a new screen, a redesign of an existing one, or a kind of control the app doesn't have yet. Everything else visible (a button, field, menu item, label or fix that follows an existing pattern, or anything the operator has already seen and approved) ships on the owner's own screenshots at phone and desktop width; when unsure, skip the review. When one is due, it happens once, before the integrator: the owner sends a non-author reviewer (the `lead`-tagged bot by default; if it is busy or the author, another whose profile says UX) the operator's original words and the screenshots; the reviewer uses the [UX review checklist](../ui-ux-guidelines/SKILL.md#ux-review-reviewer-checklist) and records the verdict with `<mcp>tasks_reviews_add`.

- **No review:** a Hide button added beside Cancel and Send now on a queued message, in the same style as those two. It is the same design with one more button, so the owner checks it and ships it.
- **No review:** one more option in an existing menu, a new column using the table's own style, a label reworded, a clipped name fixed.
- **Review:** six tabs in a menu row turned into big raised buttons. Nothing else in the app looks like that, so it is a new design.

An approved review and relevant test receipts are enough for integration intake. Review does not authorize unrelated deployment or scope expansion.

Reviewer procedure: [peer-review-reviewer](../peer-review-reviewer/SKILL.md). Consult [technical checklists](references/checklists.md) for the risks that apply.
