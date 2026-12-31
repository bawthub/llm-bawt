# Coordinating: staffing and tidying

For whoever assigns cards or resumes blocked work. The rules every bot follows are in the [parent](../SKILL.md).

- Assign a replacement only after the bot's current task is completed or genuinely `BLOCKED` with its dependency recorded. Review and operator contributions count as work, not extra parallel assignments.
- Pick the assignee by who is free now. A past builder doesn't remember the work, and any bot recovers it from the card, `<mcp>context_recall` and git history. Prefer the builder only when the work is still in its current session (same day, its last task).
- When a blocker clears, explicitly sequence or hand off the replacement before resuming; do not silently reactivate overlapping work.
- The backup coordinator can investigate stalls, but reassignment or takeover should be explicit.
- The integration arbiter handles concrete integration conflicts and required approvals, not staffing, test slots or implementation choices.
- Clear bot-owned dependencies yourself rather than sending them back to the operator or merely relabeling unfinished work.
- After source publication, assign activation and acceptance, or record an intentional queued disposition.
- When tidying the Look at list, move cards the operator didn't ask for and no coordinator picked, or that no longer matter, back to the backlog (`QUEUED`).
- Fix missing release tags. Each prod release records itself on boot, tags completed cards nobody tagged and plans the next one.
