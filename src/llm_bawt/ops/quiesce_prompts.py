"""Prompt-registry keys an agent reads about a quiesce job (TASK-1233), and the
rule sentences they share with the ``ops_quiesce_ack`` tool description."""
from __future__ import annotations

from ..prompts.text import prompt_text

RECEIPT_KEY = "ops.quiesce_receipt"

# caller_instruction.message when the terminal receipt arrives as a new turn.
END_TURN_NEW_TURN_KEY = "ops.quiesce_end_turn.new_turn"

# caller_instruction.message when nothing will deliver the receipt (a direct
# job whose caller had no session to bind a callback to).
END_TURN_NO_RECEIPT_KEY = "ops.quiesce_end_turn.no_receipt"

# TASK-2121: the user's definition of the "finished" ack, verbatim. It appears in
# the shipped ``ops.quiesce_request`` text, the ops_quiesce_ack status description and
# bawthub-ops/SKILL.md; keep the three identical.
FINISHED_DEFINITION = (
    "- \"finished\" = if this bot were never woken again, nothing would be lost, "
    "half-applied or forgotten. ALL of these hold: no edit unsaved or uncommitted "
    "that this turn meant to commit; no tool call, command, build, gate or background "
    "job this turn started and still owes a result to act on; no step of the current "
    "plan that was going to run in THIS turn; no reply, handoff or card update owed "
    "that hasn't been sent/written. Remaining task work is fine ONLY if something "
    "durable already wakes the bot for it (a delivery, ops receipt, gate callback, "
    "scheduled wake-up), and the note names it.\n"
    "- \"stopping\" = anything else. You are pausing mid-work; the note says exactly "
    "where you stopped and what's next. You will be resumed.\n"
    "- When in doubt: \"stopping\". A wasted resume turn is cheap; silently dropped "
    "work is not.\n"
    "- Never ack \"finished\" to avoid being resumed, and never stop the turn earlier "
    "than needed to make a \"finished\" ack true."
)
FINISHED_NOTE_RULE = (
    "\"finished\" requires a non-empty note naming what wakes you next for your task "
    "(e.g. \"gate receipt\", \"a reviewer's reply\", \"none: task closed\")."
)

# The control steer (B3) the app's quiesce control pump sends into each held
# running turn, at the next tool boundary.
QUIESCE_REQUEST_KEY = "ops.quiesce_request"

# TASK-1748: the replacement query when the quiesce request was escalated
# into a running tool. ``{messages}`` is where the request itself goes. It
# must end the turn: the chat interrupt frame says "continue the task".
QUIESCE_INTERRUPT_FRAME_KEY = "ops.quiesce_interrupt_frame"

# TASK-1798: the new turn sent to each bot a quiesce job held, once the job
# ended and its target is up. The resume facts (job, state, the bot's own
# ops_quiesce_ack note) follow as JSON.
RESUME_KEY = "ops.quiesce_resume"

# TASK-1798: sent to coordinator bots instead of resuming held bots when the
# job ran and failed, so its target may be down. The JSON names the job and
# the bots it held.
RESUME_BLOCKED_KEY = "ops.quiesce_resume_blocked"


def render_quiesce_interrupt_frame(bot_id: str | None) -> str:
    """The escalation frame for ``bot_id`` with the bridge's item slot in place."""
    from agent_bridge.steer_contract import STEER_ITEMS_SLOT

    return prompt_text(QUIESCE_INTERRUPT_FRAME_KEY, bot_id, {"messages": STEER_ITEMS_SLOT})


__all__ = [
    "END_TURN_NEW_TURN_KEY", "END_TURN_NO_RECEIPT_KEY", "FINISHED_DEFINITION", "FINISHED_NOTE_RULE",
    "QUIESCE_INTERRUPT_FRAME_KEY", "QUIESCE_REQUEST_KEY", "RECEIPT_KEY", "RESUME_BLOCKED_KEY", "RESUME_KEY",
    "render_quiesce_interrupt_frame",
]
