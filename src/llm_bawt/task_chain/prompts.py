"""Prompt-registry keys of the chain-check notices (TASK-2700).

The notice's facts (card, what is missing, history) are appended to the prompt
as JSON.
"""
from __future__ import annotations

OWNER_KEY = "tasks.chain_break_owner"

ESCALATION_KEY = "tasks.chain_break_escalation"

EVENT_KEY = "tasks.chain_event_wake"

REVIEW_KEY = "tasks.review_notice"

HANDOFF_RESULT_KEY = "tasks.handoff_result"
