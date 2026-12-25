"""Recall synthesis instructions: a prompt-registry key resolved per call."""
from __future__ import annotations

RECALL_SYSTEM_PROMPT_KEY = "recall.synthesis.system"


def resolve_recall_system_prompt(bot_id: str) -> str:
    """The live recall instructions for ``bot_id``, never empty: they carry the
    untrusted-data guard."""
    from ..prompts.text import prompt_text

    return prompt_text(RECALL_SYSTEM_PROMPT_KEY, bot_id)
