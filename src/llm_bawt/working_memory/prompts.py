"""Prompt-registry text for working memory (docs/WORKING_MEMORY.md 5.4, 8.1, 9.3, OI-R5)."""
from __future__ import annotations

from ..prompts.text import prompt_text

SECTION_KEY = "agents.working_memory.section"
SECTION_EMPTY_KEY = "agents.working_memory.section_empty"
SECTION_UNAVAILABLE_KEY = "agents.working_memory.section_unavailable"
NOTICE_KEY = "agents.working_memory.notice"
SCHEDULED_NOTE_KEY = "agents.working_memory.scheduled_note"

ITEMS_PLACEHOLDER = "{items}"


def section_text(bot_id: str, items: str) -> str:
    """The section header and framing with ``items`` in place of ``{items}``."""
    return prompt_text(SECTION_KEY, bot_id, {"items": items})


def section_empty_text(bot_id: str) -> str:
    return prompt_text(SECTION_EMPTY_KEY, bot_id)


def section_unavailable_text(bot_id: str) -> str:
    return prompt_text(SECTION_UNAVAILABLE_KEY, bot_id)


def notice_text(bot_id: str) -> str:
    return prompt_text(NOTICE_KEY, bot_id)


def scheduled_note_text(bot_id: str) -> str:
    return prompt_text(SCHEDULED_NOTE_KEY, bot_id)


__all__ = [
    "NOTICE_KEY", "SCHEDULED_NOTE_KEY", "SECTION_EMPTY_KEY", "SECTION_KEY",
    "SECTION_UNAVAILABLE_KEY", "notice_text", "scheduled_note_text",
    "section_empty_text", "section_text", "section_unavailable_text",
]
