"""Write a bot's system prompt from a description, or change one on request (TASK-3861).

The instructions are registry prompts, so they are editable from the prompts UI;
this module only owns what is sent and which replies are usable.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass

from .text import prompt_text

WRITE_KEY = "bots.write_prompt"
CHANGE_KEY = "bots.change_prompt"

#: Room for a reasoning model to think before it writes.
MIN_OUTPUT_TOKENS = 4096
MAX_OUTPUT_TOKENS = 16384


class BotPromptError(ValueError):
    """The model's reply can't be used. The message is written for the user."""


@dataclass(frozen=True)
class ModelReply:
    text: str
    tokens: int | None
    model: str


def _output_budget(text: str) -> int:
    """About twice the text's own size, so a whole prompt fits in the reply."""
    return max(MIN_OUTPUT_TOKENS, min(MAX_OUTPUT_TOKENS, MIN_OUTPUT_TOKENS // 2 + len(text) // 2))


def _unwrap(text: str) -> str:
    """Drop one code fence around the whole reply, which models add despite instructions."""
    text = text.strip()
    fenced = re.fullmatch(r"```[^\n`]*\n(.*)\n```", text, re.DOTALL)
    return fenced.group(1).strip() if fenced and "```" not in fenced.group(1) else text


def write_bot_prompt(
    text: str, *, name: str | None = None, change: str | None = None,
    complete: Callable[[str, int], ModelReply],
) -> ModelReply:
    """The system prompt for ``text``: written from a description, or ``text`` with ``change`` made.

    ``complete`` runs one utility completion on the maintenance model; its errors
    propagate unchanged.
    """
    if change is None:
        rendered = prompt_text(WRITE_KEY, variables={"description": text.strip(), "name": (name or "").strip() or "not chosen yet"})
    else:
        rendered = prompt_text(CHANGE_KEY, variables={"prompt": text, "change": change.strip()})
    budget = _output_budget(text)
    reply = complete(rendered, budget)
    if reply.tokens is not None and reply.tokens >= budget:
        # A prompt cut off mid-sentence looks finished, and a changed one would lose its end.
        raise BotPromptError("The prompt is too long for the model to write out in full.")
    written = _unwrap(reply.text)
    if not written:
        raise BotPromptError("The model sent back an empty prompt.")
    return ModelReply(text=written, tokens=reply.tokens, model=reply.model)
