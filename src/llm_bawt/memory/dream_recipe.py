"""How one dream is made (TASK-4061, TASK-4923).

The bot's own model reads its conversation as it would before a reply, then a
prompt that says how dreams go. Nothing is picked out of the conversation for
it: what surfaces, if anything, is up to the model. The code draws only a shape
and an ending; the wording is all in the ``dreams.*`` prompts.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Iterable, Sequence
from copy import copy
from typing import Any, Protocol

from ..models.message import Message
from ..prompts.text import prompt_text
from .speaker_attribution import named_label

#: The next dream stays away from the last few.
AVOID_LAST = 5
FRIGHTENING = 0.25
TRIES = 3
#: Room for a model that thinks before it writes.
MAX_TOKENS = 4000
#: Well over the longest shape. More than this is the model planning a dream, not one.
MAX_WORDS = 350

_DREAM = re.compile("dream", re.IGNORECASE)
_SENTENCE = re.compile(r"(?<=[.!?])\s+")


class Ask(Protocol):
    """One isolated call to the bot's own model, after ``conversation``."""

    def __call__(self, prompt: str, temperature: float, conversation: Sequence[Message] = ()) -> str: ...


class DreamFailed(RuntimeError):
    """No usable dream came back. The message never quotes one."""


def waking_talk(rows: Iterable[Message]) -> list[Message]:
    """The conversation as the dreaming bot has it: without talk of dreams, or one makes the next.

    An exchange that mentions a dream goes whole, since the reply telling one
    needn't say the word. A summary loses only the sentences that do.
    """
    exchanges: list[list[Message]] = []
    for row in rows:
        if row.role == "summary":
            kept = (" ".join(s for s in _SENTENCE.split(line) if not _DREAM.search(s))
                    for line in row.content.splitlines())
            view = copy(row)
            view.role, view.content = "user", "\n".join(line for line in kept if line.strip())
            exchanges.append([view])
        elif row.role == "user" or not exchanges:
            exchanges.append([row])
        else:
            exchanges[-1].append(row)
    talk = []
    for row in (r for e in exchanges if not any(_DREAM.search(r.content or "") for r in e) for r in e):
        if label := named_label(row):
            row = copy(row)
            row.role, row.content = "user", f"[{label}] {row.content}"
        talk.append(row)
    return talk


def _usable(dream: str) -> bool:
    said = Counter(s.strip().lower() for s in re.split(r"[.!?\n]+", dream) if s.strip())
    return all(n == 1 for n in said.values()) and len(dream.split()) <= MAX_WORDS


def _reply(ask: Ask, prompt: str, temperature: float, conversation: Sequence[Message] = ()) -> str:
    for _ in range(TRIES):
        if reply := (ask(prompt, temperature, conversation) or "").strip():
            return reply
    raise DreamFailed("the bot's model returned nothing")


def dream_prompt(bot_id: str, recent: list[dict[str, Any]],
                 rng: random.Random | None = None) -> tuple[str, dict[str, Any]]:
    """The prompt that writes one dream, and what was drawn for it.

    ``recent`` is the last dreams (``dreams.recent``), newest first.
    """
    rng = rng or random.Random()

    def words(key: str, **values: str) -> str:
        return prompt_text(key, bot_id, values or None).strip()

    def pick(key: str, used: str = "") -> str:
        lines = [line.strip() for line in words(f"dreams.{key}").splitlines() if line.strip()]
        if not lines:
            raise DreamFailed(f"the dreams.{key} list is empty")
        before = {past["recipe"].get(used) for past in recent} if used else set()
        return rng.choice([line for line in lines if line not in before] or lines)

    shape = pick("shapes")
    fear = pick("fears", "fear") if rng.random() < FRIGHTENING else None
    ending = words("dreams.ending_frightening", fear=fear) if fear else pick("endings")
    lately = words("dreams.lately", dreams=" ".join(past["gist"] for past in recent)) if recent else ""
    return (words("dreams.write", shape=shape, ending=ending, lately=lately),
            {"shape": shape, "ending": ending, "fear": fear})


def write_dream(ask: Ask, *, bot_id: str, conversation: Sequence[Message], recent: list[dict[str, Any]],
                rng: random.Random | None = None) -> tuple[str, dict[str, Any]]:
    """``(dream, recipe)``, or :class:`DreamFailed`."""
    if not conversation:
        raise DreamFailed("there is no conversation to dream about")
    prompt, drawn = dream_prompt(bot_id, recent, rng)
    for tries in range(1, TRIES + 1):
        dream = _reply(ask, prompt, 1.0, conversation)
        if _usable(dream):
            break
    else:
        raise DreamFailed("every version repeated itself or ran on")
    return dream, {"source_message_ids": [m.db_id for m in conversation if m.db_id], **drawn, "tries": tries}


def make_dream(ask: Ask, *, bot_id: str, **made_of: Any) -> tuple[str, str, dict[str, Any]]:
    """:func:`write_dream` for a dream that is kept: ``(dream, one-line version, recipe)``."""
    dream, recipe = write_dream(ask, bot_id=bot_id, **made_of)
    gist = _reply(ask, prompt_text("dreams.gist", bot_id, {"dream": dream}).strip(), 0.3)
    return dream, " ".join(gist.split()), recipe
