"""How one dream is made (TASK-4061).

A few loose nouns from the bot's own conversations, a feeling and an odd thing
are handed to the bot's own model with a randomly drawn shape and ending. The
code draws; the wording is all in the ``dreams.*`` prompts.
"""
from __future__ import annotations

import random
import re
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from sqlalchemy import text

from ..prompts.text import prompt_text
from ..utils.bot_partition import sanitize_table_name
from .cut_off_text import as_model_reads
from ..message_authorship import not_bawthub_sql
from .dreams import SAID_BY_USER
from .read_scope import owner_sql

DAY = 86400
RECENT_DAYS = 7
OLD_DAYS = 30
#: The next dream stays away from what the last few were made of.
AVOID_LAST = 10
FRIGHTENING = 0.25
WRONG_FACE = 0.25
USER_PRESENT = 0.6
TRIES = 3
LINE_CHARS = 400
MAX_TOKENS = 1200

_WORD = re.compile(r"[^\W\d_]{3,}")
_EVERYDAY = frozenset("about after again all always and any are been before being but can did for from"
                      " get got had has have her him his how into its just like more not now off one only"
                      " our out own same see she some something that the their them then there they thing"
                      " this through too two very want was way were what when where which while who whose"
                      " with without yet you your".split())

#: ``ask(prompt, temperature)``: one isolated call to the bot's own model.
Ask = Callable[[str, float], str]


class DreamFailed(RuntimeError):
    """No usable dream came back. The message never quotes one."""


@dataclass(frozen=True)
class Scrap:
    message_id: str
    text: str


def draw_scraps(conn, bot_id: str, user_id: str, until: float) -> list[Scrap]:
    """One random line from the last week of talk before ``until`` and one from months ago.

    Only this bot and user's ordinary conversation. A short history falls back
    to whatever it has.
    """
    def draw(where: str, taken: list[str]) -> Scrap | None:
        row = conn.execute(text(f"""
            SELECT m.id, m.role, m.content FROM messages m
            WHERE m.bot_id = :partition AND {owner_sql("m.session_id", bot="bot", user="user")}
              AND (({SAID_BY_USER}) OR (m.role = 'assistant' AND {not_bawthub_sql('m')}))
              AND COALESCE(m.recalled_history, FALSE) = FALSE
              AND length(btrim(m.content)) >= 25 AND m.content !~* 'dream'
              AND NOT m.id = ANY(:taken) AND m.timestamp <= :anchor AND {where}
            ORDER BY random() LIMIT 1
        """), {"partition": sanitize_table_name(bot_id), "bot": bot_id, "user": user_id,
               "anchor": until, "taken": taken,
               "week": until - RECENT_DAYS * DAY,
               "month": until - OLD_DAYS * DAY}).first()
        said = " ".join(as_model_reads(row.role, row.content).split())[:LINE_CHARS] if row else ""
        return Scrap(row.id, said) if said else None

    scraps: list[Scrap] = []
    for wanted in ("m.timestamp >= :week", "m.timestamp < :month"):
        taken = [s.message_id for s in scraps]
        if scrap := draw(wanted, taken) or draw("TRUE", taken):
            scraps.append(scrap)
    return scraps


def _words(value: str) -> set[str]:
    return {w.rstrip("s") for w in set(_WORD.findall(value.lower())) - _EVERYDAY}


def _nouns(reply: str, line: str) -> list[str]:
    """The reply's nouns, without any name the model made up.

    Asked for a person where the line has none, it invents one. A capital that
    the line doesn't have either is only a capital: the noun is an ordinary thing.
    """
    nouns = []
    for part in re.split(r"[,;\n]", reply):
        noun = part.strip(" .\"'*-")
        if noun[:1].isupper() and noun not in line:
            noun = noun.lower() if noun.lower() in line.lower() else ""
        if noun and len(noun.split()) <= 4:
            nouns.append(noun)
    return nouns[:3]


def repeats_itself(dream: str) -> bool:
    said = Counter(s.strip().lower() for s in re.split(r"[.!?\n]+", dream) if s.strip())
    return any(n > 1 for n in said.values())


def _reply(ask: Ask, prompt: str, temperature: float) -> str:
    for _ in range(TRIES):
        if reply := (ask(prompt, temperature) or "").strip():
            return reply
    raise DreamFailed("the bot's model returned nothing")


class _Draw:
    """The random picks for one dream, away from what ``recent`` dreams were made of.

    ``recent`` is the last dreams (``dreams.recent_recipes``), newest first.
    """

    def __init__(self, bot_id: str, recent: list[dict[str, Any]], rng: random.Random | None):
        self.bot_id, self.recent, self.rng = bot_id, recent, rng or random.Random()
        self.seen: set[str] = set()
        for past in recent:
            self.seen |= _words(" ".join([past["content"], past["recipe"].get("odd_thing") or "",
                                          *past["recipe"].get("nouns", [])]))

    def words(self, key: str, **values: str) -> str:
        return prompt_text(key, self.bot_id, values or None).strip()

    def pick(self, key: str, used: str = "", avoid: set[str] = frozenset()) -> str:
        """A line of a list prompt that recent dreams didn't draw, if one is left.

        Better still, one that shares no word with ``avoid``.
        """
        lines = [line.strip() for line in self.words(f"dreams.{key}").splitlines() if line.strip()]
        if not lines:
            raise DreamFailed(f"the dreams.{key} list is empty")
        before = {r["recipe"].get(used) for r in self.recent} if used else set()
        unused = [line for line in lines if line not in before] or lines
        return self.rng.choice([line for line in unused if not _words(line) & avoid] or unused)

    def prompt(self, material: list[str], user_name: str) -> tuple[str, dict[str, Any]]:
        """The prompt that writes a dream from ``material``, and what was drawn for it."""
        odd_thing = self.pick("odd_things", "odd_thing", avoid=self.seen)
        feeling = self.pick("feelings", "feeling")
        shape = self.pick("shapes")
        fear = self.pick("fears", "fear") if self.rng.random() < FRIGHTENING else None
        ending = self.words("dreams.ending_frightening", fear=fear) if fear else self.pick("endings")
        user_present, wrong_face = self.rng.random() < USER_PRESENT, self.rng.random() < WRONG_FACE
        extras = [self.words("dreams.user_present", user=user_name)] if user_present else []
        if wrong_face:
            extras.append(self.words("dreams.wrong_face"))
        return self.words("dreams.write", scraps="; ".join([*material, feeling, odd_thing]), shape=shape,
                          ending=ending, extras="\n".join(extras)), {
            "feeling": feeling, "odd_thing": odd_thing, "shape": shape, "ending": ending, "fear": fear,
            "user_present": user_present, "wrong_face": wrong_face,
        }


def dream_prompt(*, bot_id: str, user_name: str, scraps: list[Scrap], recent: list[dict[str, Any]],
                 rng: random.Random | None = None) -> str:
    """The writing prompt for a bot that dreams in its own turn, because its model can't be called alone."""
    if not scraps:
        raise DreamFailed("there is no conversation to dream about")
    drawn = _Draw(bot_id, recent, rng)
    lines = drawn.words("dreams.raw_lines", lines=" / ".join(f'"{s.text}"' for s in scraps))
    return drawn.prompt([lines], user_name)[0]


def write_dream(ask: Ask, *, bot_id: str, user_name: str, draw: Callable[[], list[Scrap]],
                recent: list[dict[str, Any]], rng: random.Random | None = None) -> tuple[str, dict[str, Any]]:
    """``(dream, recipe)``, or :class:`DreamFailed`."""
    drawn = _Draw(bot_id, recent, rng)
    # Someone's name may come back; a thing may not.
    nouns: list[str] = []
    sources: list[str] = []
    for _ in range(TRIES):
        scraps = draw()
        if not scraps:
            raise DreamFailed("there is no conversation to dream about")
        for scrap in scraps:
            boiled = _nouns(_reply(ask, drawn.words("dreams.boil", line=scrap.text), 0.3), scrap.text)
            fresh = [n for n in boiled
                     if n not in nouns and (n[:1].isupper() or not _words(n) & drawn.seen)]
            if fresh:
                nouns += fresh
                sources.append(scrap.message_id)
        if nouns:
            break

    prompt, picks = drawn.prompt(nouns, user_name)
    for tries in range(1, TRIES + 1):
        dream = _reply(ask, prompt, 1.0)
        if not repeats_itself(dream):
            break
    else:
        raise DreamFailed("every version repeated itself")
    return dream, {"source_message_ids": sources, "nouns": nouns, **picks, "tries": tries}


def make_dream(ask: Ask, *, bot_id: str, **made_of: Any) -> tuple[str, str, dict[str, Any]]:
    """:func:`write_dream` for a dream that is kept: ``(dream, one-line version, recipe)``."""
    dream, recipe = write_dream(ask, bot_id=bot_id, **made_of)
    gist = _reply(ask, prompt_text("dreams.gist", bot_id, {"dream": dream}).strip(), 0.3)
    return dream, " ".join(gist.split()), recipe
