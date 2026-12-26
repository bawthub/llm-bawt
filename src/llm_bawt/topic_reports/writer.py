"""Turning collected stories into report lines, and every sentence the app says itself."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from .packet import render
from .sources import Story, Topic, plain

PROMPT_KEY = "reports.topic"
MAX_ITEMS = 5
#: A report this short says that is all there was.
FEW = 2
MAX_LINE = 260
MAX_TOKENS = 1200


class ReportFailed(RuntimeError):
    """The model gave nothing usable; the report shows headlines instead."""


def _numbers(text: str) -> set[str]:
    return {number.replace(",", "") for number in re.findall(r"\d+(?:[.,]\d+)*", text)}


def _plain_word(word: str) -> str:
    return re.sub(r"['’]s?$", "", word).replace(".", "").casefold()


def _same_place(one: str, other: str) -> bool:
    """"Russian" for "Russia", "Ukrainians" for "Ukraine"; never "Francis" for "France"."""
    stem = re.sub(r"[aeo]$", "", other)
    return len(stem) >= 4 and re.fullmatch(re.escape(stem) + r"(?:i|s|(?:an|ian|ean|ish|ese|ic)s?)?", one) is not None


def _names_added(line: str, told: str) -> bool:
    """Whether ``line`` has a name its story never gave, like a first name the model knows.

    A sentence's first word has a capital either way, so it can't be judged.
    """
    words = r"[^\W\d_](?:[\w'’]|\.(?=\w))*"
    known = {_plain_word(word) for word in re.findall(words, told)}
    for match in re.finditer(words, line):
        before = line[:match.start()].rstrip(" \"'“‘(")
        if not match.group()[0].isupper() or not before or before[-1] in ".!?:":
            continue
        name = _plain_word(match.group())
        if name not in known and not any(_same_place(name, word) or _same_place(word, name) for word in known):
            return True
    return False


def _line(text: Any, story: Story) -> str:
    """The model's line, or the story's own headline when the line can't be trusted."""
    line = plain(text if isinstance(text, str) else "", MAX_LINE)
    if not line or re.search(r"https?:|www\.|[\[\]`]", line):
        return story.title
    told = f"{story.title} {story.summary}"
    if not _numbers(line) <= _numbers(told) or _names_added(line, f"{told} {story.source}"):
        return story.title
    return line


def headline(story: Story) -> dict[str, Any]:
    return {"text": story.title, "source": story.source, "url": story.url, "update": False}


def headlines(stories: list[Story]) -> list[dict[str, Any]]:
    return [headline(story) for story in stories[:MAX_ITEMS]]


def write(ask: Callable[[str], str], *, topic: Topic, stories: list[Story],
          reported: list[str]) -> list[dict[str, Any]]:
    """Report items from ``stories``, developments of earlier reports first.

    An empty list means the model found nothing worth telling. The link and
    source always come from the app's own record of the story.
    """
    from ..prompts.text import prompt_text

    answer = ask(prompt_text(PROMPT_KEY, None, {
        "topic": topic.label, "max_items": str(MAX_ITEMS), "stories": render(stories),
        "reported": "\n".join(f"- {line}" for line in reported) or "(this is the first report)",
    }))
    match = re.search(r"\{.*\}", answer or "", re.DOTALL)
    try:
        rows = json.loads(match.group(0))["items"] if match else None
    except (ValueError, KeyError, TypeError):
        rows = None
    if not isinstance(rows, list):
        raise ReportFailed("the model's answer was not a report")
    items, used = [], set()
    for row in rows:
        number = row.get("id") if isinstance(row, dict) else None
        if type(number) is not int or number in used or not 1 <= number <= len(stories):
            continue
        used.add(number)
        story = stories[number - 1]
        items.append({**headline(story), "text": _line(row.get("text"), story),
                      "update": bool(reported) and row.get("update") is True})
    if rows and not items:
        raise ReportFailed("the model named no story it was given")
    return sorted(items, key=lambda item: not item["update"])[:MAX_ITEMS]


# ---- what the app says ---------------------------------------------------------


def clock(moment: datetime, zone: str) -> str:
    local = moment.astimezone(ZoneInfo(zone))
    return f"{local.hour % 12 or 12}:{local:%M %p}"


def when(moment: datetime, zone: str, now: datetime) -> str:
    """"at 3:00 PM" today, "tomorrow at 7:00 AM", or the weekday, with its date from a week on."""
    days = (moment.astimezone(ZoneInfo(zone)).date() - now.astimezone(ZoneInfo(zone)).date()).days
    local = moment.astimezone(ZoneInfo(zone))
    date = f", {local:%B} {local.day}," if days >= 7 else ""
    day = "" if days <= 0 else "tomorrow " if days == 1 else f"on {local:%A}{date} "
    return f"{day}at {clock(moment, zone)}"


def _escape(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#|~])", r"\\\1", text)


MORE = (
    "People hand me things like planning a trip, comparing something they"
    " want to buy, or a job they keep putting off. Mention anything like that and I'll write it down and get it done.")


def greeting(name: str, first: str, *, offer: str | None, more: str = MORE) -> str:
    """A hello. The offer is its own last paragraph, so a plain "yes" can only answer that."""
    return "\n\n".join(filter(None, (f"Hi, I'm {name}. {first}", more, offer)))


def hello(*, name: str, topic: Topic, status: str, next_at: str, offer: str | None, found: bool = False) -> str:
    """The coordinator's first message, once the first report has an outcome.

    ``found`` is whether it has any stories to show.
    """
    noun, news = _escape(topic.noun), _escape(topic.news)
    first = {
        "written": f"Your first {noun} report is ready, and I'll be back with the next one {next_at}."
                   " I'll only bring you what's new.",
        "headlines": f"My model didn't answer, so I couldn't write your first {noun} report."
                     f" Today's headlines are on the page, and I'll write the next one {next_at}.",
        "nothing_new": f"I found some {news}, but didn't pick any of it for a written report."
                       f" The headlines are on the page, and I'll check again {next_at}." if found
                       else f"I found no {news} from the last 24 hours. I'll check again {next_at}.",
        "no_sources": f"I couldn't get today's news, so there's no {noun} report yet."
                      f" I'll try again {next_at}.",
    }[status]
    return greeting(name, first, offer=offer, more=f"I can take on more than news. {MORE}")


def missing_line(missing: list[str], answered: int) -> str:
    """Which sources didn't answer, for a report made from the others."""
    if not missing or not answered:
        return ""
    who = (f"{missing[0]}'s feed" if len(missing) == 1
           else f"The feeds of {', '.join(missing[:-1])} and {missing[-1]}")
    count = {1: "one", 2: "two", 3: "three"}.get(answered, str(answered))
    return f"{who} didn't answer today. This is from the other {count}."


def message(*, topic: Topic, status: str, items: list[dict[str, Any]], missing: list[str], answered: int,
            slot: datetime, zone: str, next_at: str, weekly: bool = False, told: bool = True,
            offer_weekly: bool = False) -> str:
    """A later report as a chat message. ``told`` is whether an earlier report had any news."""
    span = f"the last {'week' if weekly else '24 hours'}"
    if status == "no_sources":
        if topic.sources:
            return f"I couldn't get today's news. I'll try again {next_at}."
        return (f"I couldn't find any {_escape(topic.news)} just now. My search may have missed some,"
                f" so I'll try again {next_at}.")
    if status == "nothing_new" and not items:
        if not told:
            return f"I found no {_escape(topic.news)} from {span}. I'll check again {next_at}."
        return f"Nothing new in {_escape(topic.noun)} since your last report. I'll check again {next_at}."
    local = slot.astimezone(ZoneInfo(zone))
    lines = [f"**{_escape(topic.label)}, {local:%A}, {local:%B} {local.day}**"]
    if status == "headlines":
        lines.append("My model didn't answer, so these are the headlines I collected, not a written report.")
    if status == "nothing_new":
        lines.append("I didn't pick any of these for a written report. They're the headlines I found.")
    lines.append("\n".join(f"- {_escape(item['text'])} [{_escape(item['source'])}]({item['url']})"
                           for item in items))
    if status == "written" and len(items) <= FEW:
        # A ready-made topic's feeds reach further back than that.
        lines.append(f"That's all I found worth telling{'' if topic.sources else f' from {span}'}.")
    if gone := missing_line(missing, answered):
        lines.append(gone)
    if offer_weekly:
        lines.append("You haven't opened the last three. I can send these once a week instead if you like.")
    return "\n\n".join(lines)
