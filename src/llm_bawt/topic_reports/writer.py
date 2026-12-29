"""Turning collected stories into report lines, and every sentence the app says itself."""
from __future__ import annotations

import json
import re
from collections.abc import Callable
from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from .packet import render, same_story, words
from .sources import Story, Topic, plain
from .titles import is_cut

PROMPT_KEY = "reports.topic"
MAX_ITEMS = 5
#: Of those, how many can be about one team, company or person while others have news.
MAX_PER_NAME = 2
#: Earlier stories shown on a day with nothing new.
MAX_EARLIER = 3
#: A report this short gets more headlines, or says that is all there was.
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


def _tells_another(line: str, story: Story, stories: list[Story]) -> bool:
    """Whether ``line`` is another story's headline, which a small model puts under the wrong number."""
    said = words(line)
    own = len(said & words(story.title))
    return any(same_story(line, other.title) and len(said & words(other.title)) > own for other in stories)


def _line(text: Any, story: Story, stories: list[Story]) -> str:
    """The model's line, or the story's own headline when the line can't be trusted."""
    text = text.strip() if isinstance(text, str) else ""
    line = plain(text, MAX_LINE)
    if not line or is_cut(text) or re.search(r"https?:|www\.|[\[\]`]", line):
        return story.title
    told = f"{story.title} {story.summary}"
    if not _numbers(line) <= _numbers(told) or _names_added(line, f"{told} {story.source}"):
        return story.title
    if _tells_another(line, story, stories):
        return story.title
    return line


def headline(story: Story) -> dict[str, Any]:
    return {"text": story.title, "source": story.source, "url": story.url, "update": False}


def headlines(stories: list[Story]) -> list[dict[str, Any]]:
    return [headline(story) for story in stories[:MAX_ITEMS]]


def is_earlier(items: list[dict[str, Any]]) -> bool:
    """Whether these are earlier stories, shown because nothing was new."""
    return any(item.get("earlier") for item in items)


def _shown(told: list[Story], left: list[Story]) -> list[Story]:
    """The stories a report shows: those the model picked, and ``left`` in place of too many about one name.

    A short report is filled from ``left`` too. None is about an event that is already in it.
    """
    def full(name: str) -> bool:
        return bool(name) and sum(story.name == name for story in shown) >= MAX_PER_NAME

    shown: list[Story] = []
    for story in told:
        if len(shown) < MAX_ITEMS and not full(story.name):
            shown.append(story)
    over = [story for story in told if story not in shown]
    room = MAX_ITEMS if len(told) <= FEW else min(MAX_ITEMS, len(told))
    left = sorted(left, key=lambda story: is_cut(story.title))
    # When nothing else has news, more about the same name is still better than less.
    for stories, spread in ((left, True), (over, False), (left, False)):
        for story in stories:
            if len(shown) < room and story not in shown and not (spread and full(story.name)) and (
                    story in over or not any(same_story(story.title, other.title, shared=0.5) for other in shown)):
                shown.append(story)
    return shown


def write(ask:Callable[[str], str], *, topic: Topic, stories: list[Story],
          reported: list[str]) -> tuple[list[dict[str, Any]], list[Story], list[Story]]:
    """Report items from ``stories``, developments of earlier reports first, the stories left out, and the
    ones the model never mentioned, which a small model does with most of them.

    The ones left out had no room; a story that only repeats another isn't among
    them. A small model also leaves out most of a full list, so a short report is
    filled with their headlines, marked ``headline``. No items means the model found nothing worth telling. The link and
    source always come from the app's own record of the story.
    """
    from ..prompts.text import prompt_text

    answer = ask(prompt_text(PROMPT_KEY, None, {
        "topic": topic.label, "max_items": str(MAX_ITEMS), "stories": render(stories),
        "reported": "\n".join(f"- {line}" for line in reported) or "(this is the first report)",
    }))
    match = re.search(r"\{.*\}", answer or "", re.DOTALL)
    try:
        report = json.loads(match.group(0)) if match else {}
        rows = report["items"]
    except (ValueError, KeyError, TypeError):
        report, rows = {}, None
    if not isinstance(rows, list):
        raise ReportFailed("the model's answer was not a report")
    used: set[int] = set()

    def named(number: Any) -> Story | None:
        """The story with this number, the first time it is named."""
        if type(number) is not int or number in used or not 1 <= number <= len(stories):
            return None
        used.add(number)
        return stories[number - 1]

    items = []
    for row in rows:
        if (story := named(row.get("id") if isinstance(row, dict) else None)) is None:
            continue
        items.append({**headline(story), "text": _line(row.get("text"), story, stories),
                      "update": bool(reported) and row.get("update") is True, "story": story})
    if rows and not items:
        raise ReportFailed("the model named no story it was given")
    items.sort(key=lambda item: not item["update"])
    repeats, later = (value if isinstance(value, list) else [] for value in (report.get("repeats"), report.get("later")))
    repeated = [stories[number - 1] for number in repeats if type(number) is int and 1 <= number <= len(stories)]
    told = [item.pop("story") for item in items]
    later = [story for story in filter(None, map(named, later)) if story not in repeated]
    unmentioned = [story for number, story in enumerate(stories, start=1) if number not in used and story not in repeated]
    shown = _shown(told, later + unmentioned) if told else []
    items = [item for item, story in zip(items, told, strict=True) if story in shown] + [
        {**headline(story), "headline": True} for story in shown if story not in told]
    left_out = [story for story in told if story not in repeated] + later
    return items, *([story for story in left if story not in shown] for left in (left_out, unmentioned))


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
#: In place of an offer, from a bot whose model can't be relied on to do a job.
TOO_SMALL = (
    "An online model may reply faster than my small local model, but your messages go to the provider and you may have"
    " to pay. To switch, open [Settings › Models](/settings/models) and press “Add model” next to “Chat models”. Choose a"
    " provider, press “Connect or fix a connection” to connect it, then add one of its models. Last, select my name under"
    " “Who runs what” and choose the new model.")


def greeting(name: str, first: str, *, offer: str | None, more: str = MORE) -> str:
    """A hello. The offer is its own last paragraph, so a plain "yes" can only answer that."""
    return "\n\n".join(filter(None, (f"Hi, I'm {name}. {first}", more if offer != TOO_SMALL else None, offer)))


def hello(*, name: str, topic: Topic, status: str, next_at: str, offer: str | None, found: int = 0,
          earlier: bool = False) -> str:
    """The coordinator's first message, once the first report has an outcome.

    ``found`` is how many stories it has to show, ``earlier`` whether those are left over from before.
    """
    noun, news = _escape(topic.noun), _escape(topic.news)
    first = {
        "written": f"Your first {noun} report is ready, and I'll be back with the next one {next_at}.",
        "headlines": f"My model didn't answer, so I couldn't write your first {noun} report."
                     f" {'The one headline I found is' if found == 1 else 'The headlines are'} on the page,"
                     f" and I'll write the next one {next_at}.",
        "nothing_new": f"I found one {news} story, but didn't pick it for a written report."
                       f" The headline is on the page, and I'll check again {next_at}." if found == 1
                       else f"I found some {news}, but didn't pick any of it for a written report."
                       f" The headlines are on the page, and I'll check again {next_at}." if found
                       else f"I found no {news} from the last 24 hours. I'll check again {next_at}.",
        "no_sources": f"I couldn't get today's news, so there's no {noun} report yet."
                      f" I'll try again {next_at}.",
    }[status]
    if earlier:
        first = (f"Nothing new in {noun} since your last report. The page has earlier stories that didn't make a report,"
                 f" and I'll check again {next_at}.")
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
    def lines_of(rows: list[dict[str, Any]]) -> str:
        return "\n".join(f"- {_escape(item['text'])} [{_escape(item['source'])}]({item['url']})" for item in rows)

    more = [item for item in items if item.get("headline")]
    listed = lines_of([item for item in items if not item.get("headline")])
    weekly_offer = "You haven't opened the last three. I can send these once a week instead if you like."
    if is_earlier(items):
        # Not "you haven't seen": the page may have shown the headline while the report was being written.
        which = "One earlier story" if len(items) == 1 else "A few earlier stories"
        return "\n\n".join([f"Nothing new in {_escape(topic.noun)} since your last report."
                            f" {which} that didn't make a report:", listed, f"I'll check again {next_at}.", *([weekly_offer] if offer_weekly else [])])
    local = slot.astimezone(ZoneInfo(zone))
    lines = [f"**{_escape(topic.label)}, {local:%A}, {local:%B} {local.day}**"]
    if status == "headlines":
        which = "this is the one headline" if len(items) == 1 else "these are the headlines"
        lines.append(f"My model didn't answer, so {which} I collected, not a written report.")
    if status == "nothing_new":
        lines.append("I found one headline and didn't pick it for a written report." if len(items) == 1
                     else "I didn't pick any of these for a written report. They're the headlines I found.")
    lines.append(listed)
    if more:
        lines += [f"{'One more headline' if len(more) == 1 else 'More headlines'}, not written up:", lines_of(more)]
    elif status == "written" and len(items) <= FEW:
        # A ready-made topic's feeds reach further back than that.
        lines.append(f"That's all I found worth telling{'' if topic.sources else f' from {span}'}.")
    if gone := missing_line(missing, answered):
        lines.append(gone)
    if offer_weekly:
        lines.append(weekly_offer)
    return "\n\n".join(lines)
