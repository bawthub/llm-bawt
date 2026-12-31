"""What the caller asks to see on a call, done by the call itself (TASK-4746).

"Show me the mockup" needs no turn of the bot's, which may be busy. :func:`listed`
collects what the words can mean, a small model picks from that list by number, and
:func:`act` moves the caller's window through the same events ``ui_navigate`` and
``call_action`` send. The model never writes an address, and anything it doesn't
answer in the exact form goes to the bot as an ordinary message. "Go back" and
"close that" alone need no model: :func:`plainly`.

Choosing changes nothing, so a choice the caller talks over is simply dropped.
"""
from __future__ import annotations

import difflib
import logging
import re
import time
from collections.abc import Awaitable, Callable, Iterable
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import BaseModel, Field

from .. import ui_navigation as nav
from ..memory.speaker_attribution import ASSISTANT, BOT, is_screen_line, live_voice_speaker, speaker_of
from ..message_authorship import SYSTEM_AUTHORS
from ..prompts.text import prompt_text
from ..task_refs import task_ref
from . import settings as call_setting

log = logging.getLogger(__name__)

PROMPT_KEY = "calls.screen"
MAX_SAID = 200  # longer is more than "show me that"
MAX_LABEL = 80
RECENT_LINES = 2
RECENT_CHARS = 400
MAX_FROM_CHAT = 20
MAX_ARTIFACTS = 15
#: How long our own "which one?" is taken to be what the next words answer.
QUESTION_SECONDS = 120
PAGES_SECONDS = 1.0
PAGES_KEPT_SECONDS = 300

#: Only words like these are worth a model's time; the rest go straight to the bot.
_MAY_ASK = re.compile(
    r"\b(show|open|reopen|display|navigate|close|dismiss|go(ing)?\s+(back|to)|back\s+to|take\s+me|jump\s+to"
    r"|(bring|pull|put)\b.*\bup|let\s+me\s+see|on\s+(my|the)\s+screen|previous\s+page)\b", re.IGNORECASE)
_LINK = re.compile(r"\[([^\]\n]{1,200})\]\((/[^)\s]+)\)")
_ARTIFACT = re.compile(r"\bpg_[0-9A-Z]{26}\b")
_TASK = re.compile(r"\bTASK-[1-9][0-9]{0,9}\b", re.IGNORECASE)
_CARD = re.compile(r"^```html-card\b[^\n]*?\btitle=\"([^\"\n]+)\"", re.MULTILINE)
_NAMES_NOTHING = frozenset(
    "a an the that this it and or of for in on to from with me my you your we our i is was one page chat bot app show open"
    " go back take bring pull put up let see close please can could now again just".split())
_ANSWER = re.compile(r"(open|ask) (\d{1,3})(?: (\d{1,3}))?|back|close", re.IGNORECASE)
#: What people say around a request without asking for anything more.
_FILLER = r"(?:(?:ok|okay|alright|all right|right|hey|so|um|uh|and|now|then|just|please|thanks|thank you|real quick" \
          r"|(?:can|could|would|will) you|let us|lets|i want to|id like to|go ahead and|for me) )*"
_BARE = re.compile(
    rf"{_FILLER}(?:(?P<back>(?:(?:go|take me|bring me|get me) back|go to the (?:previous|last) (?:page|screen))"
    r"(?: (?:a|one) (?:page|screen)| to (?:where i was|the (?:previous|last) (?:page|screen)))?)"
    r"|(?:close|dismiss) (?:it|this|that|(?:(?:the|this|that) )?(?:popup|pop up|window|dialog))) "
    rf"{_FILLER}")


@dataclass(frozen=True)
class Item:
    """Something a window can open."""

    label: str
    about: str
    path: str = ""
    task: str = ""
    kind: str = ""  # what else it can be called
    by_name: bool = False  # meant only when the words name it


class Choice(BaseModel):
    """What was picked: the answer of ``decide`` and the question to ``act``."""

    do: Literal["open", "back", "close", "ask"]
    path: str = Field("", max_length=nav.MAX_PATH)
    task: str = Field("", max_length=64)
    label: str = Field("", max_length=MAX_LABEL)
    other: str = Field("", max_length=MAX_LABEL)  # with ``ask``: the second one


def _field(row: Any, name: str) -> Any:
    return row.get(name) if isinstance(row, dict) else getattr(row, name, None)


def _content(row: Any) -> str:
    return str(_field(row, "content") or "")


def _plain(words: str, limit: int = MAX_LABEL) -> str:
    """One line that can be said aloud or stand in a link."""
    return " ".join(re.sub(r"[\[\]()<>*`]", " ", words).split())[:limit].strip()


def _just_asked(rows: list[Any], now: float) -> bool:
    """Whether the chat ends with a question they may be answering."""
    last = rows[-1] if rows else None
    return (last is not None and _field(last, "role") == "assistant" and _content(last).rstrip().endswith("?")
            and now - float(_field(last, "timestamp") or 0) < QUESTION_SECONDS)


def _asked_which(rows: list[Any], now: float) -> bool:
    """Whether the call itself has just asked which one they mean."""
    return _just_asked(rows, now) and is_screen_line(_field(rows[-1], "id") or _field(rows[-1], "db_id"))


def plainly(said: str, rows: list[Any]) -> Choice | None:
    """"Go back" and "close that" when they say nothing more. The model gave half of these
    to the bot, more or fewer by the bot's name (TASK-5012)."""
    words = " ".join(re.findall(r"\w+", re.sub(r"['’]", "", said.lower())))
    match = _BARE.fullmatch(f"{words} ")
    if match is None or _just_asked(rows, time.time()):
        return None
    return Choice(do="back" if match["back"] else "close")


def may_ask(said: str, rows: list[Any]) -> bool:
    said = said.strip()
    return 0 < len(said) <= MAX_SAID and bool(_MAY_ASK.search(said) or _asked_which(rows, time.time()))


def _around(content: str, start: int, end: int) -> str:
    return _plain(content[max(0, start - 80):end + 80], 200)


def _from_chat(rows: Iterable[Any], bot_id: str, titles: dict[str, str]) -> list[Item]:
    """What this chat links to or names, latest first."""
    out: list[Item] = []
    for row in reversed(list(rows)):
        content = _content(row)
        found: list[tuple[int, Item]] = []
        for m in _LINK.finditer(content):
            if path := nav.clean_path(m[2]):
                if "/playground?" in path and (artifact := _ARTIFACT.search(path)):
                    path = _artifact_path(artifact[0])  # an older link names the page's old address
                found.append((m.start(), Item(_plain(m[1]), _around(content, *m.span()), path)))
        for m in _ARTIFACT.finditer(content):
            found.append((m.start(), Item(titles.get(m[0], "the Playground item"), _around(content, *m.span()),
                                          _artifact_path(m[0]))))
        for m in _TASK.finditer(content):
            # Told only the number, the model doesn't take it for "that task card".
            about = _plain(f"a task card. {_around(content, *m.span())}", 200)
            found.append((m.start(), Item(m[0].upper(), about, task=m[0].upper(), kind="task card")))
        message = _field(row, "id") or _field(row, "db_id")
        for m in _CARD.finditer(content):
            found.append((m.start(), Item(_plain(m[1]), "a card drawn in this chat",
                                          f"/chat/{bot_id}?message={message}", kind="card")))
        out.extend(item for _, item in sorted(found, key=lambda at: at[0]))
    return out


def _artifact_path(artifact_id: str) -> str:
    return f"/media/playground?open={artifact_id}"


def listed(rows: list[Any], *, bot_id: str, artifacts: list[dict[str, Any]], pages: list[dict[str, str]],
           bots: dict[str, str | None]) -> list[Item]:
    """Everything the words can mean, the likeliest first. Each place is there once."""
    titles = {a["id"]: _plain(a["title"]) for a in artifacts}
    items = _from_chat(rows, bot_id, titles)[:MAX_FROM_CHAT]
    items += [Item(titles[a["id"]], _plain(f"in the Playground. {a.get('note') or ''}", 200), _artifact_path(a["id"]))
              for a in artifacts]
    for page in pages:
        # Bare, these mean the page of the bot they are talking to, as for ui_navigate.
        path = f"{page['path']}/{bot_id}" if page["path"] in ("/chat", "/avatar") else page["path"]
        label = _plain(page["label"])
        items.append(Item(label, _plain(f"the {label} page of the app. {page.get('description') or ''}", 200), path,
                          by_name=page["path"] != "/chat"))
    items += [Item(f"{_plain(name or slug)}'s chat", "the chat with that bot", f"/chat/{slug}", by_name=slug != bot_id)
              for slug, name in sorted(bots.items())]
    first: dict[tuple[str, str], Item] = {}
    for item in items:
        if item.label:
            first.setdefault((item.path, item.task), item)
    return list(first.values())


def _words(text: str) -> set[str]:
    """The words of ``text`` that can name something, without plurals."""
    text = text.lower().replace("-", "").replace("'s", "")
    return {w[:-1] if len(w) > 3 and w.endswith("s") else w for w in re.findall(r"\w+", text)} - _NAMES_NOTHING


def meant(said: str, rows: list[Any], items: list[Item]) -> list[Item]:
    """The items ``said`` can be about. The model picks badly from a list of every page there is."""
    # "The first one" names nothing: what we asked does.
    spoken = _words(f"{said} {_content(rows[-1])}" if _asked_which(rows, time.time()) else said)

    def named(item: Item) -> bool:
        # Heard by machine, so a name need only be close.
        name = _words(item.label)
        return bool(name) and all(difflib.get_close_matches(word, spoken, 1, 0.8) for word in name)

    sent = [item for item in items if not item.by_name]
    fits = [item for item in sent if spoken & _words(f"{item.label} {item.kind}")]
    return [item for item in items if (named(item) if item.by_name else item in (fits or sent))]


def _who(row: Any, otherwise: str) -> str:
    spoke = live_voice_speaker(_field(row, "id") or _field(row, "db_id"), _field(row, "role"))
    return "Narrator" if spoke else otherwise


def question(said: str, rows: list[Any], items: list[Item]) -> str:
    """The message the small model answers."""
    # Without what the user said before: it is taken for part of what they ask now.
    who = {**SYSTEM_AUTHORS, ASSISTANT: "Bot", BOT: "Another bot"}
    talk = "\n".join(f"{_who(row, who[kind])}: {_plain(_content(row), RECENT_CHARS)}"
                     for row in rows[-RECENT_LINES:] if (kind := speaker_of(row).kind) in who)
    numbered = "\n".join(f"{n}. {item.label} ({item.about})" for n, item in enumerate(items, 1))
    return f"<items>\n{numbered}\n</items>\n<chat>\n{talk}\n</chat>\n<said>{_plain(said, MAX_SAID)}</said>"


def parse(answer: str | None, items: list[Item]) -> Choice | None:
    """The model's answer, or None (the bot's to do) unless it is exactly one of the forms asked for."""
    match = _ANSWER.fullmatch((answer or "").strip().rstrip("."))
    if match is None:
        return None
    if not match[1]:
        return Choice(do="back" if match[0].lower() == "back" else "close")
    kind, numbers = match[1].lower(), [int(n) for n in match.groups()[1:] if n]
    if len(set(numbers)) != (1 if kind == "open" else 2) or len(numbers) > 2 or not all(
            1 <= n <= len(items) for n in numbers):
        return None
    if kind == "open":
        if len(numbers) != 1:
            return None
        item = items[numbers[0] - 1]
        return Choice(do="open", path=item.path, task=item.task, label=item.label)
    return Choice(do="ask", label=items[numbers[0] - 1].label, other=items[numbers[1] - 1].label)


_pages: tuple[float, list[dict[str, str]]] = (0.0, [])


async def app_pages() -> list[dict[str, str]]:
    """The pages this install has, as BawtHub names them; none while it can't say."""
    global _pages
    import httpx
    from agent_bridge.shared_tls import shared_tls

    from ..bawthub_auth import service_auth
    from ..service_urls import web_url

    until, kept = _pages
    if time.monotonic() < until:
        return kept
    try:
        async with httpx.AsyncClient(verify=shared_tls(), timeout=PAGES_SECONDS) as http:
            response = await http.get(f"{web_url().rstrip('/')}/api/preferences/navigation/pages", auth=service_auth())
        response.raise_for_status()
        pages = [page for page in response.json()["pages"] if nav.clean_path(page["path"]) and ":" not in page["path"]]
    except Exception as error:  # noqa: BLE001 - what the chat links to can still be opened
        log.warning("The app's pages could not be read: %s", type(error).__name__)
        return kept
    _pages = (time.monotonic() + PAGES_KEPT_SECONDS, pages)
    return pages


async def _with_redis(ask: Callable[[Any], Awaitable[Any]]) -> Any:
    from ..redis_clients import connect_async, redis_url

    url = redis_url()
    if not url:
        raise RuntimeError("live events unavailable")
    client = connect_async(url, read_timeout=None)  # waits for the window's answer
    try:
        return await ask(client)
    finally:
        await client.aclose()


async def _open(choice: Choice, bot_id: str, user_id: str) -> tuple[str, str]:
    """``(line, link)``: the prompt of what to say, and the link the chat must then have."""
    task = task_ref(choice.task) if choice.task else None
    path = "" if task else nav.clean_path(choice.path)
    if path is None or not (task or path):
        return "calls.screen_missing", ""
    event = nav.new_event(bot_id=bot_id, user_id=user_id, path=path, reason=None, task=task, on_call=True)
    try:
        outcome, _ = await _with_redis(lambda client: nav.publish_and_wait(client, event))
    except Exception:
        log.warning("The call could not reach the app", exc_info=True)
        outcome = nav.NO_CLIENT
    if outcome == nav.NAVIGATED:
        return "calls.screen_opened", ""
    if outcome == nav.NO_PAGE:
        return "calls.screen_missing", ""
    link = f"[{_plain(choice.label) or 'Open it'}]({path or f'/tasks/tasks/{task}'})"
    return ("calls.screen_unsure" if outcome == nav.UNCONFIRMED else "calls.screen_link"), link


async def _press(action: str, done: str, bot_id: str, user_id: str) -> str:
    event = call_setting.action_event(bot_id=bot_id, user_id=user_id, action=action, text=None, user_wrote=True)
    try:
        answer = await _with_redis(lambda client: call_setting.ask(client, event))
    except Exception:
        log.warning("The call could not reach the app", exc_info=True)
        answer = call_setting.UNCONFIRMED
    if "done" in answer:
        return done
    return "calls.screen_unsure" if answer == call_setting.UNCONFIRMED else "calls.screen_nothing"


async def act(choice: Choice, *, bot_id: str, user_id: str) -> tuple[str, str]:
    """Do it. ``(what to say, what the chat keeps)``: the same words, with the link when they need one.

    The words come from what the window reported, never from what was asked of it.
    """
    link = ""
    if choice.do == "ask":
        said = prompt_text("calls.screen_which", bot_id, {"first": choice.label, "second": choice.other})
        return said, said
    if choice.do == "open":
        line, link = await _open(choice, bot_id, user_id)
    elif choice.do == "back":
        line = await _press("back", "calls.screen_back", bot_id, user_id)
    else:
        line = await _press("close_popup", "calls.screen_closed", bot_id, user_id)
    said = prompt_text(line, bot_id)
    return said, f"{said} {link}".strip()


def from_the_bot(row: Any) -> bool:
    """A row the chat's own people wrote: not what OpenAI's voice said or heard."""
    row_id = _field(row, "id") or _field(row, "db_id")
    return is_screen_line(row_id) or live_voice_speaker(row_id, _field(row, "role")) is None
