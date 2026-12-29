"""When Narrator speaks and what it is told (TASK-4752).

No I/O and no clock of its own: the caller feeds events and polls with the time,
so a live call and a replay of a saved turn run the same decisions.

One :class:`Ask` is out at a time. One that brings its own ``line`` is said as it
is; otherwise the caller streams the model's answer to it. The caller then asks :meth:`Narrator.wanted` when there are words to say, and calls either
:meth:`Narrator.spoke`, :meth:`Narrator.drop` or :meth:`Narrator.failed`.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

from .events import Event, StepEnded, StepStarted, StepWriting, TextDelta, TurnEnded, UserSaid

HEARD, PROGRESS, REPLY = "heard", "progress", "reply"
QUIET = "-"

#: Seconds a step must be on screen before it is worth a line.
WRITING_SEC = 1.5
RUNNING_SEC = 2.5
#: Silence before the next progress line, longer after each one in a row.
PROGRESS_GAPS_SEC = (4.0, 10.0, 20.0, 30.0, 45.0)
#: Quick steps are told together, once this many went by in this much silence.
GROUP_STEPS = 3
GROUP_GAP_SEC = 8.0
#: One long step is mentioned again after this long, then half as often each time.
STILL_SEC = 30.0
#: The same progress isn't said twice within this long.
REPEAT_SEC = 90.0
#: Ask for the next line this long before the last one has been said.
LEAD_SEC = 0.8
#: Longest pause after a failed model call.
MAX_HOLD_SEC = 16.0
#: Characters of ordinary speech in a second.
SPEECH_CPS = 15.0

#: A call's own words for what it is; the rest of it is only a hint.
_TITLES = ("description", "title")
_TITLE_CHARS = 160
_ARG_CHARS = 80
#: Words a line may have. A reply's grows with what there is to tell.
HEARD_WORDS, PROGRESS_WORDS = 6, 8
_REPLY_WORDS = (12, 35)
_REPLY_SHARE = 0.4
#: A part of the reply this short is said in the bot's own words: nothing is
#: faster, and a model given so little to go on makes something up.
OWN_WORDS = 28
_STEP_CHARS = 320
_SAID_CHARS = 1500
_SENTENCE = re.compile(r"(?s).*(?:(?:(?<!\s\d)(?<!\s\d\d)[.!?]|:(?=\n))[\"')\]*`]*(?=\s)|\n\n)")

#: The form a heard line has; anything else is an answer.
_HEARD_OPENERS = ("Okay,", "Right,", "Got it,")
#: Code, links, paths, lists, headings and tables are for the eye.
_NOT_SPEAKABLE = re.compile(r"`|https?:|\]\(|[\w~.]*/\w+/|\w_\w|\w\.[a-z]{2,4}\b|(?m:^\s*(?:[-*+#|>]|\d+\.)\s)|\|")
#: The first sentence with some substance ("Yes." alone goes with the next one).
_SENTENCES = re.compile(r"(?s).{12,}?(?<!\s\d)(?<!\s\d\d)[.!?][\"')\]*]*(?=\s)")
_ASKS = re.compile(r"\?[\"')*]*(?=\s|$)")
_PATH = re.compile(r"(?<![\w/\\])(?:[A-Za-z]:\\|~?/)[\w.@+-]+(?:[\\/][\w.@+-]*)+(?<![.])")
_FILE = re.compile(r"[\w./@~+-]*\w\.(?:py|tsx?|m?js|json|md|sh|exe|txt|sql|css|html|ya?ml|toml|vrm|zip|log)\b(?!/)(?:\.\w[\w-]*)?")
_CODE = re.compile(r"(?s)```.*?(?:```|\Z)|`[^`\n]* -{1,2}[A-Za-z][^`\n]*`")
_FIRST_SENTENCE = re.compile(r"(?s).+?(?:[.!?](?=\s|$)|$)")


@dataclass
class _Step:
    tool: str
    args: dict[str, Any]
    since: float
    writing: bool
    ended: float | None = None
    error: str | None = None
    told_at: float | None = None  # when a line last covered it
    reported: bool = False  # its end was in a message to the model
    reminders: int = 0


@dataclass(frozen=True)
class Ask:
    kind: str
    messages: list[dict[str, str]]
    at: float
    steps: tuple[str, ...] = ()
    reply_chars: int = 0
    said: int = 0
    line: str | None = None  # the words themselves, no model needed


@dataclass
class Narrator:
    history: list[dict[str, str]] = field(default_factory=list)
    _said: list[str] = field(default_factory=list)
    _reply: str = ""
    _steps: dict[str, _Step] = field(default_factory=dict)
    _over: bool = False
    _out: Ask | None = None
    _heard_due: bool = False
    _opened: bool = False  # some of the reply to the last message was said
    _progress_run: int = 0  # progress lines since the last reply or message
    _told: list[tuple[float, set[str]]] = field(default_factory=list)  # progress lines said
    _failures: int = 0  # model calls failed in a row
    _hold_until: float = 0.0  # no model call before this, after a failure
    _quiet_from: float = 0.0  # when the last line was finished aloud

    # -- what happened -----------------------------------------------------
    def feed(self, event: Event, now: float) -> None:
        if isinstance(event, UserSaid):
            if not event.text.strip():
                return
            self._said.append(event.text.strip())
            self._opened = False
            self._heard_due, self._over = True, False
            self._quiet_from = min(self._quiet_from, now)  # the user talks: we stop
        elif isinstance(event, TextDelta):
            self._reply += event.text
        elif isinstance(event, (StepWriting, StepStarted)):
            writing = isinstance(event, StepWriting)
            step = self._steps.get(event.id)
            if step is None:
                self._steps[event.id] = _Step(event.tool, event.args, now, writing)
            else:
                step.args, step.writing = event.args or step.args, writing
        elif isinstance(event, StepEnded):
            step = self._steps.get(event.id)
            if step is not None:
                step.ended, step.error = now, event.error
        elif isinstance(event, TurnEnded):
            self._over = True

    # -- what to say now ---------------------------------------------------
    def poll(self, now: float) -> Ask | None:
        """The line to ask the model for at ``now``, if any."""
        if self._out is not None or now < self._hold_until:
            return None
        if self._heard_due and not self._ready_reply():
            return self._ask(HEARD, now)
        if self._quiet_from - now > LEAD_SEC:
            return None
        if self._ready_reply():
            return self._ask(REPLY, now)
        if not self._over and (steps := self._worth_telling(now)):
            return self._ask(PROGRESS, now, steps)
        return None

    def wanted(self, now: float, line: str = "") -> bool:
        """Whether the line on its way is still true and still the thing to say.

        With the whole ``line``, also whether it says something new.
        """
        ask = self._out
        if ask is None:
            return False
        if ask.kind == HEARD:
            return not self._ready_reply() and len(self._said) == ask.said
        if len(self._said) != ask.said:
            return False  # the user spoke meanwhile
        if ask.kind == PROGRESS:
            open_ = any(self._steps[i].ended is None for i in ask.steps)
            grouped = len(ask.steps) >= GROUP_STEPS
            words = _content(line)
            if any(now - at < REPEAT_SEC and len(words & old) >= 0.7 * min(len(words), len(old))
                   for at, old in self._told if words and old):
                return False
            return not self._over and not self._ready_reply() and (open_ or grouped)
        return True

    def spoke(self, line: str, first_word: float) -> None:
        """The whole line; ``QUIET`` when the model had nothing to say."""
        ask = self._settle(line)
        self._failures = 0
        if line == QUIET:
            return
        if ask.kind == PROGRESS:
            self._told.append((first_word, _content(line)))
        self._progress_run = self._progress_run + 1 if ask.kind == PROGRESS else 0
        start = max(first_word, self._quiet_from)
        self._quiet_from = start + len(line) / SPEECH_CPS

    def drop(self) -> None:
        """The line came too late: whatever it was about is still untold."""
        ask, self._out = self._out, None
        if ask is not None and ask.kind == PROGRESS:
            for id_ in ask.steps:  # but not worth asking about again straight away
                self._steps[id_].told_at = ask.at
        if ask is not None and ask.kind == HEARD:
            self._heard_due = self._heard_due and len(self._said) > ask.said

    def failed(self, now: float) -> None:
        """The model gave no answer: try later, longer after each failure in a row."""
        self.drop()
        self._failures += 1
        self._hold_until = now + min(MAX_HOLD_SEC, 2.0 ** (self._failures - 1))

    @property
    def mentioned(self) -> bool:
        """Whether a line told of a step yet; before that nothing is "still" going."""
        return bool(self._told)

    @property
    def free_at(self) -> float:
        """When the line being spoken ends."""
        return self._quiet_from

    # -- internals -----------------------------------------------------------
    def _settle(self, line: str) -> Ask:
        ask, self._out = self._out, None
        assert ask is not None
        self.history = [*ask.messages, {"role": "assistant", "content": line}]
        self._said = self._said[ask.said:]
        self._heard_due = bool(self._said)
        self._reply = self._reply[ask.reply_chars:]
        for id_ in ask.steps:
            step = self._steps[id_]
            step.reminders += step.told_at is not None
            step.told_at = ask.at
        for step in self._steps.values():
            if step.ended is not None and step.ended <= ask.at and ask.kind != HEARD:
                # A reply tells what the steps before it came to.
                step.reported, step.told_at = True, step.told_at or ask.at
        return ask

    def _ready_reply(self) -> str:
        """The part of the reply that can be told: whole sentences, or all of it
        once the bot has moved on to a step or finished."""
        text = self._reply
        if not self._over:
            moved_on = any(s.ended is None for s in self._steps.values())
            match = _SENTENCE.match(text + "\n" if moved_on else text)
            text = match.group(0)[:len(text)] if match else ""
        return text if text.strip() else ""

    def _worth_telling(self, now: float) -> tuple[str, ...]:
        silent = now - self._quiet_from
        gap = PROGRESS_GAPS_SEC[min(self._progress_run, len(PROGRESS_GAPS_SEC) - 1)]
        if silent < gap and self.history:
            return ()
        untold = [(i, s) for i, s in self._steps.items() if s.told_at is None]
        for id_, step in untold:
            shown = now - step.since
            if step.ended is None and shown >= (WRITING_SEC if step.writing else RUNNING_SEC):
                return tuple(i for i, _ in untold)
        if len(untold) >= GROUP_STEPS and silent >= max(gap, GROUP_GAP_SEC):
            return tuple(i for i, _ in untold)
        for id_, step in self._steps.items():
            if step.ended is None and step.told_at is not None \
                    and now - step.told_at >= STILL_SEC * 2 ** step.reminders:
                return (id_,)
        return ()

    def _ask(self, kind: str, now: float, steps: tuple[str, ...] = ()) -> Ask:
        parts = [f"<said>\n{plain(text)[:_SAID_CHARS]}\n</said>" for text in self._said]
        lines = [_step_line(s) for i, s in self._steps.items()
                 if not s.reported and (s.ended is not None or i in steps or s.told_at is None)]
        if kind == PROGRESS and lines:
            parts.append("<steps>\n" + "\n".join(lines[-12:]) + "\n</steps>")
        reply = self._ready_reply() if kind == REPLY else ""
        line = None
        if reply:
            line = own_words(reply)
            first = _SENTENCES.match(reply)
            if line is None and not self._opened and first and (line := own_words(first.group(0))):
                reply = first.group(0)
            self._opened = True
        if reply:
            parts.append(f"<reply>\n{plain(reply).strip()}\n</reply>")
        low, high = _REPLY_WORDS
        words = {HEARD: HEARD_WORDS, PROGRESS: PROGRESS_WORDS}.get(
            kind, min(high, max(low, int(len(reply.split()) * _REPLY_SHARE))))
        parts.append(f"SAY: {kind}, {words} words at most" + (", only what <reply> says" if reply else "")
                     + (", and what it asks them or tells them to do must be in it"
                        if reply and (self._over or _ASKS.search(reply)) else ""))
        messages = [*self.history, {"role": "user", "content": "\n".join(parts)}]
        if kind == HEARD:
            self._heard_due = False
        self._out = Ask(kind, messages, now, steps, len(reply), len(self._said), line)
        return self._out


def _content(line: str) -> set[str]:
    """What a line is about, to compare it with an earlier one."""
    words = re.findall(r"[a-z]{4,}", line.lower())
    return {word[:5] for word in words if word not in ("still", "again", "that", "this", "with", "from")}


def own_words(text: str) -> str | None:
    """A short part of the reply as it may be said, if it can be said as written."""
    text = text.strip()
    if not text or len(text.split()) > OWN_WORDS or _NOT_SPEAKABLE.search(text) or plain(text) != text:
        return None
    text = " ".join(re.sub(r"\*\*|(?<!\w)[*_](?=\w)|(?<=[\w.,!?])[*_](?!\w)", "", text).split())
    return re.sub(r":$", ".", text) if re.search(r"\w", text) else None


def spoken_line(kind: str, text: str, mentioned: bool = True) -> str:
    """The model's answer as it may be said, or ``QUIET``.

    A line said before the reply is one sentence. One that runs on is answering
    or explaining, which it can't know yet. ``mentioned`` is
    :attr:`Narrator.mentioned`.
    """
    text = plain(" ".join(text.replace("**", "").replace("`", "").split()))
    if kind == PROGRESS and not mentioned:
        text = re.sub(r"^(?:I'm still|Still)\b", "I'm", text)
    if kind == HEARD and not text.startswith(_HEARD_OPENERS):
        return QUIET
    if kind != REPLY and text:
        text = _FIRST_SENTENCE.match(text).group(0)
        if len(text.split()) > 2 * (HEARD_WORDS if kind == HEARD else PROGRESS_WORDS):
            return QUIET
    return QUIET if not text.strip("-–— .") else text


def plain(text: str) -> str:
    """Without what must never be said aloud: code, links, paths, files, task numbers, commit ids."""
    text = _CODE.sub("the command on screen", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "the link", text)
    text = _FILE.sub("the file", _PATH.sub("the path on screen", text))
    return _unnumbered(text)


def _unnumbered(text: str) -> str:
    text = re.sub(r"\s*\((?:TASK-\d+|[0-9a-f]{7,40})(?:,\s*(?:TASK-\d+|[0-9a-f]{7,40}))*\)", "", text)
    text = re.sub(r"\bTASK-\d+\b", "the task", text)
    return re.sub(r"\b(?=[0-9a-f]*\d)(?=[0-9a-f]*[a-f])[0-9a-f]{7,40}\b", "the commit", text)


def _step_line(step: _Step) -> str:
    if step.error is not None:
        state = f"failed ({step.error.strip()[:120]})" if step.error.strip() else "failed"
    elif step.ended is not None:
        state = "done"
    else:
        state = ("still " if step.told_at is not None else "") + ("writing it" if step.writing else "running")
    return f"- {state}: {describe(step.tool, step.args)}"


def describe(tool: str, args: dict[str, Any]) -> str:
    """A step for the model: the call's name and the start of each argument."""
    out = [tool.rsplit("__", 1)[-1].replace("_", " ")]
    # A call's own description says best what it is for.
    for key in sorted(args, key=lambda k: k not in _TITLES):
        value = args[key]
        if value in (None, "", [], {}):
            continue
        text = " ".join(_unnumbered(str(value)).split())
        limit = _TITLE_CHARS if key in _TITLES else _ARG_CHARS
        out.append(f"{key}={text[:limit]}{'…' if len(text) > limit else ''}")
    return "; ".join(out)[:_STEP_CHARS]
