"""When Narrator speaks and what it is told (TASK-4752).

No I/O and no clock of its own: the caller feeds events and polls with the time,
so a live call and a replay of a saved turn run the same decisions.

One :class:`Ask` is out at a time. One that brings its own ``line`` is said as it
is; otherwise the caller streams the model's answer to it, and :meth:`Narrator.words`
turns that answer into what is said. The caller then asks :meth:`Narrator.wanted`
and calls :meth:`Narrator.spoke`, :meth:`Narrator.drop` or :meth:`Narrator.failed`.

Silence is the fault to avoid: the user always hears something after speaking, and
cues fill the time a bot works. Only a line of the reply may be left out.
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
#: Silence before the next cue. With a new step to tell of, longer after each cue
#: in a row; with nothing new, longer after each remark on the same wait.
NEWS_GAPS_SEC = (2.5, 3.0, 3.5, 4.0, 5.0)
QUIET_GAPS_SEC = (4.0, 5.0, 7.0, 10.0, 14.0, 18.0)
#: The same thing isn't told twice within this long.
REPEAT_SEC = 90.0
#: A cue that took longer than this to come is about something past.
STALE_SEC = 3.0
#: The first words after the user spoke wait this long for the model, no longer.
HEARD_WAIT_SEC = 0.9
#: Said when the model has nothing usable. True whatever is going on.
HEARD_CUES = ("One sec.", "Okay, hang on.", "Right, one moment.", "Hm, give me a second.")
WAIT_CUES = ("Bear with me.", "Still on it.", "One sec.", "Hang on.", "Mm, give me a moment.", "Not there yet.")
#: The same, while a failed step hasn't been told of.
FAILED_CUES = ("Ah, that didn't go through.", "Hm, that one didn't work.", "That one failed.")
#: Lines back whose first word the next one should not start with.
OPENERS_BACK = 3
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
HEARD_WORDS, PROGRESS_WORDS = 10, 12
_REPLY_WORDS = (12, 35)
_REPLY_SHARE = 0.4
#: A part of the reply this short is said in the bot's own words: nothing is
#: faster, and a model given so little to go on makes something up.
OWN_WORDS = 28
_STEP_CHARS = 320
_SAID_CHARS = 1500
_SENTENCE = re.compile(r"(?s).*(?:(?:(?<!\s\d)(?<!\s\d\d)[.!?]|:(?=\n))[\"')\]*`]*(?=\s)|\n\n)")

#: Code, links, paths, lists, headings and tables are for the eye.
_NOT_SPEAKABLE = re.compile(r"`|https?:|\]\(|[\w~.]*/\w+/|\w_\w|\w\.[a-z]{2,4}\b|(?m:^\s*(?:[-*+#|>]|\d+\.)\s)|\|")
#: The first sentence with some substance ("Yes." alone goes with the next one).
_SENTENCES = re.compile(r"(?s).{12,}?(?<!\s\d)(?<!\s\d\d)[.!?][\"')\]*]*(?=\s)")
_ASKS = re.compile(r"\?[\"')*]*(?=\s|$)")
_PATH = re.compile(r"(?<![\w/\\])(?:[A-Za-z]:\\|~?/)[\w.@+-]+(?:[\\/][\w.@+-]*)+(?<![.])")
_FILE = re.compile(r"[\w./@~+-]*\w\.(?:py|tsx?|m?js|json|md|sh|exe|txt|sql|css|html|ya?ml|toml|vrm|zip|log)\b(?!/)(?:\.\w[\w-]*)?")
_CODE = re.compile(r"(?s)```.*?(?:```|\Z)|`[^`\n]* -{1,2}[A-Za-z][^`\n]*`")
#: One sentence, with the "Hm." or "Okay." before it.
_ONE_SENTENCE = re.compile(r"(?s).{12,}?(?:[.!?…](?=\s|$)|$)|.+")
#: What :func:`plain` puts in place of things for the eye; nothing to say by themselves.
_STAND_INS = ("the command on screen", "the link", "the file", "the path on screen", "the task", "the commit")
_WORD = re.compile(r"[^\W\d_]+(?:['’][^\W\d_]+)?")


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

    @property
    def untold_failure(self) -> bool:
        return self.error is not None and not self.reported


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
    _retold: bool = False  # the same, once it really was
    told: int = 0  # characters of the reply that need no more telling
    _progress_run: int = 0  # cues since the last reply or message
    _wait_run: int = 0  # of those, the ones since a step was last new
    _lines: list[tuple[float, str]] = field(default_factory=list)  # what was said, when
    _failures: int = 0  # model calls failed in a row
    _hold_until: float = 0.0  # no model call before this, after a failure
    _quiet_from: float = 0.0  # when the last line was finished aloud

    # -- what happened -----------------------------------------------------
    def feed(self, event: Event, now: float) -> None:
        if isinstance(event, UserSaid):
            if not event.text.strip():
                return
            self._said.append(event.text.strip())
            self._opened = self._retold = False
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
        if self._out is not None:
            return None
        if self._heard_due and not self._ready_reply():
            return self._ask(HEARD, now)
        if self._quiet_from - now > LEAD_SEC:
            return None
        if (reply := self._ready_reply()) and (now >= self._hold_until or self._own_line(reply)[0]):
            return self._ask(REPLY, now)
        if not self._over and self._cue_due(now):
            return self._ask(PROGRESS, now)
        return None

    def words(self, answer: str) -> str | None:
        """The model's ``answer`` to the ask that is out, as it is said.

        ``QUIET`` only for a part of the reply the model says was told already.
        None when a part still to be told got no words: that is a failed call.
        Before the reply, anything unusable or already said becomes a stock cue.
        """
        ask = self._out
        assert ask is not None
        if ask.line is not None:
            return ask.line
        line = spoken_line(ask.kind, answer)
        if ask.kind == REPLY and line == QUIET and not (self._retold and answer.strip() == QUIET):
            return None
        if ask.kind == HEARD and line == QUIET:
            return self._cue(HEARD_CUES)
        if ask.kind == PROGRESS and (line == QUIET or self._repeats(line, ask.at)):
            return self._cue(self._wait_cues(ask.steps))
        return line

    def wanted(self, now: float) -> bool:
        """Whether the line on its way is still true and still the thing to say."""
        ask = self._out
        if ask is None or len(self._said) != ask.said:
            return False  # the user spoke meanwhile
        if ask.kind == HEARD:
            return not self._ready_reply()
        if ask.kind == PROGRESS:
            overtaken = ask.line is None and self._ready_reply()
            return not self._over and not overtaken and now - ask.at <= STALE_SEC
        return True

    def spoke(self, line: str, first_word: float) -> None:
        """The whole line; ``QUIET`` when the model had nothing to say."""
        news = self._out is not None and any(
            (step := self._steps[i]).told_at is None or step.untold_failure for i in self._out.steps)
        ask = self._settle(line)
        if ask.line is None:
            self._failures = 0
        if line == QUIET:
            return
        self._retold = self._retold or ask.kind == REPLY
        self._lines.append((first_word, line))
        self._progress_run = self._progress_run + 1 if ask.kind == PROGRESS else 0
        self._wait_run = self._wait_run + 1 if ask.kind == PROGRESS and not news else 0
        start = max(first_word, self._quiet_from)
        self._quiet_from = start + len(line) / SPEECH_CPS

    def drop(self) -> None:
        """The line came too late: whatever it was about is still untold."""
        ask, self._out = self._out, None
        if ask is not None and ask.kind == HEARD:
            self._heard_due = self._heard_due and len(self._said) > ask.said

    def failed(self, now: float) -> None:
        """The model gave no answer: try later, longer after each failure in a row.

        Until then stock cues and the reply's own sentences keep the silence away.
        """
        heard = self._out is not None and self._out.kind == HEARD
        self.drop()
        self._heard_due = self._heard_due or heard
        self._failures += 1
        self._hold_until = now + min(MAX_HOLD_SEC, 2.0 ** (self._failures - 1))

    @property
    def finished(self) -> bool:
        """Nothing is left to say of what has happened so far."""
        return self._out is None and not self._heard_due and not self._ready_reply()

    def rest(self) -> str:
        """What is still untold of a finished reply, as written, for a model that stays away."""
        text = plain(self._ready_reply()).strip()
        self.told += len(self._reply)
        self._reply, self._heard_due = "", False
        return text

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
        self.told += ask.reply_chars
        for id_ in ask.steps:
            self._steps[id_].told_at = ask.at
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

    def _cue_due(self, now: float) -> bool:
        silent = now - self._quiet_from
        if silent >= QUIET_GAPS_SEC[min(self._wait_run, len(QUIET_GAPS_SEC) - 1)]:
            return True
        return silent >= NEWS_GAPS_SEC[min(self._progress_run, len(NEWS_GAPS_SEC) - 1)] and any(
            step.untold_failure or (
                step.told_at is None and step.ended is None
                and now - step.since >= (WRITING_SEC if step.writing else RUNNING_SEC))
            for step in self._steps.values())

    def _repeats(self, line: str, now: float) -> bool:
        words = _content(line)
        return any(now - at < REPEAT_SEC and len(words & old) >= 0.7 * min(len(words), len(old))
                   for at, said in self._lines if words and (old := _content(said)))

    def _wait_cues(self, steps: tuple[str, ...]) -> tuple[str, ...]:
        """A stock line in place of one about ``steps`` must not hide that one failed."""
        return FAILED_CUES if any(self._steps[i].untold_failure for i in steps) else WAIT_CUES

    def _cue(self, cues: tuple[str, ...]) -> str:
        """The cue not heard for the longest."""
        said = [line for _, line in self._lines]
        return min(cues, key=lambda cue: max((i for i, line in enumerate(said) if line == cue), default=-1))

    def _openers(self) -> list[str]:
        """First words the next line should not have. One "Checking" rules out every -ing."""
        words = [word for _, line in self._lines[-OPENERS_BACK:] if (word := _opener(line))]
        if any(len(word) > 5 and word.endswith("ing") for word in words):
            words.append("any other -ing word")
        return list(dict.fromkeys(words))

    def _own_line(self, reply: str) -> tuple[str | None, str]:
        """The bot's own words to say now, if they will do, and the part of the reply they cover."""
        failing = self._failures > 0  # then own words beat waiting for the model
        line, first = own_words(reply), _SENTENCES.match(reply)
        if line is None and first and (failing or not self._opened) and (line := own_words(first.group(0))):
            reply = first.group(0)
        if line and self._opened and not failing and _opener(line) in self._openers():
            line = None  # "I'll check. I'll compare. I'll measure." is retold instead
        return line, reply

    def _ask(self, kind: str, now: float) -> Ask:
        parts = [f"<said>\n{plain(text)[:_SAID_CHARS]}\n</said>" for text in self._said]
        steps: tuple[str, ...] = ()
        if kind == PROGRESS:
            steps = tuple(i for i, s in self._steps.items() if not s.reported)[-12:]
            lines = [_step_line(self._steps[i], now) for i in steps]
            parts.append("<steps>\n" + "\n".join(lines or ["- no step now, you are thinking"]) + "\n</steps>")
        reply = self._ready_reply() if kind == REPLY else ""
        line = None
        if reply:
            line, reply = self._own_line(reply)
            self._opened = True
        elif now < self._hold_until:
            line = self._cue(HEARD_CUES if kind == HEARD else self._wait_cues(steps))
        if reply:
            parts.append(f"<reply>\n{plain(reply).strip()}\n</reply>")
        low, high = _REPLY_WORDS
        words = {HEARD: HEARD_WORDS, PROGRESS: PROGRESS_WORDS}.get(
            kind, min(high, max(low, int(len(reply.split()) * _REPLY_SHARE))))
        openers = self._openers()
        parts.append(f"SAY: {kind}, {words} words at most" + (", only what <reply> says" if reply else "")
                     + (", and what it asks them or tells them to do must be in it"
                        if reply and (self._over or _ASKS.search(reply)) else "")
                     + (". Don't start with " + ", ".join(openers) if openers else ""))
        messages = [*self.history, {"role": "user", "content": "\n".join(parts)}]
        if kind == HEARD:
            self._heard_due = False
        self._out = Ask(kind, messages, now, steps, len(reply), len(self._said), line)
        return self._out


def _opener(line: str) -> str:
    match = _WORD.search(line)
    return match.group(0).replace("’", "'").capitalize() if match else ""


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


def spoken_line(kind: str, text: str) -> str:
    """The model's answer as it may be said, or ``QUIET``. Before the reply, one sentence."""
    text = plain(" ".join(text.replace("**", "").replace("`", "").split()))
    if re.fullmatch(r'["“][^"“”]*["”]?', text):  # quoted like an example, sometimes only in front
        text = text.strip('"“”')
    if kind != REPLY and text:
        text = _ONE_SENTENCE.match(text).group(0)
    return text if _WORD.search(text) and text.strip(" .").lower() not in _STAND_INS else QUIET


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


def _step_line(step: _Step, now: float) -> str:
    if step.error is not None:
        state = "failed"  # not why: error text is for the eye, and gets read out
    elif step.ended is not None:
        state = "over"
    else:
        open_for = now - step.since
        state = ("writing it" if step.writing else "running") + (
            ", over a minute now" if open_for > 60 else ", a while now" if open_for > 15 else "")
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
