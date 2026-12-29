"""When Narrator speaks and what it is told (TASK-4752).

No I/O and no clock of its own: the caller feeds events and polls with the time,
so a live call and a replay of a saved turn run the same decisions.

One :class:`Ask` is out at a time. One that brings its own ``line`` is said as it
is; otherwise the caller streams the model's answer to it, and :meth:`Narrator.words`
turns that answer into what is said. The caller then asks :meth:`Narrator.wanted`
and calls :meth:`Narrator.spoke`, :meth:`Narrator.drop` or :meth:`Narrator.failed`.

Narrator is somebody reading the chat along with the user, never the bot. It puts what
the bot writes in its own words; the bot's words are read out only while the model fails,
and then said to be the bot's. Until the bot does or writes something there is nothing to
tell, so a silence gets only a short stock line.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from agent_bridge.secret_scrub import MASK, scrub_log, scrub_text

from .events import Event, TextDelta, TurnEnded, UserSaid
from .steps import MAX_STEPS, Step, follow, lines, unnumbered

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
#: The bot gets this long to start writing after the user spoke, before a stock line.
HEARD_WAIT_SEC = 2.0
#: Stock lines, true whatever is going on. ``{bot}`` is the bot's name.
HEARD_CUES = ("One sec.", "Just a moment.", "One moment.")
WAIT_CUES = ("{bot} is still on it.", "Nothing new yet.", "{bot} is still working.", "Still going.",
             "Nothing more from {bot} yet.")
#: The same, while a failed step hasn't been told of.
FAILED_CUES = ("One of {bot}'s steps failed.", "That step didn't work.", "That one failed.")
#: Lines back whose first word the next one should not start with.
OPENERS_BACK = 3
#: Ask for the next line this long before the last one has been said.
LEAD_SEC = 1.2
#: Longest pause after a failed model call.
MAX_HOLD_SEC = 16.0
#: Characters of ordinary speech in a second.
SPEECH_CPS = 15.0

#: Words a line may have.
PROGRESS_WORDS = 14
#: While the model fails, a part of the reply this short is read out.
OWN_WORDS = 28
_SAID_CHARS = 1500
#: One turn's conversation with the model may grow to this; then its oldest half goes.
HISTORY_CHARS = 45_000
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
    bot: str = "The bot"  # its name, as the user knows it
    history: list[dict[str, str]] = field(default_factory=list)
    _said: list[str] = field(default_factory=list)
    _reply: str = ""
    _steps: dict[str, Step] = field(default_factory=dict)
    _over: bool = False
    _out: Ask | None = None
    _heard_due: bool = False
    _heard_at: float = 0.0
    _retold: bool = False  # some of the reply to the last message was said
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
            self._retold = self._over = False
            self._heard_due, self._heard_at = True, now
            self._quiet_from = min(self._quiet_from, now)  # the user talks: we stop
        elif isinstance(event, TextDelta):
            self._reply += event.text
        elif isinstance(event, TurnEnded):
            self._over = True
        else:
            follow(self._steps, event, now)

    # -- what to say now ---------------------------------------------------
    def poll(self, now: float) -> Ask | None:
        """The next line, or what to ask the model for it, if one is due at ``now``."""
        if self._out is not None:
            return None
        if self._heard_due and not self._ready_reply():
            waited = now - self._heard_at >= HEARD_WAIT_SEC
            return self._ask(HEARD, now) if waited and not self._over else None
        if self._quiet_from - now > LEAD_SEC:
            return None
        if (reply := self._ready_reply()) and (now >= self._hold_until or self._own_part(reply)[0]):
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
        self._out = None

    def failed(self, now: float) -> None:
        """The model gave no answer: try later, longer after each failure in a row.

        Until then stock cues and the reply's own sentences keep the silence away.
        """
        self.drop()
        self._failures += 1
        self._hold_until = now + min(MAX_HOLD_SEC, 2.0 ** (self._failures - 1))

    @property
    def finished(self) -> bool:
        """Nothing is left to say of what has happened so far."""
        return self._out is None and not self._ready_reply()

    def rest(self) -> str:
        """What is still untold of a finished reply, as written, for a model that stays away."""
        text = plain(self._ready_reply()).strip()
        self.told += len(self._reply)
        self._reply, self._heard_due = "", False
        return text and self._quoted(text)

    @property
    def free_at(self) -> float:
        """When the line being spoken ends."""
        return self._quiet_from

    # -- internals -----------------------------------------------------------
    def _settle(self, line: str) -> Ask:
        ask, self._out = self._out, None
        assert ask is not None
        if ask.line is not None and ask.kind != REPLY:  # a stock line told nothing of what is new
            self._heard_due = len(self._said) > ask.said
            for id_ in ask.steps:
                step = self._steps[id_]
                step.told_at, step.reported = ask.at, step.reported or step.error is not None
            return ask
        self.history = [*ask.messages, {"role": "assistant", "content": line}]
        sizes = [len(message["content"]) for message in self.history]
        if sum(sizes) > HISTORY_CHARS:
            self.history = self.history[oldest_kept(sizes, HISTORY_CHARS // 2):]
            while self.history and self.history[0]["role"] != "user":
                self.history.pop(0)
        self._said = self._said[ask.said:]
        self._heard_due = bool(self._said)
        self._reply = self._reply[ask.reply_chars:]
        self.told += ask.reply_chars
        for id_ in ask.steps:
            self._steps[id_].told_at = ask.at
        for step in self._steps.values():
            if step.ended is not None and step.ended <= ask.at:
                # A reply tells what the steps before it came to.
                step.reported, step.told_at = True, step.told_at or ask.at
        return ask

    def _quoted(self, line: str) -> str:
        return f"{self.bot} says: {line}"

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
        cues = tuple(cue.format(bot=self.bot) for cue in cues)
        said = [line for _, line in self._lines]
        return min(cues, key=lambda cue: max((i for i, line in enumerate(said) if line == cue), default=-1))

    def _openers(self) -> list[str]:
        """First words the next line should not have. One "Checking" rules out every -ing."""
        words = [word for _, line in self._lines[-OPENERS_BACK:] if (word := _opener(line))]
        if any(len(word) > 5 and word.endswith("ing") for word in words):
            words.append("any other -ing word")
        return list(dict.fromkeys(words))

    def _own_part(self, reply: str) -> tuple[str | None, str]:
        """The start of ``reply`` that can be read out as written, and the part it covers."""
        first = _SENTENCES.match(reply)
        if (line := own_words(reply)) is None and first and (line := own_words(first.group(0))):
            reply = first.group(0)
        return line, reply

    def _ask(self, kind: str, now: float) -> Ask:
        held = now < self._hold_until  # the model just failed
        steps: tuple[str, ...] = ()
        reply = self._ready_reply() if kind == REPLY else ""
        line = None
        if kind == HEARD:
            line, self._heard_due = self._cue(HEARD_CUES), False
        elif kind == PROGRESS:
            steps = tuple(i for i, s in self._steps.items() if not s.reported)[-MAX_STEPS:]
            if held or not steps:
                line = self._cue(self._wait_cues(steps))
        elif held:
            line, reply = self._own_part(reply)
            line = line and self._quoted(line)
        content = self._told(kind, steps, reply, now)
        messages = [*self.history, {"role": "user", "content": content}]
        self._out = Ask(kind, messages, now, steps, len(reply), len(self._said), line)
        return self._out

    def _told(self, kind: str, steps: tuple[str, ...], reply: str, now: float) -> str:
        """What is new, and what to say of it."""
        parts = [f"<said>\n{plain(scrub_text(text))[:_SAID_CHARS]}\n</said>" for text in self._said]
        openers = self._openers()
        if kind == REPLY:
            parts.append(f"<reply>\n{plain(reply).strip()}\n</reply>")
            say = f"SAY: reply, {reply_words(reply)} words at most, only what <reply> says"
            if not self._retold:  # who is talking comes first, whatever the last lines began with
                say += f", crediting {self.bot} by name"
                openers = [word for word in openers if word.split("'")[0] != _opener(self.bot)]
            if self._over or _ASKS.search(reply):
                say += ", and what it asks them or tells them to do must be in it"
        else:
            parts.append("<steps>\n" + "\n".join(lines((self._steps[i] for i in steps), now)) + "\n</steps>")
            say = f"SAY: {kind}, {PROGRESS_WORDS} words at most"
        parts.append(say + (". Don't start with " + ", ".join(openers) if openers else ""))
        return "\n".join(parts)


def oldest_kept(sizes: list[int], keep: int) -> int:
    """Where to start so that no more than ``keep`` is left; the last one always is."""
    total, begin = 0, len(sizes)
    while begin and (total + sizes[begin - 1] <= keep or begin == len(sizes)):
        begin -= 1
        total += sizes[begin]
    return begin


def reply_words(reply: str) -> int:
    """Words a part of the reply may take: no more than it has when it is short, all its points when it is long."""
    count = len(reply.split())
    return max(min(count + 6, 22), min(80, int(count * 0.35)))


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
    """Without what must never be said aloud: secrets, code, links, paths, files, task numbers, commit ids."""
    text = scrub_log(text).replace(MASK, "something private")
    text = _CODE.sub("the command on screen", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", "the link", text)
    text = _FILE.sub("the file", _PATH.sub(_spoken_path, text))
    return unnumbered(text)


def _spoken_path(match: re.Match[str]) -> str:
    """"/usr/lib" is easily said; anything longer or odder is for the eye."""
    names = match.group(0).strip("/").split("/")
    return " ".join(names) if len(names) <= 2 and all(name.isalpha() for name in names) else "the path on screen"
