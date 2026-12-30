"""When Narrator speaks and what it is told (TASK-4752).

No I/O and no clock of its own: the caller feeds events and polls with the time,
so a live call and a replay of a saved turn run the same decisions.

One :class:`Ask` is out at a time. One that brings its own ``line`` is said as it
is; otherwise the caller streams the model's answer to it, and :meth:`Narrator.words`
turns that answer into what is said. The caller then asks :meth:`Narrator.wanted`
and calls :meth:`Narrator.spoke`, :meth:`Narrator.drop` or :meth:`Narrator.failed`.

Narrator is somebody reading the chat along with the user, never the bot. It puts what
the bot writes in its own words; the bot's words are read out only while the model fails,
and then said to be the bot's.

It never works through a backlog: a line covers everything untold at once. An answer gets
a short line when it begins, one more whenever the bot goes back to work, and one closing
line when it is finished. In between it says what the bot is doing. With nothing true and
new to say it stays quiet; only the wait before the bot's first sign of life gets a stock line.
"""
from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import dataclass, field

from agent_bridge.secret_scrub import MASK, scrub_log, scrub_text

from .events import Event, StepEnded, TextDelta, TurnEnded, UserSaid
from .steps import MAX_STEPS, Step, describe, follow, lines, unnumbered

HEARD, PROGRESS, REPLY = "heard", "progress", "reply"
QUIET = "-"

#: Seconds a step must be on screen before it is worth a line.
WRITING_SEC = 1.0
RUNNING_SEC = 2.0
#: Silence before a line about a step, longer after each such line in a row.
STEP_GAPS_SEC = (2.0, 2.5, 3.0, 4.0, 5.0)
#: After this long, steps too quick for a line of their own are worth one together.
QUICK_STEPS_GAP_SEC = 4.0
#: The model is asked about the steps no more often than this.
STEP_ASK_SEC = 2.5
#: Once an answer has begun, more of it waits until the bot stops writing, or Narrator was silent this long.
ANSWER_GAP_SEC = 3.0
#: The same thing isn't told twice within this long.
REPEAT_SEC = 90.0
#: A cue that took longer than this to come is about something past.
STALE_SEC = 3.0
#: The bot gets this long to start writing after the user spoke, before a stock line.
HEARD_WAIT_SEC = 1.5
#: Stock lines, true whatever is going on.
HEARD_CUES = ("One sec.", "Just a moment.", "One moment.")
#: For a failed step the model had no words for. ``{bot}`` is the bot's name.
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
PROGRESS_WORDS = 12
#: The closing line stops at the end of a sentence before it gets longer than this.
CLOSING_WORDS = 30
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
    steps: dict[str, str] = field(default_factory=dict)  # each step it is about, as it was described
    reply_chars: int = 0
    said: int = 0
    line: str | None = None  # the words themselves, no model needed


@dataclass
class Narrator:
    bot: str = "The bot"  # its name, as the user knows it
    pronoun: str = "they"
    listener: str = ""  # the user's name, which the bot's words may hold
    named: bool = False  # the user has heard the name, so from here it is the pronoun
    may_be_told: bool = False  # the first of the reply may be in the chat as told already
    history: list[dict[str, str]] = field(default_factory=list)
    _said: list[str] = field(default_factory=list)
    _asks_again: bool = False  # they said much the same earlier in the chat
    _reply: str = ""
    _steps: dict[str, Step] = field(default_factory=dict)
    _over: bool = False
    _moved_on: bool = False  # the bot went on to a step after what it wrote last
    _out: Ask | None = None
    _heard_due: bool = False
    _heard_at: float = 0.0
    _retold: bool = False  # some of the reply to the last message was said
    told: int = 0  # characters of the reply that need no more telling
    _progress_run: int = 0  # lines about steps since the last reply or message
    _steps_asked: float = float("-inf")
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
            self._asks_again = self._said_before(event.text)
            self._retold = self._over = self._moved_on = False
            self._heard_due, self._heard_at = True, now
            self._quiet_from = min(self._quiet_from, now)  # the user talks: we stop
        elif isinstance(event, TextDelta):
            self._reply += event.text
            if event.text.strip():
                self._moved_on = False
        elif isinstance(event, TurnEnded):
            self._over = True
        elif follow(self._steps, event, now) and not isinstance(event, StepEnded):
            self._moved_on = True

    # -- what to say now ---------------------------------------------------
    def poll(self, now: float) -> Ask | None:
        """The next line, or what to ask the model for it, if one is due at ``now``."""
        if self._out is not None:
            return None
        free = self._quiet_from - now <= LEAD_SEC
        if free and self._reply_due(now) and (
                now >= self._hold_until or self._own_part(self._ready_reply())[0]):
            return self._ask(REPLY, now)
        if self._over:
            return None
        if free and self._steps_due(now) and (now >= self._hold_until or self._failed_steps()):
            return self._ask(PROGRESS, now)
        if (self._heard_due and now - self._heard_at >= HEARD_WAIT_SEC
                and not self._ready_reply() and not self._news()):
            return self._ask(HEARD, now)
        return None

    def words(self, answer: str) -> str | None:
        """The model's ``answer`` to the ask that is out, as it is said.

        ``QUIET`` when the model says there is nothing left to tell, or it only has
        something about a step that was said already. None when a part of the reply
        still to be told got no words: that is a failed call.
        """
        ask = self._out
        assert ask is not None
        if ask.line is not None:
            return ask.line
        whole = ask.kind == REPLY and _ASKS.search(self._reply[:ask.reply_chars])  # a question always comes across
        closing = ask.kind == REPLY and self._over
        line = spoken_line(answer, one_sentence=not whole and not closing)
        if closing and not whole:
            line = _short(line, CLOSING_WORDS)
        if ask.kind == REPLY and line == QUIET and not ((self._retold or self.may_be_told) and answer.strip() == QUIET):
            return None
        if ask.kind == PROGRESS and (line == QUIET or self._repeats(line, ask.at)):
            return self._cue(FAILED_CUES) if self._failed_steps() else QUIET
        return line

    def wanted(self, now: float) -> bool:
        """Whether the line on its way is still true and still the thing to say."""
        ask = self._out
        if ask is None or len(self._said) != ask.said:
            return False  # the user spoke meanwhile
        if ask.kind == HEARD:
            return not self._ready_reply()
        if ask.kind == PROGRESS:
            return not self._over and not self._reply_due(now) and now - ask.at <= STALE_SEC
        return True

    def spoke(self, line: str, first_word: float) -> None:
        """The whole line; ``QUIET`` when the model had nothing to say."""
        ask = self._settle(line)
        if ask.line is None:
            self._failures = 0
        if line == QUIET:
            return
        self._retold = self._retold or ask.kind == REPLY
        self._lines.append((first_word, line))
        self._progress_run = self._progress_run + 1 if ask.kind == PROGRESS else 0
        self.named = self.named or ask.kind != HEARD
        start = max(first_word, self._quiet_from)
        self._quiet_from = start + len(line) / SPEECH_CPS

    def drop(self) -> None:
        """The line came too late: whatever it was about is still untold."""
        self._out = None

    def failed(self, now: float) -> None:
        """The model gave no answer: try later, longer after each failure in a row.

        Until then the reply's own sentences keep the silence away.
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
                self._steps[id_].reported = True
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
        for id_, described in ask.steps.items():
            self._steps[id_].told_as = described
        for step in self._steps.values():
            if step.ended is not None and step.ended <= ask.at:
                step.reported = True  # a reply tells what the steps before it came to
        return ask

    def _quoted(self, line: str) -> str:
        return f"{self.bot} says: {line}"

    def _ready_reply(self) -> str:
        """The part of the reply that can be told: whole sentences, or all of it
        once the bot has moved on to a step or finished."""
        text = self._reply
        if not self._over:
            match = _SENTENCE.match(text + "\n" if self._moved_on else text)
            text = match.group(0)[:len(text)] if match else ""
        return text if text.strip() else ""

    def _reply_due(self, now: float) -> bool:
        """The start of an answer at once; the rest in one go, not in the pieces it is written in."""
        return bool(self._ready_reply()) and (
            not self._retold or self._over or self._moved_on or now - self._quiet_from >= ANSWER_GAP_SEC)

    def _news(self) -> list[Step]:
        """Steps there is something to say about that wasn't said: a call being written says more as it grows."""
        return [step for step in self._steps.values() if step.untold_failure or not step.reported and (
            step.told_as is None or step.ended is None and step.told_as != describe(step.tool, step.args))]

    def _failed_steps(self) -> dict[str, Step]:
        return {i: step for i, step in self._steps.items() if step.untold_failure}

    def _steps_due(self, now: float) -> bool:
        silent = now - self._quiet_from
        if now - self._steps_asked < STEP_ASK_SEC or not (news := self._news()):
            return False
        if silent >= QUICK_STEPS_GAP_SEC and any(now - step.since >= QUICK_STEPS_GAP_SEC for step in news):
            return True
        return silent >= STEP_GAPS_SEC[min(self._progress_run, len(STEP_GAPS_SEC) - 1)] and any(
            step.untold_failure or step.ended is None
            and now - step.since >= (WRITING_SEC if step.writing else RUNNING_SEC) for step in news)

    def _repeats(self, line: str, now: float) -> bool:
        words = _content(line)
        return any(now - at < REPEAT_SEC and len(words & old) >= 0.7 * min(len(words), len(old))
                   for at, said in self._lines if words and (old := _content(said)))

    def _said_before(self, text: str) -> bool:
        """The same question again: the chat has its answer, but they want to hear it now."""
        words = _content(text)
        earlier = [said for message in self.history if message["role"] == "user"
                   for said in _USER_WORDS.findall(message["content"])]
        return len(words) >= 3 and any(len(words & _content(said)) >= 0.7 * len(words) for said in earlier)

    def _cue(self, cues: tuple[str, ...]) -> str:
        """The cue not heard for the longest."""
        cues = tuple(cue.format(bot=self.bot) for cue in cues)
        said = [line for _, line in self._lines]
        return min(cues, key=lambda cue: max((i for i, line in enumerate(said) if line == cue), default=-1))

    def _reply_words(self, reply: str) -> int:
        """Words the next line about the reply may take: a few while there is more to
        come, and for the whole rest once it is finished."""
        count = len(reply.split())
        if not self._over:
            return max(min(count + 4, 12), min(20, 10 + count // 12))
        words = max(min(count + 4, 14), min(24, int(count * 0.3)))
        return words + 6 if count > 80 and _ASKS.search(reply) else words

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
        steps: dict[str, str] = {}
        reply = self._ready_reply() if kind == REPLY else ""
        line = None
        if kind == HEARD:
            line, self._heard_due = self._cue(HEARD_CUES), False
        elif kind == PROGRESS:
            self._steps_asked = now
            open_ = {i: step for i, step in self._steps.items() if not step.reported}
            if held:
                line, open_ = self._cue(FAILED_CUES), self._failed_steps()
            elif not self._failed_steps():  # what it does now matters most
                open_ = {i: step for i, step in open_.items() if step.ended is None} or open_
            steps = {i: describe(step.tool, step.args) for i, step in list(open_.items())[-MAX_STEPS:]}
        elif held:
            line, reply = self._own_part(reply)
            line = line and self._quoted(line)
        content = self._told(kind, steps, reply, now)
        messages = [*self.history, {"role": "user", "content": content}]
        self._out = Ask(kind, messages, now, steps, len(reply), len(self._said), line)
        return self._out

    def _told(self, kind: str, steps: Iterable[str], reply: str, now: float) -> str:
        """What is new, and what to say of it."""
        parts = [f"<said>\n{plain(scrub_text(text))[:_SAID_CHARS]}\n</said>" for text in self._said]
        # "He" may begin every line; the name only the one time it is said.
        openers = [word for word in self._openers()
                   if word.split("'")[0] not in (self.pronoun.capitalize(), "" if self.named else _opener(self.bot))]
        if self.named:
            openers = list(dict.fromkeys([_opener(self.bot), *openers]))
        if kind == REPLY:
            parts.append(f"<reply>\n{plain(reply).strip()}\n</reply>")
            say = f"SAY: {'closing' if self._over else 'reply'}, {_length(self._reply_words(reply))}"
            if self.may_be_told:
                heard = "\n".join(m["content"] for m in self.history if m["content"].startswith("[Narrator]"))
                parts.append(f"<heard>\n{heard[-_SAID_CHARS:]}\n</heard>")
                asks = "It asks them something. If <heard> does not ask that, say the question.\n" if _ASKS.search(reply) else ""
                say = ("First check <reply> against <heard>, which is what you told them already.\n" + asks
                       + "If <heard> has all that matters" + (", the question too" if asks else "")
                       + ", the whole answer is -\nOtherwise " + say + ", with only what <heard> does not have")
            elif self._over or _ASKS.search(reply):
                say += ", and what it asks them or tells them to do must be in it"
        else:
            told = "\n".join(lines((self._steps[i] for i in steps), now))
            if self.listener:  # a title it would repeat word for word
                told = re.sub(rf"\b{re.escape(self.listener)}\b", "the listener", told)
            parts.append(f"<steps>\n{told}\n</steps>")
            say = f"SAY: {kind}, {_length(PROGRESS_WORDS)}"
        say += (f". {self.bot} is \"{self.pronoun}\" now, not \"{self.bot}\"" if self.named else
                f". \"{self.bot}\" once, then \"{self.pronoun}\"")
        if kind == REPLY and self._said and not self.may_be_told:
            say += f". They know what they said: begin with what {self.bot} answers, not with <said>"
        if kind == REPLY and self._asks_again and not self.may_be_told:
            say += (". They ask this again, so the answer is told in full again, its names and numbers too, "
                    "never \"the same\" or \"unchanged\"")
        if kind == REPLY and self._lines and not self._said:
            say += f". You just said \"{self._lines[-1][1]}\": nothing of that again"
        if self.listener and re.search(rf"\b(?:{re.escape(self.listener)}|the listener)\b", "\n".join(parts)):
            say += f". {self.listener} is who you talk to: say \"you\" and \"your\", never \"{self.listener}\" or \"the listener\""
        if re.search(r"(?i)\bnarrat", "\n".join(parts)):  # it takes that for itself
            say += ". The narrator they mean is \"the narrator\", never \"I\", \"me\" or \"my\""
        parts.append(say + (". Don't start with " + ", ".join(openers) if openers else ""))
        return "\n".join(parts)


def oldest_kept(sizes: list[int], keep: int) -> int:
    """Where to start so that no more than ``keep`` is left; the last one always is."""
    total, begin = 0, len(sizes)
    while begin and (total + sizes[begin - 1] <= keep or begin == len(sizes)):
        begin -= 1
        total += sizes[begin]
    return begin


def _length(words: int) -> str:
    """A model keeps to a number of sentences better than to a number of words."""
    return f"{'one short sentence' if words <= 24 else 'two short sentences'}, {words} words at most"


def _short(line: str, words: int) -> str:
    """The first sentences of ``line`` that fit in ``words``, one at least."""
    kept = ""
    for sentence in _ONE_SENTENCE.findall(line):
        if kept and len((kept + sentence).split()) > words:
            break
        kept += sentence
    return kept.strip()


def _opener(line: str) -> str:
    match = _WORD.search(line)
    return match.group(0).replace("’", "'").capitalize() if match else ""


#: What the user said, in the chat so far or in what was new for an earlier line.
_USER_WORDS = re.compile(r"(?:\A\[User\] |^<said>\n)(.*?)(?=\n</said>|\Z)", re.S | re.M)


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


def spoken_line(text: str, *, one_sentence: bool) -> str:
    """The model's answer as it may be said, or ``QUIET``. While there is more to come, one sentence."""
    text = plain(" ".join(text.replace("**", "").replace("`", "").split()))
    text = re.sub(r"^[-–—] (?=\w)", "", text)
    if re.fullmatch(r'["“][^"“”]*["”]?', text):  # quoted like an example, sometimes only in front
        text = text.strip('"“”')
    if one_sentence and text:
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
