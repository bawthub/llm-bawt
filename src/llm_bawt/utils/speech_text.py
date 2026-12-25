"""Turn reply text into speech text: drop emotes and markdown, whole or while streaming."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


def strip_emotes(text: str) -> str:
    """Strip roleplay emotes/actions from text for TTS output.

    RP-tuned models often include *action* text despite prompt instructions.
    This function removes them for clean TTS output.

    Patterns removed:
    - *action text* (asterisk-wrapped actions)
    - ::action:: (colon-wrapped actions)
    - (action) when on its own line or at sentence boundaries
    - Multiple consecutive whitespace normalized

    Args:
        text: The raw LLM response text

    Returns:
        Clean text suitable for TTS
    """
    if not text:
        return text
    for stage in _EMOTE_STAGES:
        text = stage.pattern.sub('', text)
    return _normalize_emote_whitespace(text)


def _normalize_emote_whitespace(text: str) -> str:
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ---------------------------------------------------------------------------
# Emote patterns. ``strip_emotes`` (complete text) and ``StreamingEmoteFilter``
# (incremental text) both apply exactly these stages in this order, so the
# streamed result always concatenates to ``strip_emotes`` of the full text.
#
# Each stage pairs its regex with a ``pending`` function that returns the
# earliest index whose match decision still depends on text that has not
# arrived yet (``len(text)`` when everything seen so far is decided).
# ---------------------------------------------------------------------------

# *smiles warmly*, *pauses* — single-line, not part of ** runs.
_EMOTE_STAR_RE = re.compile(r'(?<!\*)\*(?=\S)[^*\r\n]*\S\*(?!\*)')
# ::waves:: — single-line, opener at start or after whitespace (spares std::vector).
_EMOTE_COLON_RE = re.compile(r'(?<!\S)::(?=\S)[^:\r\n]*\S::')
# A line holding only "(action)". ``\s`` and ``[^)]`` can cross newlines.
_EMOTE_PAREN_LINE_RE = re.compile(r'^\s*\([^)]+\)\s*$', re.MULTILINE)

_STAR_STOP_RE = re.compile(r'[*\r\n]')
_COLON_STOP_RE = re.compile(r'[:\r\n]')
_NON_SPACE_RE = re.compile(r'\S')


def _pending_star(text: str) -> int:
    k = 0
    while (i := text.find('*', k)) != -1:
        if text[i + 1:i + 2].isspace():
            k = i + 1  # a list bullet or a times sign: ``\*(?=\S)`` never opens here
            continue
        # A match from i ends at the next '*' and then looks one char past it;
        # a line break or another char settles it sooner.
        stop = _STAR_STOP_RE.search(text, i + 1)
        if stop is None or (text[stop.start()] == '*' and stop.start() + 1 >= len(text)):
            return i
        m = _EMOTE_STAR_RE.match(text, i)
        k = m.end() if m else i + 1
    return len(text)


def _pending_colon(text: str) -> int:
    k = 0
    while (i := text.find('::', k)) != -1:
        if i > 0 and not text[i - 1].isspace():
            k = i + 1  # (?<!\S) fails whatever follows
            continue
        # A match from i reads to the first ':' after the opener plus the two
        # chars after it (``\S::`` may end on that colon or just before it).
        stop = _COLON_STOP_RE.search(text, i + 2)
        if stop is None or (text[stop.start()] == ':' and stop.start() + 2 >= len(text)):
            return i
        m = _EMOTE_COLON_RE.match(text, i)
        k = m.end() if m else i + 1
    # A trailing ':' that could still become an opener.
    n = len(text)
    if n > k and text.endswith(':') and (n == 1 or text[-2].isspace()):
        return n - 1
    return n


def _next_line_start(text: str, pos: int) -> int:
    if pos == 0 or text[pos - 1] == '\n':
        return pos
    nl = text.find('\n', pos)
    return -1 if nl == -1 else nl + 1


def _pending_paren(text: str) -> int:
    n = len(text)
    p = 0
    while 0 <= p < n:
        q = _NON_SPACE_RE.search(text, p)
        if q is None:
            return p  # only whitespace so far; a '(' may follow
        if text[q.start()] == '(':
            close = text.find(')', q.start() + 1)
            if close == -1:
                return p
            # ``\s*$`` after ')' is settled by the next non-space char.
            if _NON_SPACE_RE.search(text, close + 1) is None:
                return p
            m = _EMOTE_PAREN_LINE_RE.match(text, p)
            if m:
                p = _next_line_start(text, m.end())
                continue
        p = _next_line_start(text, p + 1)
    return n


@dataclass(frozen=True)
class _EmoteStage:
    pattern: re.Pattern
    pending: Any  # Callable[[str], int]


_EMOTE_STAGES = (
    _EmoteStage(_EMOTE_STAR_RE, _pending_star),
    _EmoteStage(_EMOTE_COLON_RE, _pending_colon),
    _EmoteStage(_EMOTE_PAREN_LINE_RE, _pending_paren),
)


def _strip_emotes_settled(text: str) -> str:
    """``strip_emotes`` of the part of ``text`` that later text cannot change.

    Each stage strips only up to its first undecided position (with trailing
    whitespace held back, since ``\\s*$`` and normalization depend on what
    follows), and the next stage sees that settled output as its own
    still-growing input. The result is always a prefix of ``strip_emotes`` of
    any continuation of ``text``.
    """
    for stage in _EMOTE_STAGES:
        settled = text[: stage.pending(text)].rstrip()
        text = stage.pattern.sub('', settled)
    return _normalize_emote_whitespace(text)


_LIST_ITEM_LINE_RE = re.compile(r'^([ \t]*(?:[-*+]|\d+[.)])[ \t]+\S.*?)[ \t]*$', re.MULTILINE)
# Already ends in punctuation (inside any closing quote, bracket or emphasis),
# or in a single-star emote that is about to be deleted.
_ITEM_ENDED_RE = re.compile(r'[.!?:;,\u2026]["\')\]*_~`\u201d\u2019]*$|(?<!\*)\*$')


def _end_list_items(text: str) -> str:
    """End each list item as its own sentence (TASK-3833).

    Speech engines split on any whitespace, so a line break alone runs
    consecutive items together with no pause.
    """
    return _LIST_ITEM_LINE_RE.sub(
        lambda m: m[1] if _ITEM_ENDED_RE.search(m[1]) else f"{m[1]}.", text
    )


# A fenced block, from its opening ``` or ~~~ line to its own closing line, or
# to the end while it is still open (``closed`` unset).
_FENCED_BLOCK_RE = re.compile(
    r'^[ \t]*(?P<fence>`{3,}(?=[^`\n]*$)|~{3,})[^\n]*(?:\n|\Z)'
    r'(?:.*?^[ \t]*(?P=fence)[`~]*(?P<closed>)[ \t]*$|.*\Z)',
    re.MULTILINE | re.DOTALL,
)


def _in_open_fence(text: str) -> bool:
    """Whether ``text`` ends inside a fenced block."""
    return any(m['closed'] is None for m in _FENCED_BLOCK_RE.finditer(text))


def scrub_for_tts(text: str) -> str:
    """Scrub a COMPLETE assistant response into clean, speakable text for TTS.

    This is the single source of truth for TTS-safe text. It removes Markdown
    structure that reads terribly aloud (headers, emphasis markers, code fences,
    link/image URLs, list bullets, blockquote/table punctuation) and then applies
    ``strip_emotes`` for the roleplay-emote + whitespace-normalization pass.

    Markdown cannot be scrubbed reliably mid-stream (fences/links/tables span
    token boundaries), so this MUST run on the finalized full response — never
    per-chunk.

    Args:
        text: The full, finalized LLM response text.

    Returns:
        Plain text suitable for speech synthesis.
    """
    if not text:
        return text

    # NOTE: leading-indent anchors use ``[ \t]`` (never ``\s``) — ``\s`` matches
    # newlines and would swallow the blank lines that separate blocks.

    # Fenced blocks (code, html-card demos, diagrams) are visual payloads:
    # drop each whole block, body included. An unclosed fence drops to the
    # end. The prose around a block carries what should be heard (TASK-3557).
    text = _FENCED_BLOCK_RE.sub('', text)

    # Images: ![alt](url) -> alt text (URL is unspeakable).
    text = re.sub(r'!\[([^\]]*)\]\([^)]*\)', r'\1', text)
    # Links: [text](url) -> text.
    text = re.sub(r'\[([^\]]*)\]\([^)]*\)', r'\1', text)

    # Inline code: strip the backticks, keep the token.
    text = re.sub(r'`+([^`]*)`+', r'\1', text)

    # ATX headers: strip leading #'s (and trailing closing #'s).
    text = re.sub(r'^[ \t]{0,3}#{1,6}[ \t]*', '', text, flags=re.MULTILINE)
    text = re.sub(r'[ \t]+#+[ \t]*$', '', text, flags=re.MULTILINE)

    # Blockquote markers.
    text = re.sub(r'^[ \t]{0,3}>+[ \t]?', '', text, flags=re.MULTILINE)

    # Horizontal rules (---, ***, ___ on their own line). Must run before the
    # unordered-list rule so a `---` rule isn't mistaken for a `-` bullet.
    text = re.sub(r'^[ \t]{0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$', '', text, flags=re.MULTILINE)

    # Table separator rows: | --- | :--: | etc.
    text = re.sub(r'^[ \t]{0,3}\|?[ \t:]*-{3,}[ \t:|-]*$', '', text, flags=re.MULTILINE)
    # Remaining table cell pipes -> spaces so cells read as a phrase.
    text = re.sub(r'\|', ' ', text)

    # List markers (unordered then ordered), keep the item text.
    text = _end_list_items(text)
    text = re.sub(r'^[ \t]*[-*+][ \t]+', '', text, flags=re.MULTILINE)
    text = re.sub(r'^[ \t]*\d+[.)][ \t]+', '', text, flags=re.MULTILINE)

    # Multi-char emphasis markers (**bold**, __under__, ~~strike~~). Single `*`
    # pairs are handled by strip_emotes below (which deletes *action* emotes).
    text = re.sub(r'(\*\*|__|~~)', '', text)

    # Emote + whitespace normalization pass (single source for that logic).
    return strip_emotes(text)


def should_scrub_for_tts(bot, request=None) -> bool:
    """Single source of truth: does THIS turn's output get scrubbed for TTS?

    Consolidates every "is this a voice/TTS-scrubbed turn" decision into one
    place so the answer is computed once, shared, and tracked on the turn.
    Any chat turn can be spoken: the UI selects a bot voice, a global voice,
    or a per-user override independently of the chat request. ``voice_optimized``
    controls prompt/style and visual emote filtering, not audio hygiene.

    Args:
        bot: The resolved Bot for this turn (may be None).
        request: The chat request, for future per-request overrides.

    Returns:
        True if this turn's output should be scrubbed for TTS.
    """
    return True


class StreamingTTSScrubber:
    """Block-boundary streaming scrubber for TTS.

    Markdown can't be scrubbed a *token* at a time — a link, fence or table
    spans token boundaries. But it CAN be scrubbed a *block* at a time: once a
    blank-line boundary arrives (and we are not inside an open code fence),
    everything before it is a complete block that ``scrub_for_tts`` can clean
    safely. This lets voice-optimized TTS keep streaming at paragraph
    granularity instead of waiting for the entire turn.

    Usage:
        sc = StreamingTTSScrubber()
        for raw_chunk in stream:
            out = sc.feed(raw_chunk)   # scrubbed completed block(s), or ""
            if out:
                speak(out)
        tail = sc.flush()              # scrub + emit the final partial block
        if tail:
            speak(tail)
    """

    def __init__(self) -> None:
        self.buf = ""
        self.offset = 0
        self._parts: list[str] = []

    @property
    def text(self) -> str:
        """Exact emitted speech, including separators, for terminal recovery."""
        return "".join(self._parts)

    def _record(self, text: str) -> str:
        if text:
            self._parts.append(text)
            self.offset += len(text)
        return text

    def feed(self, chunk: str) -> str:
        """Accumulate raw text; return scrubbed text for any COMPLETED blocks."""
        if not chunk:
            return ""
        self.buf += chunk
        out: list[str] = []
        while True:
            # Find the earliest blank-line boundary outside any open fence.
            search = 0
            idx = -1
            while True:
                cand = self.buf.find("\n\n", search)
                if cand == -1:
                    break
                if not _in_open_fence(self.buf[:cand]):
                    idx = cand
                    break
                search = cand + 2
            if idx == -1:
                break
            block = self.buf[:idx]
            self.buf = self.buf[idx + 2:]
            scrubbed = scrub_for_tts(block)
            if scrubbed:
                out.append(scrubbed)
        # Trailing newline separates consecutive blocks fed to the TTS engine
        # across successive tts_delta events so words don't run together.
        return self._record(("\n".join(out) + "\n") if out else "")

    def flush(self) -> str:
        """Scrub and return the final buffered (partial) block at turn end."""
        scrubbed = scrub_for_tts(self.buf)
        self.buf = ""
        return self._record(scrubbed)

    def end_block(self) -> str:
        """Close the pending block at a mid-turn text-block end (TASK-2613).

        A tool call ends the model's text block, so its text is complete and
        can be spoken now instead of waiting for the next block's separator.
        Held while inside an open code fence; separated like ``feed`` output.
        """
        if not self.buf or _in_open_fence(self.buf):
            return ""
        scrubbed = scrub_for_tts(self.buf)
        self.buf = ""
        return self._record(scrubbed + "\n" if scrubbed else "")


class StreamingEmoteFilter:
    """Incremental ``strip_emotes`` for streaming text.

    The concatenation of every ``process`` result plus ``flush`` equals
    ``strip_emotes`` of the full text, for any chunking. Text is released once
    no emote rule can still change it; a possible emote (an unclosed ``*``,
    a ``::`` opener, a line starting with ``(``) and trailing whitespace are
    held until they resolve or the stream ends.

    Usage:
        filter = StreamingEmoteFilter()
        for chunk in stream:
            filtered = filter.process(chunk)
            if filtered:
                yield filtered
        # Flush any remaining buffered content
        final = filter.flush()
        if final:
            yield final
    """

    def __init__(self):
        self._raw = ""
        self._emitted = ""
        self._stalled = False

    def _release(self, clean: str) -> str:
        if not clean.startswith(self._emitted):
            # Unreachable by construction; never emit text a later chunk
            # would contradict.
            logger.warning("StreamingEmoteFilter: settled text diverged; holding until flush")
            self._stalled = True
            return ""
        delta = clean[len(self._emitted):]
        self._emitted = clean
        return delta

    def process(self, chunk: str) -> str:
        """Add a chunk; return newly settled clean text (possibly empty)."""
        if not chunk:
            return ""
        self._raw += chunk
        if self._stalled:
            return ""
        delta = self._release(_strip_emotes_settled(self._raw))
        self._drop_settled()
        return delta

    def _drop_settled(self) -> None:
        """Forget the text before the last word once no rule can reach back into it.

        The kept word starts after whitespace, which every rule treats like the
        start of the text, and with a character no emote starts or ends on.
        """
        word = re.search(r'(?<=\s)[^\s*:()]\S*\Z', self._raw)
        if word is None or self._stalled:
            return
        head = self._raw[:word.start() + 1]
        clean = _strip_emotes_settled(head)
        if clean and clean == strip_emotes(head):
            self._raw = self._raw[word.start():]
            self._emitted = self._emitted[len(clean) - 1:]

    def flush(self) -> str:
        """End of stream: return the rest of ``strip_emotes(full_text)``."""
        clean = strip_emotes(self._raw)
        self._stalled = False
        return self._release(clean)
