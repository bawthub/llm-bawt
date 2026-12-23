"""An artifact's text, for a bot that reads it instead of viewing it (TASK-3948).

HTML becomes the words on the page: scripts, styles and tags are dropped, and
content a page hides until it's clicked (tabs, folds) is kept, since the user
can reach it. Nothing here opens an artifact or marks it read.
"""
from __future__ import annotations

import re
from html.parser import HTMLParser

TEXT_KINDS = frozenset({"html", "markdown", "text"})
#: Bytes read from a stored file. HTML with embedded pictures runs to megabytes.
MAX_READ_BYTES = 16 * 1024 * 1024

_SKIP = frozenset({"script", "style", "template", "noscript", "title"})
_BREAK = frozenset({
    "address", "article", "aside", "blockquote", "br", "button", "caption", "dd", "details",
    "div", "dl", "dt", "fieldset", "figcaption", "figure", "footer", "form", "h1", "h2", "h3",
    "h4", "h5", "h6", "header", "hr", "label", "legend", "li", "main", "nav", "ol", "option",
    "p", "pre", "section", "summary", "table", "text", "tr", "ul",
})
_CELL = frozenset({"td", "th"})
_SPACE = re.compile(r"\s+")


class _TextParser(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.scripts = False
        self._skipping: str | None = None
        self._depth = 0
        self._pre = 0
        self._after_inline = False

    def handle_starttag(self, tag, attrs):
        if self._skipping:
            self._depth += tag == self._skipping
            return
        if self._after_inline and not self._pre:
            # Side-by-side links or chips are spaced by CSS, not by the markup.
            self.parts.append(" ")
        self._after_inline = False
        self.scripts = self.scripts or tag == "script"
        if tag in _SKIP:
            self._skipping, self._depth = tag, 1
        elif tag in _BREAK:
            self.parts.append("\n- " if tag == "li" else "\n")
            self._pre += tag == "pre"
        elif tag in _CELL:
            self.parts.append(" | ")
        elif tag == "img":
            alt = _SPACE.sub(" ", dict(attrs).get("alt") or "").strip()
            if alt:
                self.parts.append(f" [image: {alt}] ")

    def handle_startendtag(self, tag, attrs):
        # HTML ignores the slash except on void and SVG elements, and a skipped
        # element written that way (<script/>) must not swallow the page.
        if tag not in _SKIP:
            self.handle_starttag(tag, attrs)
            if tag == "pre":
                self._pre -= 1

    def handle_endtag(self, tag):
        if self._skipping:
            if tag == self._skipping:
                self._depth -= 1
                if not self._depth:
                    self._skipping = None
            return
        self._after_inline = tag not in _BREAK and tag not in _CELL
        if tag in _BREAK:
            self.parts.append("\n")
            if tag == "pre" and self._pre:
                self._pre -= 1

    def handle_data(self, data):
        if not self._skipping:
            self._after_inline = False
            self.parts.append(data if self._pre else _SPACE.sub(" ", data))


def html_text(markup: str) -> tuple[str, bool]:
    """``(text, has_scripts)`` for one HTML page."""
    parser = _TextParser()
    parser.feed(markup)
    parser.close()
    lines = (line.rstrip() for line in "".join(parser.parts).split("\n"))
    kept = []
    for line in lines:
        bare = line.strip().removeprefix("|").strip()
        if bare and bare != "-":
            # Indentation only matters inside <pre>, where it is more than one space.
            kept.append(line if line.startswith("  ") else bare)
    return "\n".join(kept), parser.scripts
