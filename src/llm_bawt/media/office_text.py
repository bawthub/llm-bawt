"""The text of a Word (.docx) or Excel (.xlsx) file, with the standard library.

Both are zip files of XML from outside, so what is unpacked and the time spent
are capped, a document type declaration (the way to an entity bomb) is refused,
links to outside files are never followed, and macros are never looked at.
"""

from __future__ import annotations

import csv
import io
import logging
import posixpath
import re
import time
import zipfile
from datetime import datetime, timedelta
from typing import Any, Callable
from xml.parsers import expat

from .file_text import NoText

logger = logging.getLogger(__name__)

#: Bounds on reading one file, which runs while its reader waits.
MAX_UNPACKED = 100 * 1024 * 1024
MAX_PARTS = 10_000
SECONDS = 20.0
#: Excel's own limits. A file past them wasn't written by it.
MAX_COLUMNS = 16_384
MAX_CELL_CHARS = 32_767
MAX_FORMAT_CHARS = 255

ZIP_MAGIC = b"PK\x03\x04"
OLD_OFFICE_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"

LOCKED = "it is locked with a password; ask for a copy without one"
UNKNOWN = "bots can't read this kind of file; ask for it as a PDF, Word (.docx), Excel (.xlsx), CSV or text file"

#: Deleted or moved-away text, a text box's second copy, tab stops, pronunciation guides.
_SKIPPED = frozenset({"moveFrom", "Fallback", "tabs", "rPh"})
#: A Word file's other parts, in the order they follow the body.
_WORD_PARTS = {"footnotes": "Footnotes", "endnotes": "Endnotes", "comments": "Comments",
               "header": "Page header", "footer": "Page footer"}
_DATE_FORMATS = frozenset({*range(14, 23), *range(27, 37), *range(45, 48), *range(50, 59)})


class _Stop(Exception):
    """Enough was read, or a bound was reached."""


def old_office_reason(raw: bytes) -> str:
    """Why a file in Office's old container can't be read. A locked new one uses it too."""
    def holds(stream: str) -> bool:
        return stream.encode("utf-16-le") in raw

    if holds("EncryptedPackage"):
        return LOCKED
    if holds("WordDocument"):
        return "it is in Word's old .doc format; ask for it saved as .docx or PDF"
    if holds("Workbook"):
        return "it is in Excel's old .xls format; ask for it saved as .xlsx or CSV"
    return UNKNOWN


def office_text(raw: bytes, enough: int | None) -> tuple[str, bool]:
    """``(text, complete)`` like ``file_text``, for a file that starts as a zip."""
    out = _Lines(enough)
    complete = True
    try:
        package = _Package(raw)
        main = next((target for kind, target, _id in package.links("") if kind == "officeDocument"), "")
        if main.startswith("word/"):
            _word(package, main, out)
        elif main.endswith(".bin"):
            raise NoText("it is a binary Excel workbook (.xlsb); ask for it saved as .xlsx or CSV")
        elif main.startswith("xl/"):
            _excel(package, main, out)
        else:
            raise NoText(UNKNOWN)
    except NoText:
        raise
    except _Stop:
        complete = False
    except Exception as exc:  # noqa: BLE001 - a damaged file raises almost anything
        logger.warning("Office text not readable: %s", type(exc).__name__)
        if not out.found:
            raise NoText("the file is damaged or unusual; ask for it saved again, or as a PDF or CSV") from exc
        complete = False
    if not out.found:
        raise NoText("it has no text in it; ask for the text or a picture of what it shows" if complete
                     else "it is too big to open; ask for a smaller file or a CSV")
    return "\n".join(out.lines), complete


class _Lines:
    """The text so far. Stops the reading once it is longer than ``enough``."""

    def __init__(self, enough: int | None) -> None:
        self.lines: list[str] = []
        self.found = False
        self._enough = MAX_UNPACKED if enough is None else enough
        self._size = -1  # the first line has no line break before it

    @property
    def room(self) -> int:
        return self._enough - self._size

    def append(self, line: str, *, label: bool = False) -> None:
        self.lines.append(line)
        self.found = self.found or (not label and bool(line.strip()))
        self._size += len(line) + 1
        if self._size > self._enough:
            raise _Stop


class _Package:
    def __init__(self, raw: bytes) -> None:
        if raw.count(b"PK\x01\x02") > MAX_PARTS:  # before the index of parts is built
            raise NoText(UNKNOWN)
        self._zip = zipfile.ZipFile(io.BytesIO(raw))
        self._left = MAX_UNPACKED
        self._deadline = time.monotonic() + SECONDS

    def _check_time(self) -> None:
        if time.monotonic() > self._deadline:
            raise _Stop

    def links(self, part: str) -> list[tuple[str, str, str]]:
        """``(kind, part, id)`` for the parts of this file that ``part`` refers to."""
        folder, name = posixpath.split(part)
        found: list[tuple[str, str, str]] = []

        def start(tag: str, attrs: dict[str, str]) -> None:
            if tag == "Relationship" and attrs.get("TargetMode") != "External":
                target = posixpath.normpath(posixpath.join("/", folder, attrs.get("Target", "")))
                found.append((attrs.get("Type", "").rsplit("/", 1)[-1], target.lstrip("/"), attrs.get("Id", "")))

        self.read(posixpath.join(folder, "_rels", f"{name}.rels"), start, optional=True)
        return found

    def read(self, part: str, start: Callable[[str, dict[str, str]], Any] | None = None,
             end: Callable[[str, str], Any] | None = None, *, optional: bool = False) -> None:
        """Call ``start(tag, attributes)`` and ``end(tag, its own text)`` through one part."""
        try:
            info = self._zip.getinfo(part)
        except KeyError:
            if optional:
                return
            raise
        if info.flag_bits & 1:
            raise NoText(LOCKED)
        if info.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED):
            raise ValueError("unusual compression")
        text: list[str] = []
        skipping = 0

        def on_start(tag: str, attrs: dict[str, str]) -> None:
            nonlocal skipping
            tag = tag.rsplit(" ", 1)[-1]
            text.clear()
            if skipping or tag in _SKIPPED:
                skipping += 1
            elif start:
                # Only a link's id has a namespace among the attributes read here.
                start(tag, {f"r:{key.rsplit(' ', 1)[-1]}" if " " in key else key: value
                            for key, value in attrs.items()})

        def on_end(tag: str) -> None:
            nonlocal skipping
            self._check_time()  # one chunk can close thousands of nested tables
            if skipping:
                skipping -= 1
            elif end:
                end(tag.rsplit(" ", 1)[-1], "".join(text))
            text.clear()

        def refuse(*_args: Any) -> None:
            raise ValueError("document type declaration")

        parser = expat.ParserCreate(namespace_separator=" ")
        parser.buffer_text = True
        parser.StartDoctypeDeclHandler = refuse
        parser.StartElementHandler, parser.EndElementHandler = on_start, on_end
        parser.CharacterDataHandler = text.append
        with self._zip.open(info) as stream:
            while chunk := stream.read(65_536):
                self._left -= len(chunk)
                if self._left < 0:
                    raise _Stop
                self._check_time()
                parser.Parse(chunk, False)
        parser.Parse(b"", True)


def _word(package: _Package, main: str, out: _Lines) -> None:
    links = package.links(main)
    _word_part(package, main, out)
    for kind, label in _WORD_PARTS.items():
        for part in dict.fromkeys(target for found, target, _id in links if found == kind):
            lines: list[str] = []
            _word_part(package, part, lines)
            if lines:
                out.append(f"[{label}]", label=True)
                for line in lines:
                    out.append(line)


def _word_part(package: _Package, part: str, out: Any) -> None:
    """Paragraphs as lines, table rows as lines of cells."""
    places: list[Any] = [out]  # where finished lines go: the file, or the table cell being read
    paragraphs: list[list[str]] = []
    rows: list[list[str]] = []

    def start(tag: str, _attrs: dict[str, str]) -> None:
        if tag == "p":
            paragraphs.append([])
        elif tag == "tr":
            rows.append([])
        elif tag == "tc":
            places.append([])
        elif paragraphs and tag == "numPr":
            paragraphs[-1].append("- ")
        elif paragraphs and tag in ("tab", "br", "cr"):
            paragraphs[-1].append("\t" if tag == "tab" else "\n")

    def end(tag: str, text: str) -> None:
        if tag == "t" and paragraphs:
            paragraphs[-1].append(text)
        elif tag == "p":
            line = "".join(paragraphs.pop())
            if line.strip():
                places[-1].append(line)
        elif tag == "tc":
            cell = " ".join(" ".join(places.pop()).split())
            if rows:
                rows[-1].append(cell)
        elif tag == "tr":
            places[-1].append(" | ".join(rows.pop()))

    package.read(part, start, end)


def _excel(package: _Package, main: str, out: _Lines) -> None:
    sheets: list[tuple[str, str]] = []
    from_1904 = False

    def workbook(tag: str, attrs: dict[str, str]) -> None:
        nonlocal from_1904
        if tag == "workbookPr":
            from_1904 = attrs.get("date1904") in ("1", "true")
        elif tag == "sheet":
            hidden = ", hidden" if attrs.get("state", "visible") != "visible" else ""
            sheets.append((attrs.get("name", "") + hidden, attrs.get("r:id", "")))

    package.read(main, workbook)
    links = package.links(main)
    kinds = {kind: part for kind, part, _id in links}
    pages = {link: part for kind, part, link in links if kind == "worksheet"}
    strings = _shared_strings(package, kinds.get("sharedStrings"))
    dates = _date_styles(package, kinds.get("styles"))
    for number, (name, link) in enumerate(sheets, 1):
        out.append(f"[Sheet {number} of {len(sheets)}: {name}]", label=True)
        if link in pages:  # not a chart on a sheet of its own
            _sheet(package, pages[link], strings, dates, from_1904, out)


def _shared_strings(package: _Package, part: str | None) -> list[str]:
    strings: list[str] = []
    pieces: list[str] = []

    def end(tag: str, text: str) -> None:
        if tag == "t":
            pieces.append(text)
        elif tag == "si":
            strings.append("".join(pieces)[:MAX_CELL_CHARS])
            pieces.clear()

    if part:
        package.read(part, end=end)
    return strings


def _date_styles(package: _Package, part: str | None) -> dict[int, bool]:
    """The cell styles that show a number as a date or time; True for a length of time."""
    codes: dict[str, str] = {}
    formats: list[str] = []
    inside = False

    def start(tag: str, attrs: dict[str, str]) -> None:
        nonlocal inside
        if tag == "numFmt":
            codes[attrs.get("numFmtId", "")] = attrs.get("formatCode", "")[:MAX_FORMAT_CHARS]
        elif tag == "cellXfs":
            inside = True
        elif tag == "xf" and inside:
            formats.append(attrs.get("numFmtId", "0"))

    def end(tag: str, _text: str) -> None:
        nonlocal inside
        if tag == "cellXfs":
            inside = False

    if part:
        package.read(part, start, end)
    kinds = {number: _date_kind(number, codes.get(number)) for number in set(formats)}
    return {style: kind for style, number in enumerate(formats) if (kind := kinds[number]) is not None}


def _date_kind(number: str, code: str | None) -> bool | None:
    """None for a plain number, False for a date or time, True for a length of time."""
    if code is None:
        return number == "46" if number.isdecimal() and int(number) in _DATE_FORMATS else None
    # Quoted, escaped and padding characters are shown as they are, not format letters.
    code = re.sub(r'"[^"]*"|[\\_*].', "", code).split(";")[0].lower()
    if re.search(r"\[(h+|m+|s+)\]", code):
        return True
    return False if re.search(r"[dmyhs]", re.sub(r"\[[^\]]*\]", "", code)) else None


def _sheet(package: _Package, part: str, strings: list[str], dates: dict[int, bool],
           from_1904: bool, out: _Lines) -> None:
    """Each row with values as a CSV line; a jump over empty rows is marked."""
    row: dict[int, str] = {}
    cell: dict[str, str] = {}
    value: str | None = None
    formula = ""
    pieces: list[str] = []
    column = number = shown = 0

    def start(tag: str, attrs: dict[str, str]) -> None:
        nonlocal cell, column, number, value, formula
        if tag == "row":
            number = int(attrs.get("r") or number + 1)
            column = 0
            row.clear()
        elif tag == "c":
            cell, value, formula = attrs, None, ""
            pieces.clear()
            column = _column(attrs.get("r")) or column + 1

    def end(tag: str, text: str) -> None:
        nonlocal value, formula, shown
        if tag == "v":
            value = text
        elif tag == "f":
            formula = text
        elif tag == "t":
            pieces.append(text)
        elif tag == "c":
            kind = cell.get("t", "n")
            if value is None and formula:
                shown_value = f"={formula}"  # saved by a program that didn't work it out
            elif kind == "s":
                shown_value = strings[int(value)] if value else ""
            elif kind == "inlineStr":
                shown_value = "".join(pieces)
            elif kind == "b":
                shown_value = "TRUE" if value == "1" else "FALSE"
            elif kind == "n" and value:
                shown_value = _number(value, dates.get(int(cell.get("s") or 0)), from_1904)
            else:
                shown_value = value or ""
            if shown_value and column <= MAX_COLUMNS:
                row[column] = shown_value[:MAX_CELL_CHARS]
        elif tag == "row" and row:
            if number != shown + 1:
                out.append(f"[Row {number}]", label=True)
            shown = number
            # Many cells can share one long text, so a row past the room left is cut before it is built.
            cells: list[str] = []
            room = out.room
            for i in range(1, max(row) + 1):
                cells.append(row.get(i, ""))
                room -= len(cells[-1]) + 1
                if room < 0:
                    break
            line = io.StringIO()
            csv.writer(line).writerow(cells)  # its own line ending makes it quote a cell with line breaks
            out.append(line.getvalue().removesuffix("\r\n"))

    package.read(part, start, end)


def _column(ref: str | None) -> int:
    """3 for "C7", 0 when the cell doesn't say."""
    number = 0
    for letter in (re.match(r"[A-Z]{1,3}", ref or "") or [""])[0]:
        number = number * 26 + ord(letter) - 64
    return number


def _number(value: str, elapsed: bool | None, from_1904: bool) -> str:
    """A number as Excel shows it: a date where the cell's style makes it one, no float noise."""
    try:
        amount = float(value)
        if elapsed is None:
            return f"{amount:.15g}" if re.search(r"[.eE]", value) else value
        seconds = round(amount * 86_400)
        if elapsed:
            return f"{seconds // 3600}:{seconds // 60 % 60:02d}:{seconds % 60:02d}"
        if 0 < seconds < 86_400:
            return str(timedelta(seconds=seconds)).rjust(8, "0")
        # Excel counts a 29 February 1900 that never was.
        first = datetime(1904, 1, 1) if from_1904 else datetime(1899, 12, 31 if amount < 60 else 30)
        when = first + timedelta(seconds=seconds)
        return when.strftime("%Y-%m-%d %H:%M:%S") if seconds % 86_400 else when.strftime("%Y-%m-%d")
    except (ValueError, OverflowError):
        return value
