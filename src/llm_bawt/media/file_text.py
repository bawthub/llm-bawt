"""The text of an uploaded file, for a bot that can't open the file itself.

Text files of every kind are recognised by content, whatever type they claim.
A PDF gives its text layer, page by page; tables and figures need the optional
converter (``pdf_convert``). Word and Excel files are read by :mod:`.office_text`.
"""

from __future__ import annotations

import io
import logging
import time

logger = logging.getLogger(__name__)

#: Bounds on reading one PDF, which runs while its reader waits.
MAX_PDF_PAGES = 500
PDF_SECONDS = 20.0


class NoText(ValueError):
    """Why a file has no text to give, worded to follow "you can't read it: ", and what to ask for instead."""


def is_pdf(mime: str | None, filename: str | None) -> bool:
    return mime == "application/pdf" or str(filename or "").lower().endswith(".pdf")


def file_text(raw: bytes, mime: str | None = None, filename: str | None = None,
              *, enough: int | None = None) -> tuple[str, bool]:
    """``(text, complete)``. Raises :class:`NoText` when there is none.

    A PDF, Word or Excel file stops being read past ``enough`` characters or its bounds; ``complete`` is then False. A text file is always complete.
    """
    if raw.startswith(b"%PDF") or is_pdf(mime, filename):
        return _pdf_text(raw, enough)
    from .office_text import OLD_OFFICE_MAGIC, UNKNOWN, ZIP_MAGIC, office_text, old_office_reason

    if raw.startswith(ZIP_MAGIC):
        text, complete = office_text(raw, enough)
        return text.encode("utf-8", "replace").decode("utf-8"), complete
    if raw.startswith(OLD_OFFICE_MAGIC):
        raise NoText(old_office_reason(raw))
    text = decode_text(raw)
    if text is None:
        raise NoText(UNKNOWN)
    return text, True


def decode_text(raw: bytes) -> str | None:
    """The file's text, or None when it isn't a text file, whatever its type says."""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        encodings = ("utf-16",)
    elif b"\x00" in raw:
        return None
    else:
        encodings = ("utf-8-sig", "cp1252")
    for encoding in encodings:
        try:
            text = raw.decode(encoding)
        except UnicodeDecodeError:
            continue
        # Binary formats that happen to decode are full of control characters.
        head = text[:4096]
        if sum(c < " " and c not in "\t\n\r\f\x1b" for c in head) * 50 > len(head):
            return None
        return text
    return None


def _pdf_text(raw: bytes, enough: int | None) -> tuple[str, bool]:
    from pypdf import PdfReader

    deadline = time.monotonic() + PDF_SECONDS
    parts: list[str] = []
    size, found, complete = 0, False, True
    try:
        reader = PdfReader(io.BytesIO(raw))
        if reader.is_encrypted and not reader.decrypt(""):
            raise NoText("it is locked with a password; ask for a copy without one")
        total = len(reader.pages)
        for number in range(total):
            if number >= MAX_PDF_PAGES or time.monotonic() > deadline or (
                    enough is not None and size > enough):
                complete = False
                break
            body = (reader.pages[number].extract_text() or "").strip()
            found = found or bool(body)
            parts.append(f"[Page {number + 1} of {total}]\n{body}")
            size += len(parts[-1]) + 2
    except NoText:
        raise
    except Exception as exc:  # noqa: BLE001 - a damaged PDF raises almost anything
        logger.warning("PDF text not readable: %s", type(exc).__name__)
        if not found:
            raise NoText("the PDF is damaged or unusual; ask for it saved again") from exc
        complete = False
    if not found:
        raise NoText("the PDF has no text in it, only pictures of pages; ask for a PDF with text, or for the pages as images")
    # Lone surrogates from broken fonts can't be sent on as UTF-8.
    return "\n\n".join(parts).encode("utf-8", "replace").decode("utf-8"), complete
