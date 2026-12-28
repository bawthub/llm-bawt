"""A long picture as the full-width parts a vision model can read (TASK-4662).

Models shrink a picture to about 1568 px on its long side, so a screenshot of a
whole page arrives a few hundred pixels wide and its text can't be read. A bot
gets such a picture as parts instead, top to bottom, each overlapping the one
before by a few lines and carrying a strip that says which part it is. The parts
are only for the model: storage, chat and history keep the one picture.

What counts as long is :func:`.asset_kinds.is_tall`. Anything else stays whole.
"""

from __future__ import annotations

import io
import logging
import math
from dataclasses import dataclass, field

from PIL import Image, ImageDraw, ImageFont

from .asset_kinds import MAX_LONG_EDGE, ORIGINAL_WEBP_QUALITY, _decode_picture, is_tall, picture_shape

logger = logging.getLogger(__name__)

#: Most parts of one picture shown at once, and most pictures one message shows.
MAX_PARTS = 12
MAX_MESSAGE_PICTURES = 20

#: A part is at most this wide and holds at most this many pixels, so no model
#: shrinks it further.
PART_WIDTH = 1280
PART_PIXELS = 1_150_000
#: A narrow picture sits on a canvas wide enough for the strip's words.
MIN_CANVAS = 480
OVERLAP = 64
STRIP_PADDING = 6
STRIP_LINE = 20
#: Room kept for a strip of three lines.
STRIP_ROOM = 2 * STRIP_PADDING + 3 * STRIP_LINE


@dataclass(frozen=True)
class Parts:
    """Consecutive parts ``first`` to ``last`` of ``total``, as WebP bytes."""

    total: int
    first: int
    pictures: list[bytes] = field(repr=False)

    @property
    def last(self) -> int:
        return self.first + len(self.pictures) - 1

    @property
    def next(self) -> int | None:
        return self.last + 1 if self.last < self.total else None


def picture_parts(raw: bytes, *, first: int = 1, limit: int = MAX_PARTS, more: str | None = None,
                  page: bool = False, mime: str | None = None) -> Parts | None:
    """The picture's parts from ``first`` on, or None when it should stay whole.

    ``more`` names the call that shows other parts, for the strip of a picture
    with more than ``limit`` of them. ``page`` is a picture known to be a page of
    text: it is split as soon as it doesn't fit in one part. ``mime`` is what the
    picture was before it was stored as WebP, which tells a photo from a page.
    """
    try:
        shape = picture_shape(raw)
        if not page and not is_tall(*shape[:2], mime or shape[2]):
            return None
        picture = _decode_picture(raw, max(shape[:2]))
    except Exception as error:  # Pillow raises many types on a damaged file
        logger.info("Picture not split: %s", type(error).__name__)
        return None

    scale = min(1.0, PART_WIDTH / picture.width)
    width, height = max(1, round(picture.width * scale)), max(1, round(picture.height * scale))
    canvas = max(width, MIN_CANVAS)
    room = min(MAX_LONG_EDGE, PART_PIXELS // canvas) - STRIP_ROOM
    step = room - OVERLAP
    total = 1 if height <= room else 1 + math.ceil((height - room) / step)
    first = min(max(1, first), total)
    last = min(total, first + max(1, limit) - 1)

    pictures = []
    for number in range(first, last + 1):
        # The last part ends at the bottom edge rather than being a sliver.
        top = max(0, min((number - 1) * step, height - room))
        bottom = min(height, top + room)
        crop = picture.resize((width, bottom - top), Image.LANCZOS,
                              box=(0, top / scale, picture.width, min(picture.height, bottom / scale)))
        pictures.append(_with_strip(crop, canvas, _label(number, first, last, total, more)))
    return Parts(total=total, first=first, pictures=pictures)


def picture_count(images: list[dict] | None) -> int:
    """How many pictures these entries show, a long one's parts counted once."""
    return sum(1 for image in images or [] if not image.get("continues"))


def _span(first: int, last: int) -> str:
    return f"Part {first} isn't" if first == last else f"Parts {first}-{last} aren't"


def _label(number: int, first: int, last: int, total: int, more: str | None) -> str | None:
    if total == 1:
        return None
    words = f"Part {number} of {total} of one long picture, top to bottom."
    if number == last and last < total:
        how = f"See them with {more}, part={last + 1}." if more else "Ask the user to send that piece separately."
        words += f" {_span(last + 1, total)} shown here. {how}"
    elif number == first and last - first + 1 < total:
        words += f" Only parts {first}-{last} are shown here."
    return words


def _with_strip(crop: Image.Image, canvas: int, label: str | None) -> bytes:
    lines = _wrap(label, canvas - 2 * STRIP_PADDING) if label else []
    strip = 2 * STRIP_PADDING + STRIP_LINE * len(lines) if lines else 0
    out = Image.new("RGB", (canvas, strip + crop.height), "white")
    if lines:
        draw = ImageDraw.Draw(out)
        draw.rectangle((0, 0, canvas, strip - 1), fill="black")
        for index, line in enumerate(lines):
            draw.text((STRIP_PADDING, STRIP_PADDING + index * STRIP_LINE), line, fill="white", font=_font())
    out.paste(crop, (0, strip), crop if crop.mode == "RGBA" else None)
    buffer = io.BytesIO()
    out.save(buffer, format="WEBP", quality=ORIGINAL_WEBP_QUALITY, method=4)
    return buffer.getvalue()


def _font() -> ImageFont.ImageFont | ImageFont.FreeTypeFont:
    return ImageFont.load_default(size=15)


def _wrap(text: str, width: int) -> list[str]:
    font, lines = _font(), [""]
    for word in text.split():
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and font.getlength(longer) > width:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines
