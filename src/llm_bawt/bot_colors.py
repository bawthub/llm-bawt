"""Terminal colors for bots.

A bot's ``color`` is its UI color, normally a ``#rrggbb`` hex chosen for the
web app; ``cli_color`` is an optional Rich color name for the terminal.
"""
from __future__ import annotations

from rich.color import Color, ColorParseError


def is_valid_cli_color(value: str) -> bool:
    """True when Rich accepts ``value`` as a color."""
    try:
        Color.parse(value)
    except ColorParseError:
        return False
    return True


def normalize_cli_color(value: object) -> str | None:
    """Validate a ``cli_color`` write: blank clears; otherwise Rich must accept it."""
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    if not is_valid_cli_color(text):
        raise ValueError(f"cli_color {value!r} is not a color Rich understands")
    return text
