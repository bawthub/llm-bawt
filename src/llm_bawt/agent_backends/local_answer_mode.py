"""File references in the operator's own chat text, before prompt framing."""

from __future__ import annotations

import re

# A URL is not a file in the bot's workspace. Ignore it as a whole so that
# host names, URL paths and '.' in query values cannot turn on the file tools.
_URL = re.compile(r"\b[a-z][a-z\d+.-]*://[^\s<>`]+", re.IGNORECASE)
_FILE = re.compile(
    r"(?<![\w/@.-])(?:[\w.-]+/)*(?:[\w-]+(?:\.[\w-]+)*\.[a-z][a-z\d]{0,11}|"
    r"README|LICENSE|Makefile|Dockerfile|\.[a-z][\w-]*)\b(?![\w@-]|\.[\w])",
    re.IGNORECASE,
)
_PATH = re.compile(
    r"(?<![\w/:])(?:~/|\.{1,2}/|[a-z]:[\\/]|/(?=[\w.-]+/))[^\s<>`'\"]+",
    re.IGNORECASE,
)
_QUOTED_RELATIVE_PATH = re.compile(r"`[\w.-]+(?:/[\w .-]+)+`", re.UNICODE)


def names_workspace_input(message: str) -> bool:
    """Recognize concrete file operands, without guessing a conversational intent.

    An attachment and task authority are handled separately, as structured
    inputs. Don't scan a workspace: the existence of unrelated files from an
    earlier chat is not a reason to offer tools for this one.
    """
    text = _URL.sub("", message)
    return any(pattern.search(text) for pattern in (_FILE, _PATH, _QUOTED_RELATIVE_PATH))
