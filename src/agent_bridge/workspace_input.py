"""Recognize file operands in unframed operator messages."""
from __future__ import annotations

import re

_URL = re.compile(r"\b[a-z][a-z\d+.-]*://[^\s<>`]+", re.IGNORECASE)
_PATH = re.compile(
    r"(?<![\w/:])(?:~/|\.{1,2}/|[a-z]:[\\/]|/(?=[\w.-]+/))[^\s<>`'\"]+"
    r"|(?<![\w/@.-])[\w.-]+(?:[/\\][\w.-]+)+\b"
    r"|`[\w.-]+(?:/[\w .-]+)+`",
    re.IGNORECASE,
)
# Dotted identifiers are not necessarily files. Conventional names and
# suffixes can stand alone; arbitrary names need an explicit file label.
_FILE = re.compile(
    r"(?<![\w/@.-])(?:README|LICENSE|Makefile|Dockerfile|\.gitignore|\.env"
    r"|[\w.-]+\.(?:txt|md|rst|csv|tsv|jsonl?|ya?ml|toml|ini|log|pdf|html?|css|"
    r"m?[jt]sx?|py|sh|sql|xml|svg|png|jpe?g|webp|zip|gz))\b(?![\w@-]|\.[\w])",
    re.IGNORECASE,
)
_LABELED_FILE = re.compile(r"\bfile\s+[`'\"]?[\w-]+(?:\.[\w-]+)+\b", re.IGNORECASE)


def names_workspace_input(message: str) -> bool:
    """Check operands only; attachments and task context are structured separately."""
    text = _URL.sub("", message)
    return any(pattern.search(text) for pattern in (_PATH, _FILE, _LABELED_FILE))
