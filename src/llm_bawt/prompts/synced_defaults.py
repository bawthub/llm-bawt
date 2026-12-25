"""Shipped prompt defaults: one ``<key>.txt`` per built-in prompt.

``prompt_defaults/synced/<key>.txt`` is the only copy of a prompt's shipped text
(TASK-3975); edit that file to change a default. ``llm-bawt prompts sync-export``
(see :mod:`llm_bawt.prompts.sync`) writes approved live edits to the same files.
``manifest.json`` there registers keys that have no Python definition (title,
category, format, required vars).

Kept free of other llm-bawt imports so ``prompts.definitions`` and the agent
bridges can use it.
"""

from __future__ import annotations

import hashlib
import json
from functools import lru_cache
from pathlib import Path
from typing import Any

SYNCED_DIR = Path(__file__).resolve().parents[1] / "prompt_defaults" / "synced"
MANIFEST_NAME = "manifest.json"
BODY_SUFFIX = ".txt"


def body_sha256(body: str) -> str:
    return hashlib.sha256(body.encode("utf-8")).hexdigest()


def body_path(key: str, root: Path | None = None) -> Path:
    if not key or "/" in key or "\\" in key or key.startswith("."):
        raise ValueError(f"invalid prompt key for a synced default: {key!r}")
    return (root or SYNCED_DIR) / f"{key}{BODY_SUFFIX}"


@lru_cache(maxsize=None)
def synced_body(key: str) -> str | None:
    """The synced default body for ``key``, or None when none is shipped."""
    try:
        path = body_path(key)
    except ValueError:
        return None
    if not path.is_file():
        return None
    return path.read_text(encoding="utf-8")


def shipped_keys(prefix: str) -> list[str]:
    """Every key with a shipped default that starts with ``prefix``, sorted."""
    return sorted(path.name.removesuffix(BODY_SUFFIX)
                  for path in SYNCED_DIR.glob(f"{prefix}*{BODY_SUFFIX}"))


def shipped_body(key: str) -> str:
    """The shipped text of a built-in prompt; a key without a file is a code bug."""
    body = synced_body(key)
    if body is None:
        raise LookupError(f"prompt {key!r} has no shipped default file")
    return body


def load_manifest(root: Path | None = None) -> dict[str, dict[str, Any]]:
    path = (root or SYNCED_DIR) / MANIFEST_NAME
    if not path.is_file():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    prompts = data.get("prompts", {}) if isinstance(data, dict) else {}
    return {str(k): dict(v) for k, v in prompts.items() if isinstance(v, dict)}


def write_manifest(entries: dict[str, dict[str, Any]], root: Path | None = None) -> None:
    path = (root or SYNCED_DIR) / MANIFEST_NAME
    payload = {
        "about": "Prompt defaults added by the prompt sync for keys with no Python definition.",
        "prompts": {key: entries[key] for key in sorted(entries)},
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
