"""Load NAME from NAME_FILE for secrets Compose mounts as files (TASK-2842).

STANDARD LIBRARY ONLY: the agent bridges install this package with --no-deps.

Compose mounts each secret at /run/secrets/NAME and sets only NAME_FILE, so
``docker inspect`` and ``env`` dumps never show the value. Processes that read
NAME from the environment call :func:`load` once at startup. A NAME already set
wins (an operator override); an unset, empty or missing file leaves NAME unset.
Compose mounts an empty value as an empty directory, which counts as unset.
"""
from __future__ import annotations

import os
from collections.abc import Iterable, Mapping, MutableMapping
from pathlib import Path

# Every plain secret the stack still reads from the environment.
NAMES = (
    "POSTGRES_PASSWORD",
    "LLM_BAWT_POSTGRES_PASSWORD",
    "LLM_BAWT_SECRET_KEY",
    "LLM_BAWT_REDIS_URL",
    "ANTHROPIC_API_KEY",
    "LOCAL_ANTHROPIC_API_KEY",
    "LLM_BAWT_REDDIT_CLIENT_SECRET",
    "LLM_BAWT_TALK_PROVISIONER_TOKEN",
    "HF_TOKEN",
)


def without(environ: Mapping[str, str]) -> dict[str, str]:
    """``environ`` minus every plain secret, for a child process that needs none of them."""
    return {name: value for name, value in environ.items() if name not in NAMES}


def read(path: str) -> str:
    """Return the file's value without its trailing newline, or "" if absent."""
    target = Path(path)
    if not target.is_file():
        return ""
    return target.read_text(encoding="utf-8").rstrip("\r\n")


def load(names: Iterable[str] = NAMES, environ: MutableMapping[str, str] | None = None) -> list[str]:
    """Set each unset NAME from NAME_FILE; return the names loaded (never values)."""
    env = os.environ if environ is None else environ
    loaded = []
    for name in names:
        path = env.get(f"{name}_FILE", "").strip()
        if env.get(name) or not path:
            continue
        value = read(path)
        if value:
            env[name] = value
            loaded.append(name)
    return loaded

