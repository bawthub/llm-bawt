"""X-Bridge-Token sender side for the app's bridge gates (TASK-1477).

The app derives each gate's token from its one root key and exports it to a
shared file (``llm_bawt.service.bridge_gate``). A bridge sends the file's
token when the file is readable and non-empty, else the legacy env value,
else no header at all. With no file mounted this is exactly the pre-1477
behaviour, so the bridge release can land before any compose change.

The file is read on every call: the app rewrites it when the root rotates,
and a cached copy would be rejected as ``bad``. Values are never logged.
"""

from __future__ import annotations

import logging
import hmac
import os
from dataclasses import dataclass
from typing import Mapping

logger = logging.getLogger(__name__)

HEADER = "X-Bridge-Token"


@dataclass(frozen=True)
class Sender:
    file_env: str
    legacy_env: str


BROKER = Sender("BRIDGE_BROKER_TOKEN_FILE", "BRIDGE_CLAUDE_TOKEN_SECRET")
GIT_CREDENTIAL = Sender("BRIDGE_GIT_CREDENTIAL_TOKEN_FILE", "BRIDGE_GIT_CREDENTIAL_TOKEN")
# TASK-2942: bawt-secret's own always-enforced gate; no legacy secret.
BOT_SECRETS = Sender("BRIDGE_BOT_SECRETS_TOKEN_FILE", "")

_warned: set[str] = set()

# The broker secret a bridge took out of its environment (``own_secrets``).
_held: str | None = None


def hold(value: str | None) -> None:
    """Keep the broker secret in this process only; an empty value changes nothing."""
    global _held
    _held = (value or "").strip() or _held


def held() -> str | None:
    return _held


def _legacy(sender: Sender, env: Mapping[str, str]) -> str | None:
    value = (env.get(sender.legacy_env) or "").strip()
    if not value and sender is BROKER and env is os.environ:
        value = _held or ""
    return value or None


def _read_file(path: str) -> str | None:
    try:
        with open(path, encoding="utf-8") as fh:
            return fh.read().strip() or None
    except (OSError, UnicodeDecodeError) as exc:
        if path not in _warned:
            _warned.add(path)
            logger.warning("bridge token file %s unreadable (%s); using fallback",
                           path, type(exc).__name__)
        return None


def token(sender: Sender = BROKER, environ: Mapping[str, str] | None = None) -> str | None:
    env = os.environ if environ is None else environ
    path = (env.get(sender.file_env) or "").strip()
    if path:
        value = _read_file(path)
        if value:
            return value
    return _legacy(sender, env)


def headers(sender: Sender = BROKER, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    value = token(sender, environ)
    return {HEADER: value} if value else {}


def accepts(presented: str, sender: Sender = BROKER, environ: Mapping[str, str] | None = None) -> bool:
    """Reverse internal HTTP gate, accepting both during the file migration.

    Like legacy bridge gates, unconfigured installations remain network-only.
    Tokens are read per request so root rotation takes effect without a restart.
    """
    env = os.environ if environ is None else environ
    values = (token(sender, env), _legacy(sender, env))
    matches = [hmac.compare_digest(value.encode(), presented.encode()) for value in values if value]
    return not matches or any(matches)
