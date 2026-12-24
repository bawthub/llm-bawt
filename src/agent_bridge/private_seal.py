"""Sealed command fields for private sessions (TASK-3002).

Every bridge can read the shared command stream, and an installation may turn
Redis persistence on, so a private turn's content never enters it in plaintext. The app seals every field except routing
metadata with AES-GCM under a key both sides derive from the bridge's API key
file (exported by the app, mounted read-only in the bridge, never in Redis).
The bridge unseals in memory right after reading. Without the key the app
refuses the private agent turn rather than sending plaintext.
"""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path

FIELD = "private_sealed"

#: Routing metadata the bridge reads before unsealing. No content.
CLEAR = frozenset({
    "action", "backend", "request_id", "session_key", "private_session",
    "house_epoch", "inbox_next", "model", "bot_id",
})

_INFO = b"llm-bawt private-session seal v1"
#: The app's copy of the key each bridge mounts at :data:`BRIDGE_KEY_FILE`.
#: The agent bridges share one; the local model bridge has its own.
APP_KEY_FILES = {"local": "/run/llm-bawt-api-keys/bridge-local-model/api-key"}
APP_KEY_FILE = "/run/llm-bawt-api-keys/bridge-claude-code/api-key"
BRIDGE_KEY_FILE = "/run/llm-bawt-api-key/api-key"


class SealUnavailable(RuntimeError):
    """No shared key: a private agent turn must not be sent."""


def _key(path: str | None) -> bytes:
    from cryptography.hazmat.primitives import hashes
    from cryptography.hazmat.primitives.kdf.hkdf import HKDF

    try:
        secret = Path(path or "").read_bytes().strip()
    except OSError as exc:
        raise SealUnavailable(f"private seal key unavailable: {exc.__class__.__name__}") from None
    if not secret:
        raise SealUnavailable("private seal key is empty")
    return HKDF(algorithm=hashes.SHA256(), length=32, salt=None, info=_INFO).derive(secret)


def app_key(backend: str | None = None) -> bytes:
    return _key(os.getenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE")
                or APP_KEY_FILES.get(backend or "", APP_KEY_FILE))


def bridge_key() -> bytes:
    return _key(os.getenv("LLM_BAWT_PRIVATE_SEAL_KEY_FILE") or os.getenv("LLM_BAWT_API_KEY_FILE")
                or BRIDGE_KEY_FILE)


def seal(fields: dict, key: bytes) -> dict:
    """Routing fields stay clear; everything else becomes one sealed field."""
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    clear = {k: v for k, v in fields.items() if k in CLEAR}
    secret = {k: str(v) for k, v in fields.items() if k not in CLEAR}
    nonce = os.urandom(12)
    aad = str(fields.get("request_id", "")).encode()
    blob = AESGCM(key).encrypt(nonce, json.dumps(secret).encode(), aad)
    clear[FIELD] = base64.b64encode(nonce + blob).decode()
    return clear


def unseal_in_place(fields: dict, key: bytes | None = None) -> None:
    """Restore a sealed command's fields (no-op for an ordinary command)."""
    sealed = fields.pop(FIELD, None)
    if not sealed:
        return
    from cryptography.hazmat.primitives.ciphers.aead import AESGCM

    raw = base64.b64decode(sealed)
    aad = str(fields.get("request_id", "")).encode()
    secret = json.loads(AESGCM(key or bridge_key()).decrypt(raw[:12], raw[12:], aad))
    fields.update(secret)
