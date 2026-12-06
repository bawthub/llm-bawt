"""Short-lived signed playback URLs for home speakers (TASK-2877).

A cast speaker fetches an announcement's audio by plain URL and cannot send an
API key. The home audio worker signs that one URL: ``exp`` (unix seconds) and
``sig`` (HMAC over the asset ID, playback version and expiry) are appended to
``/v1/uploads/<asset>?v=<version>``. The API middleware admits a GET or HEAD
of exactly that asset until it expires; nothing else is exempted.
"""

from __future__ import annotations

import hashlib
import hmac
import re
import time
from collections.abc import Callable
from urllib.parse import parse_qs

DERIVATION_LABEL = "llm-bawt-playback-url/v1"
PRINCIPAL = "home-audio-playback"
MAX_TTL_SECONDS = 3600
_PATH = re.compile(r"/v1/uploads/([a-zA-Z0-9_-]{1,64})")
_TOKEN = re.compile(r"[a-zA-Z0-9_-]{1,64}")


def _root() -> bytes:
    from llm_bawt.service.providers import crypto

    return crypto.derive_key(DERIVATION_LABEL)


def signature(asset_id: str, version: str, expires: int, *,
              root: Callable[[], bytes] | None = None) -> str:
    message = f"{asset_id}\n{version}\n{int(expires)}".encode()
    return hmac.new((root or _root)(), message, hashlib.sha256).hexdigest()


def query(asset_id: str, version: str, expires: int, *, root: Callable[[], bytes] | None = None) -> str:
    """The query string for a signed playback URL (``v``, ``exp``, ``sig``)."""
    if not (_TOKEN.fullmatch(asset_id) and _TOKEN.fullmatch(version)):
        raise ValueError("Invalid asset ID or playback version")
    return f"v={version}&exp={int(expires)}&sig={signature(asset_id, version, expires, root=root)}"


def admits(scope, *, root: Callable[[], bytes] | None = None,
           clock: Callable[[], float] | None = None) -> bool:
    """True for a GET/HEAD of one upload carrying a valid, unexpired signature."""
    if scope.get("type") != "http" or scope.get("method") not in ("GET", "HEAD"):
        return False
    match = _PATH.fullmatch(scope.get("path") or "")
    if not match:
        return False
    try:
        params = parse_qs((scope.get("query_string") or b"").decode("ascii"), strict_parsing=True,
                          keep_blank_values=True)
    except (UnicodeDecodeError, ValueError):
        return False
    if set(params) != {"v", "exp", "sig"} or any(len(v) != 1 for v in params.values()):
        return False
    version, exp, sig = params["v"][0], params["exp"][0], params["sig"][0]
    if not (_TOKEN.fullmatch(version) and exp.isdigit()):
        return False
    expires = int(exp)
    now = (clock or time.time)()
    if expires < now or expires > now + MAX_TTL_SECONDS:
        return False
    try:
        expected = signature(match.group(1), version, expires, root=root)
    except Exception:  # unusable master key: nothing can be verified
        return False
    return hmac.compare_digest(expected.encode(), sig.encode())
