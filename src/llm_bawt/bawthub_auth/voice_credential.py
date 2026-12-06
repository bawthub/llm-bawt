"""The derived credential direct voice clients send (protocol v1)."""

from __future__ import annotations

import hashlib
import hmac

VOICE_DERIVATION_LABEL = b"bawthub/voice-proxy/v1"


class VoiceCredentialUnavailable(RuntimeError):
    """The outgoing voice credential cannot be selected safely."""


def derive_voice_credential(seed: str) -> str:
    """Match BawtHub's TS/Python v1 protocol; never return the service seed."""
    seed = seed.strip()
    if len(seed) < 32:
        raise VoiceCredentialUnavailable("Voice credential seed is unavailable")
    return hmac.new(seed.encode("utf-8"), VOICE_DERIVATION_LABEL, hashlib.sha256).hexdigest()
