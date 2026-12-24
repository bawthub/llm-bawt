"""TASK-2836: the one classifier for provider quota/usage exhaustion.

Design constraint: one small, central check. Quota/usage exhaustion must never
be confused with a transient error (rate limit, overload, 5xx, auth, setup).
Only exhaustion triggers the per-bot secondary model; everything else follows
the ordinary failure path.

Precedence: spending-limit code -> auth -> overload/5xx -> structured provider
quota code or HTTP 402 -> not quota. xAI sends its spending limit as a 403.
Only structured, provider-scoped codes count. The single text rule is the
native Claude main-loop terminal result with status 429, anchored to the
CLI's own "You've hit your <window> limit" wording.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any, Mapping

USAGE_EXHAUSTED = "usage_exhausted"

# Structured provider codes that mean "the account's quota is spent".
_QUOTA_CODES = frozenset({
    "insufficient_quota",      # OpenAI
    "usage_limit_reached",     # ChatGPT / Codex OAuth
    "usagelimitexceeded",      # Codex app-server codexErrorInfo
    "usage_limit_exceeded",
    "1113",                    # Z.AI: balance exhausted
})

#: xAI: "<team>:spending-limit".
_SPENDING_LIMIT_SUFFIX = ":spending-limit"

_AUTH_STATUSES = frozenset({401, 403})
_OVERLOAD_STATUSES = frozenset({500, 502, 503, 504, 529})
_AUTH_CODES = frozenset({"authentication_error", "permission_error", "invalid_api_key", "unauthorized"})
_OVERLOAD_CODES = frozenset({"overloaded_error", "api_error", "server_error"})

_CLAUDE_LIMIT_RE = re.compile(
    r"^\s*(?:(?:API Error|HTTP):?\s*429:?\s*)?you(?:'|’)ve hit your (?:weekly|session|5-hour|daily|usage|(?:opus|sonnet|haiku|fable)(?: [\w.-]+)?) limit\b",
    re.IGNORECASE,
)

# Marker the proxy adds to a quota 429 so the CLI does not retry it and the
# bridge can classify it without re-reading provider text.
PROXY_MARKER = "llm_bawt_usage_exhausted"


@dataclass(frozen=True)
class Verdict:
    exhausted: bool
    reason: str

    def __bool__(self) -> bool:
        return self.exhausted


_NO = Verdict(False, "not_quota")


def _norm(code: Any) -> str:
    return str(code).strip().lower() if code is not None else ""


def classify(
    *,
    status: int | None = None,
    code: Any = None,
    error_type: Any = None,
    message: str | None = None,
    native_claude_result: bool = False,
    marker: bool = False,
) -> Verdict:
    """Classify one terminal model-call error.

    ``code``/``error_type`` are the provider's structured fields. ``message``
    is consulted only when ``native_claude_result`` is set (the Claude CLI's
    main-loop terminal ResultMessage) and status is 429.
    """
    c, t = _norm(code), _norm(error_type)
    if c.endswith(_SPENDING_LIMIT_SUFFIX):
        return Verdict(True, "code:spending-limit")
    if status in _AUTH_STATUSES or c in _AUTH_CODES or t in _AUTH_CODES:
        return Verdict(False, "auth")
    if status in _OVERLOAD_STATUSES or c in _OVERLOAD_CODES or t in _OVERLOAD_CODES:
        return Verdict(False, "overload")
    if marker or c == PROXY_MARKER:
        return Verdict(True, "proxy_marker")
    if c in _QUOTA_CODES or t in _QUOTA_CODES:
        return Verdict(True, f"code:{c or t}")
    if status == 402:
        return Verdict(True, "status:402")
    if native_claude_result and status == 429 and message and _CLAUDE_LIMIT_RE.match(message):
        return Verdict(True, "claude_limit")
    return _NO


def classify_payload(payload: Mapping[str, Any] | None, *, status: int | None = None) -> Verdict:
    """Classify a provider JSON error body (``{"error": {...}}`` or flat)."""
    if not isinstance(payload, Mapping):
        return classify(status=status)
    err = payload.get("error")
    if not isinstance(err, Mapping):
        err = payload  # flat, or xAI's {"code": ..., "error": "<text>"}
    info = err.get("codexErrorInfo") or payload.get("codexErrorInfo")
    return classify(
        status=status,
        code=err.get("code") if err.get("code") is not None else info,
        error_type=err.get("type"),
        marker=bool(payload.get(PROXY_MARKER) or err.get(PROXY_MARKER)),
    )
