"""Vendor harness telemetry: off by default on every install (TASK-2683).

BawtHub has no analytics of its own, but the agent harnesses it runs do. Left
at their defaults, the Claude Code CLI (inside the Claude Agent SDK) sends
Anthropic usage events and error reports, and the Codex CLI sends OpenAI
anonymous usage metrics and allows feedback uploads. Every harness turn now
turns those off unless the operator opts back in with
``LLM_BAWT_HARNESS_TELEMETRY=1`` on the bridge.

Claude Code (verified in bundled CLI 2.1.330):

* ``DISABLE_TELEMETRY=1`` stops usage events. The CLI also stops fetching its
  remote feature flags when telemetry is off, so flag-gated features use their
  built-in defaults.
* ``DISABLE_ERROR_REPORTING=1`` stops crash/error reports.

* Essential-only mode suppresses optional requests such as the MCP directory
  lookup even on proxy routes. Omit the flag on opt-in rather than setting it
  to zero. Explicitly disable inherited OpenTelemetry export by default.

Codex CLI (documented ``config.toml`` keys, sent as per-run ``--config``):

* ``analytics.enabled=false`` stops anonymous usage metrics and the built-in
  statsig metrics exporter.
* ``feedback.enabled=false`` blocks feedback uploads.

OTel log export is already off by default (``otel.exporter = "none"``).
"""

from __future__ import annotations

import os
from collections.abc import Mapping

OPT_IN_ENV = "LLM_BAWT_HARNESS_TELEMETRY"

CLAUDE_TELEMETRY_OFF_ENV: dict[str, str] = {
    "DISABLE_TELEMETRY": "1",
    "DISABLE_ERROR_REPORTING": "1",
    "CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC": "1",
    "CLAUDE_CODE_ENABLE_TELEMETRY": "0",
}

CODEX_TELEMETRY_OFF_OVERRIDES: tuple[str, ...] = (
    "analytics.enabled=false",
    "feedback.enabled=false",
)


def harness_telemetry_enabled(env: Mapping[str, str] | None = None) -> bool:
    """True only when the operator explicitly opted back in."""
    value = (os.environ if env is None else env).get(OPT_IN_ENV, "")
    return value.strip().lower() in ("1", "true", "yes", "on")


def claude_telemetry_env(env: Mapping[str, str] | None = None) -> dict[str, str]:
    """SDK subprocess env that keeps Claude Code telemetry off, or ``{}`` if opted in."""
    return {} if harness_telemetry_enabled(env) else dict(CLAUDE_TELEMETRY_OFF_ENV)


def codex_telemetry_overrides(env: Mapping[str, str] | None = None) -> tuple[str, ...]:
    """Per-run Codex ``--config`` pairs that keep telemetry off, or ``()`` if opted in."""
    return () if harness_telemetry_enabled(env) else CODEX_TELEMETRY_OFF_OVERRIDES
