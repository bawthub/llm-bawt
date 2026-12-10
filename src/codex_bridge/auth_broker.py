"""Materialize the app-owned Codex OAuth bundle for the native CLI."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import httpx

from agent_bridge import bridge_token

logger = logging.getLogger(__name__)


def ensure_auth_file(auth_file: Path) -> bool:
    """Sync on every startup, including when a previous auth file exists."""
    return materialize_auth_from_broker(auth_file) or auth_file.exists()


# The CLI gets this instead of the real refresh token (TASK-2974). The token
# rotates on use, so a CLI refresh from a copy the app had already rotated
# failed with "refresh token was already used", and a CLI refresh from a
# current copy would orphan the app's. The app is the sole refresher; the
# bridge re-materializes before every send instead.
CLI_REFRESH_TOKEN_PLACEHOLDER = "app-owned-refresh-token-not-available"


def cli_bundle(bundle: dict) -> dict:
    """The broker bundle with its refresh token withheld from the CLI."""
    tokens = bundle.get("tokens")
    if not isinstance(tokens, dict) or not tokens.get("refresh_token"):
        return bundle
    # The CLI also refreshes proactively when ``last_refresh`` looks old. The
    # broker guarantees at least an hour on the access token, so stamp the copy
    # as fresh to keep the CLI off that path too.
    return {**bundle, "last_refresh": datetime.now(timezone.utc).isoformat(),
            "tokens": {**tokens, "refresh_token": CLI_REFRESH_TOKEN_PLACEHOLDER}}


def materialize_auth_from_broker(auth_file: Path, *, attempts: int | None = None) -> bool:
    """Refresh the CLI's local copy without ever refreshing OAuth in the bridge."""
    api_url = (os.environ.get("LLM_BAWT_API_URL") or "").rstrip("/")
    if not api_url:
        logger.warning("LLM_BAWT_API_URL not set — cannot materialize auth.json from broker")
        return False
    headers = bridge_token.headers()
    if attempts is None:
        attempts = int(os.getenv("CODEX_AUTH_BROKER_ATTEMPTS", "8"))
    attempts = max(1, attempts)
    delay = max(0.0, float(os.getenv("CODEX_AUTH_BROKER_RETRY_SECONDS", "1")))
    for attempt in range(1, attempts + 1):
        try:
            resp = httpx.get(
                f"{api_url}/v1/providers/openai_chatgpt/bundle",
                headers=headers,
                timeout=10.0,
            )
            if not resp.is_error:
                bundle = cli_bundle(resp.json())
                auth_file.parent.mkdir(parents=True, exist_ok=True)
                # A concurrent CLI process must never observe a truncated bundle.
                with tempfile.NamedTemporaryFile(
                    mode="w", dir=auth_file.parent, prefix=".auth-",
                    delete=False, encoding="utf-8",
                ) as temp:
                    temp_path = Path(temp.name)
                    try:
                        os.chmod(temp_path, 0o600)
                        json.dump(bundle, temp, indent=2)
                        temp.flush()
                        os.replace(temp_path, auth_file)
                    finally:
                        temp_path.unlink(missing_ok=True)
                logger.debug("Materialized auth.json from app broker (path=%s)", auth_file)
                return True
            logger.warning(
                "Auth bundle broker returned %s on attempt %d/%d",
                resp.status_code, attempt, attempts,
            )
            if resp.status_code < 500:
                return False
        except Exception as exc:  # noqa: BLE001 — broker may be unavailable at startup
            logger.warning(
                "Auth bundle broker unreachable on attempt %d/%d: %s",
                attempt, attempts, exc,
            )
        if attempt < attempts:
            time.sleep(delay)
    return False
