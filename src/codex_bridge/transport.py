"""What a ``codex app-server`` process needs to start: login, binary, environment.

The login is the app-owned ChatGPT OAuth bundle. An invalid bundle at startup
hard-fails the bridge; one that goes bad later fails the turn with a clear
error, because every turn checks it before starting codex.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Mapping
from pathlib import Path

from llm_bawt.secret_files import without as without_secrets

CODEX_AUTH_PATH_ENV = "CODEX_AUTH_PATH"
DEFAULT_AUTH_PATH = Path("/home/bridge/.codex/auth.json")
SCRUB_ENV_VARS = ("CODEX_API_KEY", "OPENAI_API_KEY")

# How codex names this client to OpenAI. The value predates app-server and is
# kept so the account sees one unchanged client.
ORIGINATOR_ENV = "CODEX_INTERNAL_ORIGINATOR_OVERRIDE"
ORIGINATOR = "codex_sdk_py"


def auth_path() -> Path:
    raw = os.getenv(CODEX_AUTH_PATH_ENV)
    return Path(raw).expanduser() if raw else DEFAULT_AUTH_PATH


def scrub_api_key_env() -> list[str]:
    """Remove API key env vars so the codex binary falls back to OAuth.

    Returns the list of env var names that were actually set.
    """
    scrubbed: list[str] = []
    for name in SCRUB_ENV_VARS:
        if os.environ.pop(name, None) is not None:
            scrubbed.append(name)
    return scrubbed


def validate_auth_json(path: Path | None = None) -> dict:
    """Read + sanity-check the OAuth auth.json bundle.

    Raises RuntimeError with a clear message on any structural problem so
    the entrypoint can hard-fail at startup. Returns the parsed dict on
    success.
    """
    p = path or auth_path()
    if not p.exists():
        raise RuntimeError(
            f"Codex auth.json missing at {p}. Check the app-owned OpenAI ChatGPT "
            "provider connection and bridge broker materialization. The host "
            "~/.codex/auth.json is not the deployed bridge credential source; "
            "do not log in or restart services as a diagnostic shortcut."
        )
    try:
        data = json.loads(p.read_text())
    except json.JSONDecodeError as e:
        raise RuntimeError(f"Codex auth.json at {p} is not valid JSON: {e}") from e

    tokens = data.get("tokens") or {}
    auth_mode = (tokens.get("auth_mode") or data.get("auth_mode") or "").lower()
    if auth_mode and auth_mode != "chatgpt":
        raise RuntimeError(
            f"Codex auth.json auth_mode is {auth_mode!r}; only 'chatgpt' "
            "OAuth is supported. Check the app-owned provider bundle and "
            "bridge broker materialization; do not substitute host credentials."
        )

    refresh_token = tokens.get("refresh_token") or data.get("refresh_token")
    if not refresh_token:
        raise RuntimeError(
            f"Codex auth.json at {p} has no refresh_token. Check the app-owned "
            "provider bundle and bridge broker materialization. Recover through "
            "the provider connection flow, not an unrelated host login."
        )
    return data


def codex_executable() -> str:
    """The codex binary to run: the packaged one, or ``codex`` on PATH without it.

    There is no path setting: only the packaged version is supported, so an
    install that still sets the old ``CODEX_BIN`` moves to it on update.
    """
    try:
        from codex_cli_bin import bundled_codex_path

        return str(bundled_codex_path())
    except (ImportError, FileNotFoundError):
        pass
    found = shutil.which("codex")
    if found is None:
        raise RuntimeError("codex is not installed: install openai-codex-cli-bin")
    return found


def codex_process_env(environment: Mapping[str, str]) -> dict[str, str]:
    """The environment for one codex process: the turn's, minus the bridge's own secrets."""
    return {ORIGINATOR_ENV: ORIGINATOR, **without_secrets(environment)}
