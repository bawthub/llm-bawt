"""``bawt-secret NAME``: print a secret the user saved through a bot's in-chat
secret form (TASK-2942), for use inside a command, never in chat.

    TOKEN=$(bawt-secret github-token) && curl -H "Authorization: Bearer $TOKEN" ...

``bawt-secret --share [MINUTES]`` (TASK-3871) goes the other way: it stores the
value on stdin for the user to view, and prints only its new name, to pass to
the ``secret_show`` tool. The copy expires after MINUTES (default 60, max 1440).

    NAME=$(some-vault-cli get item | bawt-secret --share)

The value is written to stdout with no trailing newline. Failures go to
stderr and never include the value. The bridge ``bot_secrets`` gate token comes
from ``BRIDGE_BOT_SECRETS_TOKEN_FILE`` and is sent in a header, not argv.

Exit status: 0 printed, 1 not stored (or expired), 2 usage, 3 any other failure.
"""
from __future__ import annotations

import json
import os
import re
import sys
import urllib.error
import urllib.parse
import urllib.request

from . import bridge_token

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_.-]{0,62}$")
TIMEOUT_SECONDS = 15
MAX_RESPONSE_BYTES = 64 * 1024
SHARE_MINUTES = 60
MAX_SHARE_MINUTES = 24 * 60


def api_url(environ=os.environ) -> str:
    configured = (environ.get("LLM_BAWT_API_URL") or "").strip()
    if configured:
        return configured.rstrip("/")
    return "http://app:8642" if os.path.exists("/.dockerenv") else "http://127.0.0.1:8642"


def fetch(name: str, environ=os.environ, opener=urllib.request.urlopen) -> str | None:
    """The stored value, or ``None`` when it isn't stored. Raises on other failures."""
    request = urllib.request.Request(
        f"{api_url(environ)}/v1/bot-secrets/{urllib.parse.quote(name, safe='')}",
        headers=bridge_token.headers(bridge_token.BOT_SECRETS, environ),
    )
    try:
        with opener(request, timeout=TIMEOUT_SECONDS) as response:
            body = response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        if error.code == 404:
            return None
        raise RuntimeError(f"app answered HTTP {error.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"app unreachable ({type(error).__name__})") from None
    if len(body) > MAX_RESPONSE_BYTES:
        raise RuntimeError("response too large")
    try:
        value = json.loads(body)["value"]
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("malformed response") from None
    if not isinstance(value, str) or not value:
        raise RuntimeError("malformed response")
    return value


def share(value: str, minutes: int = SHARE_MINUTES, environ=os.environ, opener=urllib.request.urlopen) -> str:
    """Store ``value`` for the user to view; returns its new name."""
    request = urllib.request.Request(
        f"{api_url(environ)}/v1/bot-secrets", method="POST",
        data=json.dumps({"value": value, "expires_in_seconds": minutes * 60}).encode(),
        headers={**bridge_token.headers(bridge_token.BOT_SECRETS, environ), "Content-Type": "application/json"},
    )
    try:
        with opener(request, timeout=TIMEOUT_SECONDS) as response:
            name = json.loads(response.read(MAX_RESPONSE_BYTES))["name"]
    except urllib.error.HTTPError as error:
        raise RuntimeError(f"app answered HTTP {error.code}") from None
    except (urllib.error.URLError, TimeoutError, OSError) as error:
        raise RuntimeError(f"app unreachable ({type(error).__name__})") from None
    except (ValueError, KeyError, TypeError):
        raise RuntimeError("malformed response") from None
    if not isinstance(name, str) or not NAME_RE.fullmatch(name):
        raise RuntimeError("malformed response")
    return name


def _share_main(args: list[str]) -> int:
    minutes = args[0] if args else str(SHARE_MINUTES)
    if len(args) > 1 or not re.fullmatch(r"[0-9]{1,4}", minutes) or not 1 <= int(minutes) <= MAX_SHARE_MINUTES:
        print(f"bawt-secret: --share takes minutes, 1 to {MAX_SHARE_MINUTES}", file=sys.stderr)
        return 2
    if sys.stdin.isatty():
        print("bawt-secret: --share reads the value from stdin", file=sys.stderr)
        return 2
    try:
        # One trailing newline is the producing command's, not the secret's.
        value = sys.stdin.read().removesuffix("\n").removesuffix("\r")
    except UnicodeDecodeError:
        print("bawt-secret: the value on stdin isn't text", file=sys.stderr)
        return 2
    if not value:
        print("bawt-secret: nothing on stdin; did the command before it fail?", file=sys.stderr)
        return 2
    try:
        print(share(value, int(minutes)))
    except RuntimeError as error:
        print(f"bawt-secret: {error}", file=sys.stderr)
        return 3
    return 0


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if args and args[0] == "--share":
        return _share_main(args[1:])
    if len(args) != 1 or args[0] in ("-h", "--help"):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    name = args[0]
    if not NAME_RE.fullmatch(name):
        print("bawt-secret: name must be lowercase letters, digits, _ . - (max 63)", file=sys.stderr)
        return 2
    try:
        value = fetch(name)
    except RuntimeError as error:
        print(f"bawt-secret: {name}: {error}", file=sys.stderr)
        return 3
    if value is None:
        print(f"bawt-secret: {name}: not stored (or expired); ask the user with secret_request", file=sys.stderr)
        return 1
    sys.stdout.write(value)
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
