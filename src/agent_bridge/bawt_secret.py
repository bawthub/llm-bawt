"""``bawt-secret NAME``: print a secret the user saved through a bot's in-chat
secret form (TASK-2942), for use inside a command, never in chat.

    TOKEN=$(bawt-secret github-token) && curl -H "Authorization: Bearer $TOKEN" ...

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


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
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
