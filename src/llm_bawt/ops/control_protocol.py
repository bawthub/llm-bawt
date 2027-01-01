"""The ops control contract between the app and the ops service (TASK-1169 S3).

The app admits and reads ops jobs; the ops service (the ops-reconciler
process) prepares, dispatches and reconciles them. The app asks it to prepare
an invocation, open its approval or stop a running job, and reads its
readiness and bot key, over an internal listener separate from the GET-only
health surface on :8650.

Auth is a bearer derived from the master key under its own label, not the
BawtHub service token: only processes holding the master key (the app and the
ops service) can present it, and an operator's BawtHub token override, which
the ops service doesn't mount, never decides it.
"""
from __future__ import annotations

import hmac
import re

#: The product's own internal control port (compose-internal, never published).
CONTROL_PORT = 8651
PREPARE_PATH = "/v1/ops/prepare"
REQUEST_PATH = "/v1/ops/request"
EXECUTORS_PATH = "/v1/ops/executors"
#: TASK-2430: the bot public key for Settings > Host access (read-only).
BOT_KEY_PATH = "/v1/ops/bot-key"
#: TASK-4777: the remote-access container for Settings > Phone app (read-only).
AWAY_NETWORK_PATH = "/v1/ops/away-network"
#: The submitting bot stops its own running job.
CANCEL_PATH = "/v1/ops/cancel"
#: TASK-4948: the PC that shows a pairing code; with settings, add it.
HELPER_PAIRING_PATH = "/v1/ops/helper-pairing"
#: How long the server lets one request's work run before answering 504.
SERVER_BUDGET_SECONDS = 20.0
#: The client waits past the server budget, so a slow success or the server's
#: own coded 504 arrives instead of a client-side timeout.
CLIENT_TIMEOUT_SECONDS = SERVER_BUDGET_SECONDS + 5.0
#: Versioned derivation label; a future scheme must not collide with this one.
TOKEN_LABEL = "ops-control-token/v1"
#: Every response the control server writes carries this field, so the client
#: can tell a coded refusal from any other server's 4xx (an old reconciler,
#: a misrouted request) and fail closed on the latter.
PROTOCOL_FIELD = "ops_control"
PROTOCOL_VERSION = 1
#: A refusal code is a short snake_case identifier.
CODE_PATTERN = re.compile(r"[a-z][a-z0-9_]{0,63}")
#: The statuses a prepare refusal (an ``OpsDispatchError``) answers with; any
#: other status is never a refusal the caller acts on.
REFUSAL_STATUS = {"operation_not_found": 404, "args_invalid": 400}
REFUSAL_DEFAULT_STATUS = 409
REFUSAL_STATUSES = frozenset({400, 404, 409})
MAX_BODY_BYTES = 64 * 1024


def control_token() -> str:
    """The control bearer, derived from the master key. Raises when the key is
    unusable (absent, or only in this process), so both sides fail closed.

    The reconciler holds no master key (TASK-2386): it reads the copy the app
    exported, and a missing copy fails closed the same way."""
    from . import secret_exports

    if secret_exports.read_dir() is not None:
        token = secret_exports.read(secret_exports.CONTROL_TOKEN)
        if not token:
            raise RuntimeError("ops control token not exported")
        return token
    from ..providers import crypto

    return crypto.derive_key(TOKEN_LABEL).hex()


def token_matches(authorization: str | None, token: str) -> bool:
    scheme, _, value = (authorization or "").partition(" ")
    return scheme.lower() == "bearer" and hmac.compare_digest(value.strip().encode(), token.encode())


def refusal_status(code: str) -> int:
    return REFUSAL_STATUS.get(code, REFUSAL_DEFAULT_STATUS)
