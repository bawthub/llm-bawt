"""Keep the bridge's own broker secret away from the bots it runs (TASK-4889).

``BRIDGE_CLAUDE_TOKEN_SECRET`` opens the app's token routes, which return every
connected provider key and plan login. Bots' shells are children of the bridge
and run as the same Linux user, so at startup, before any bot runs, the bridge:

* moves the secret out of ``os.environ``, so no child process inherits it;
* makes itself non-dumpable, so the kernel refuses other processes of the same
  user its ``/proc/<pid>/environ`` and memory.

The Codex harness is a bridge process too and needs the secret. It gets it on
stdin (:func:`payload`), never in an environment a bot could read while it starts.

This does not cover what Compose itself exposes: a container's ``docker-init``
and its health checks still carry the container's environment.
"""

from __future__ import annotations

import ctypes
import logging
import os
import sys

from . import bridge_token

logger = logging.getLogger(__name__)

#: Set on a child bridge process whose parent writes the secret to its stdin.
STDIN_ENV = "BAWT_BRIDGE_SECRET_ON_STDIN"
_PR_SET_DUMPABLE = 4


def close_process() -> bool:
    """Refuse other processes of this user this one's environment and memory."""
    if not sys.platform.startswith("linux"):
        return False
    try:
        libc = ctypes.CDLL(None, use_errno=True)
        done = libc.prctl(_PR_SET_DUMPABLE, 0, 0, 0, 0) == 0
    except (OSError, AttributeError):
        done = False
    if not done:
        logger.warning("Could not make the bridge process private; "
                       "a bot's shell can read its environment")
    return done


def protect() -> None:
    """Call first in a bridge's ``main``."""
    close_process()
    if os.environ.pop(STDIN_ENV, None):
        bridge_token.hold(sys.stdin.readline())
    bridge_token.hold(os.environ.pop(bridge_token.BROKER.legacy_env, None))


def payload() -> bytes:
    """What the parent writes to a child bridge's stdin."""
    return f"{bridge_token.held() or ''}\n".encode()
