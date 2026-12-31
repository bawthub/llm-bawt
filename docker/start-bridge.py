"""Entrypoint for an installation's bridge and houses: hand over the broker secret, drop root.

``BRIDGE_CLAUDE_TOKEN_SECRET`` opens every connected key and login, and bots run
as the same user as the bridge. In the container's environment a bot could read
it from the health check or ``docker-init`` (TASK-4897), so Compose mounts it as
a file in ``/run/bawt-root``, a folder only root can enter. The container starts
as root only for this script: it puts the secret on the bridge's stdin
(``agent_bridge.own_secrets``) and replaces itself with the command, as the
``bridge`` user.

Nothing here may come from a place a bot can write: absolute paths only, and
``python3 -I``. That goes for the command too, since whatever it starts gets the
secret.

STANDARD LIBRARY ONLY.
"""

import os
import sys

SECRET_FILE = "/run/bawt-root/bridge-token-secret"
STDIN_ENV = "BAWT_BRIDGE_SECRET_ON_STDIN"
USER = "bridge"


def fail(message):
    raise SystemExit(f"[start-bridge] {message}")


def main(command, environ):
    if not command or not command[0].startswith("/"):
        fail("the command must start with an absolute path")
    if os.geteuid() != 0:
        fail("the container must start as root (user: \"0\"); this script drops it")
    try:
        with open(SECRET_FILE, encoding="utf-8") as handle:
            secret = handle.read().strip()
    except OSError as exc:
        fail(f"cannot read {SECRET_FILE} ({exc.strerror}). Rerun the BawtHub installer")
    if not secret:
        fail(f"{SECRET_FILE} is empty. Rerun the BawtHub installer")
    reader, writer = os.pipe()
    os.write(writer, f"{secret}\n".encode())
    os.close(writer)
    os.dup2(reader, 0)
    # The bounding set stays, as for a container started with USER bridge, so
    # tools with file capabilities (ping) keep working.
    os.execve("/usr/bin/setpriv",
              ["setpriv", f"--reuid={USER}", f"--regid={USER}", "--clear-groups", "--inh-caps=-all",
               "--", *command],
              {**environ, STDIN_ENV: "1"})


if __name__ == "__main__":
    main(sys.argv[1:], os.environ)
