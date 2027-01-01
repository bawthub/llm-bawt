"""The installation's dedicated SSH identity for host access (TASK-2520).

At bridge start, when ``~/.ssh`` is a writable directory (a tenant's
per-installation volume) and holds no ``id_ecdsa``, generate one (ECDSA P-384,
TASK-5097) with no passphrase. Settings > Host access then shows its public key
and authorizes it on the host. An existing key, or a read-only ``~/.ssh`` (an
operator bind mount), is left untouched. Never raises: host access is optional.

Installations made before TASK-5097 hold an ``id_ed25519``. It stays beside the
new key while any computer may still need it: one whose ssh settings name it, or
one the bots reached on their own (``known_hosts``). Then a later bridge start
deletes it.
"""
from __future__ import annotations

import logging
import os
import re
import shutil
import socket
import subprocess
from pathlib import Path

logger = logging.getLogger(__name__)

KEY_NAME = "id_ecdsa"
OLD_KEY_NAME = "id_ed25519"
#: A hand-written block may rely on ssh offering every default key.
_OWN_BLOCK = re.compile(r"^\s*(Host|Match)\b", re.IGNORECASE | re.MULTILINE)


def ensure_ssh_identity(home: Path | None = None) -> str:
    """Returns ``present``, ``generated``, ``read_only`` or ``unavailable``."""
    ssh_dir = (home or Path.home()) / ".ssh"
    key = ssh_dir / KEY_NAME
    try:
        if key.exists() and key.with_suffix(".pub").exists():
            _retire_old_key(ssh_dir)
            return "present"
        if os.environ.get("BRIDGE_SSH_IDENTITY", "1") == "0" or not shutil.which("ssh-keygen"):
            return "unavailable"
        ssh_dir.mkdir(mode=0o700, exist_ok=True)
        if not os.access(ssh_dir, os.W_OK):
            return "read_only"
        if key.exists():  # private key without its .pub: derive, never replace
            pub = subprocess.run(["ssh-keygen", "-y", "-f", str(key)], capture_output=True,
                                 text=True, timeout=20, check=True).stdout
            key.with_suffix(".pub").write_text(pub)
            return "present"
        comment = f"bawthub-bots@{socket.gethostname()[:48]}"
        subprocess.run(["ssh-keygen", "-q", "-t", "ecdsa", "-b", "384", "-N", "", "-C", comment, "-f", str(key)],
                       capture_output=True, timeout=30, check=True)
        os.chmod(ssh_dir, 0o700)
        os.chmod(key, 0o600)
        logger.info("Generated the installation SSH identity for host access")
        return "generated"
    except (OSError, subprocess.SubprocessError) as exc:
        logger.warning("Host access SSH identity unavailable: %s", type(exc).__name__)
        return "unavailable"


def _retire_old_key(ssh_dir: Path) -> None:
    """Delete the previous private key once nothing suggests a computer needs it.

    Its public half stays: taking the key back off a computer finds it by that.
    """
    old = ssh_dir / OLD_KEY_NAME
    if not old.exists() or not os.access(ssh_dir, os.W_OK):
        return
    confs = [conf.read_text() for conf in (ssh_dir / "bawthub").glob("*.conf")]
    if not confs or any(OLD_KEY_NAME in conf for conf in confs):
        return
    config = ssh_dir / "config"
    if config.exists() and _OWN_BLOCK.search(config.read_text()):
        return
    # Computers the bots reached without those settings; one may be switched off.
    known = ssh_dir / "known_hosts"
    if known.exists() and known.read_text().strip():
        return
    old.unlink()
    logger.info("Deleted the previous SSH identity; no computer's settings use it")
