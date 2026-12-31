"""The backup key and the recovery file its owner keeps (TASK-5096).

Backups are encrypted with a random key of their own, ``backup.key``, beside the
installation's ``secret.key``. Neither is in a backup, so the owner downloads a
recovery file holding both. ``backup-key-saved`` records that they did.

``deploy/backup.sh`` and ``bh backup key`` read and write the same three files
from outside the app, so these formats are a contract with them:

* ``backup.key``: 44 ASCII characters (URL-safe base64 of 32 random bytes), with
  or without a newline. Created once, never replaced here.
* ``backup-key-saved``: the lowercase hex SHA-256 of ``ROOT LF BACKUP LF``, then a
  newline. It counts only while it matches both current keys; its modification
  time is when the owner confirmed.

The keys are never logged, and no error here quotes a file's contents.
"""

from __future__ import annotations

import base64
import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from .providers import crypto

_KEY = re.compile(r"[A-Za-z0-9_-]{43}=")


class BackupKeyUnavailable(RuntimeError):
    """A key is missing, can't be read or can't be saved."""


class BackupKeyChanged(RuntimeError):
    """The confirmed file no longer holds the current keys."""


@dataclass(frozen=True)
class RecoveryFile:
    text: str
    #: Identifies the two keys in the file; what :func:`confirm` takes.
    digest: str


def _backup_key_file() -> Path:
    return crypto._key_file().with_name("backup.key")


def _marker_file() -> Path:
    return crypto._key_file().with_name("backup-key-saved")


def _root_key() -> str:
    try:
        key = crypto._load_or_create_key(require_persisted=True).decode("ascii")
    except (OSError, RuntimeError, ValueError) as exc:
        raise BackupKeyUnavailable("the installation key can't be read") from exc
    if not _KEY.fullmatch(key):
        raise BackupKeyUnavailable("the installation key isn't valid")
    return key


def _backup_key() -> str | None:
    """The saved backup key, or None when there is none yet."""
    try:
        key = _backup_key_file().read_bytes().decode("ascii").removesuffix("\n")
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as exc:
        raise BackupKeyUnavailable("the backup key can't be read") from exc
    if not _KEY.fullmatch(key):
        raise BackupKeyUnavailable("the backup key isn't valid")
    return key


def _ensure_backup_key() -> str:
    if key := _backup_key():
        return key
    path = _backup_key_file()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        crypto._create_if_absent(path, base64.urlsafe_b64encode(os.urandom(32)) + b"\n")
    except OSError as exc:
        raise BackupKeyUnavailable("the backup key can't be saved") from exc
    # Read back: the terminal may have created it first.
    if key := _backup_key():
        return key
    raise BackupKeyUnavailable("the backup key can't be read")


def _digest(root: str, backup: str) -> str:
    return hashlib.sha256(f"{root}\n{backup}\n".encode("ascii")).hexdigest()


def recovery_file(installation: str) -> RecoveryFile:
    """The file to download, creating the backup key if there is none yet."""
    root, backup = _root_key(), _ensure_backup_key()
    text = (f"BawtHub recovery v1\nInstallation: {installation}\n"
            f"Created: {datetime.now(UTC):%Y-%m-%d}\n{root}\n{backup}\n")
    return RecoveryFile(text=text, digest=_digest(root, backup))


def _current_digest() -> str | None:
    root, backup = _root_key(), _backup_key()
    return _digest(root, backup) if backup else None


def confirmed_at() -> datetime | None:
    """When the owner confirmed they saved the current keys, or None."""
    current = _current_digest()
    if current is None:
        return None
    try:
        with _marker_file().open("rb") as handle:
            saved = handle.read(128)
            changed = os.fstat(handle.fileno()).st_mtime
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise BackupKeyUnavailable("the saved-key record can't be read") from exc
    return datetime.fromtimestamp(changed, UTC) if saved == f"{current}\n".encode("ascii") else None


def confirm(digest: str) -> datetime:
    """Record that the owner has the file :func:`recovery_file` gave ``digest`` for."""
    if digest != _current_digest():
        raise BackupKeyChanged("the keys changed since that file was made")
    path = _marker_file()
    try:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")  # 0600
        try:
            with os.fdopen(fd, "wb") as handle:
                handle.write(f"{digest}\n".encode("ascii"))
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp, path)
        finally:
            Path(tmp).unlink(missing_ok=True)
    except OSError as exc:
        raise BackupKeyUnavailable("the saved-key record can't be written") from exc
    saved = confirmed_at()
    if saved is None:
        raise BackupKeyChanged("the keys changed since that file was made")
    return saved


__all__ = ["BackupKeyChanged", "BackupKeyUnavailable", "RecoveryFile", "confirm", "confirmed_at", "recovery_file"]
